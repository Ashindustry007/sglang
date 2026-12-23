"""ZipCache mixed-precision squeezing of the GPU KV cache, used by ``raghu-zipcache`` and ``raghu-adaptive``.

Port of Raghu's vLLM experiment (``vllm/v1/core/sched/zipcache_codec.py``, ``quantize_gpu_page``),
itself the channel-separable tokenwise scheme of ThisisBillhe/ZipCache. Every 16-token chunk of a
request is quantized and dequantized in place once, when its 16th token's KV is committed:

- rows are the chunk's (token, head) vectors in token-major order, so 16 * num_kv_heads rows;
- each channel is divided by the square root of its absolute max over the chunk;
- the first 60% of rows keep 4 bits and the last 40% keep 2 bits, each row with its own min and step;
- a chunk whose round trip is not finite, or errs by more than the 2-bit step, is left as it was.

The squeeze saves no memory: the KV keeps its storage dtype, only its precision drops. K and V of
every layer of the target model are squeezed; the draft model's pool is not. Differences from the
vLLM experiment: chunks are squeezed when full rather than when their block is allocated, a chunk
is squeezed only by the request that wrote it (prefix-cache hits are never squeezed twice), and
the tokens of a request's last partial chunk keep full precision.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch

CHUNK_TOKENS = 16
BIT_IMPORTANT = 4
BIT_UNIMPORTANT = 2
UNIMPORTANT_RATIO = 0.4


def split_rows(rows: int) -> int:
    """Number of leading (important, 4-bit) rows in a chunk of ``rows`` rows."""
    if rows < 2:
        raise ValueError(f"a zipcache chunk needs at least 2 rows, got {rows}")
    unimportant = min(max(1, int(rows * UNIMPORTANT_RATIO)), rows - 1)
    return rows - unimportant


def _tokenwise_roundtrip(values: torch.Tensor, bits: int) -> torch.Tensor:
    low = values.amin(dim=-1, keepdim=True)
    high = values.amax(dim=-1, keepdim=True)
    step = (high - low) / (2**bits - 1)
    constant = step == 0
    step = torch.where(constant, torch.ones_like(step), step)
    codes = ((values - low) / step).round_()
    codes = torch.where(constant, torch.zeros_like(codes), codes).clamp_(0, 2**bits - 1)
    return codes * step + low


def squeeze_chunks(values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """ZipCache round trip of ``values`` [chunks, rows, head_dim] (float32).

    Returns the squeezed values and a bool [chunks] mask of the chunks that passed the
    finite and error-bound checks; failed chunks come back unchanged.
    """
    chunks, rows, _dim = values.shape
    important = split_rows(rows)
    channel_scale = values.abs().amax(dim=1, keepdim=True).sqrt()
    channel_scale = torch.where(channel_scale == 0, torch.ones_like(channel_scale), channel_scale)
    scaled = values / channel_scale
    restored = torch.cat(
        (
            _tokenwise_roundtrip(scaled[:, :important], BIT_IMPORTANT),
            _tokenwise_roundtrip(scaled[:, important:], BIT_UNIMPORTANT),
        ),
        dim=1,
    ) * channel_scale

    unimportant = scaled[:, important:]
    row_step = (unimportant.amax(dim=-1) - unimportant.amin(dim=-1)) / (2**BIT_UNIMPORTANT - 1)
    # As in the vLLM codec, a constant row's step counts as 1 in the bound.
    row_step = torch.where(row_step == 0, torch.ones_like(row_step), row_step)
    bound = row_step.amax(dim=1) * channel_scale.reshape(chunks, -1).amax(dim=1)
    error = (restored - values).abs().reshape(chunks, -1).amax(dim=1)
    finite = torch.isfinite(restored).reshape(chunks, -1).all(dim=1)
    ok = finite & (error <= bound)
    return torch.where(ok.view(-1, 1, 1), restored, values), ok


class _ReqChunks(msgspec.Struct):
    retraction_count: int
    own_from: int  # first position this request wrote itself; earlier ones came from the cache
    done: int  # chunks [0, done) are settled (squeezed, or skipped as not this request's own)


class ZipCacheSqueezer:
    """Squeezes each request's full 16-token chunks once; a collaborator of the raghu versions."""

    def __init__(self, *, kv_pool, req_to_token: torch.Tensor, forward_stream) -> None:
        for buffer in (*kv_pool.k_buffer, *kv_pool.v_buffer):
            if buffer.dim() != 3:
                raise ValueError(
                    "ZipCache needs the token-major KV layout [rows, heads, head_dim], "
                    f"got a buffer of shape {tuple(buffer.shape)}"
                )
        self._kv_pool = kv_pool
        self._req_to_token = req_to_token
        # None when forwards run on the scheduler's own stream.
        self._forward_stream = forward_stream
        self._chunks: dict[str, _ReqChunks] = {}
        self.num_squeezed_chunks = 0
        # Per (chunk, layer, K or V) round trips kept unchanged by the checks; on device, read only when reported.
        self.num_rejected = torch.zeros((), dtype=torch.long, device=req_to_token.device)

    def before_batch_result(self, batch: ScheduleBatch) -> None:
        if batch.forward_mode.is_extend():
            for req, prefix_len in zip(batch.reqs, batch.prefix_lens):
                self._track(req, own_from=prefix_len)
        self._squeeze(
            (req, req.kv.kv_committed_len)
            for req in batch.reqs
            if req.kv.holds_kv and not req.finished()
        )

    def on_release(self, req: Req) -> None:
        """Before the row is freed: squeeze the chunks the final step filled, then forget the request."""
        self._squeeze([(req, req.kv.kv_committed_len)])
        self._chunks.pop(req.rid, None)

    def _track(self, req: Req, *, own_from: int) -> None:
        state = self._chunks.get(req.rid)
        if state is not None and state.retraction_count == req.retraction_count:
            return
        # A request's first chunk never belongs to it alone if it starts inside a cached chunk.
        self._chunks[req.rid] = _ReqChunks(
            retraction_count=req.retraction_count,
            own_from=own_from,
            done=-(-own_from // CHUNK_TOKENS),
        )

    def _pending(self, items: Iterable[Tuple[Req, int]]) -> List[Tuple[int, int, int]]:
        """(req_pool_idx, first chunk, end chunk) of every chunk now full and not yet settled."""
        pending = []
        for req, committed in items:
            state = self._chunks.get(req.rid)
            if state is None or state.retraction_count != req.retraction_count:
                continue
            full = committed // CHUNK_TOKENS
            if full > state.done:
                pending.append((req.kv.req_pool_idx, state.done, full))
                state.done = full
        return pending

    def _squeeze(self, items: Iterable[Tuple[Req, int]]) -> None:
        pending = self._pending(items)
        if not pending:
            return
        device = self._req_to_token.device
        rows = torch.cat(
            [torch.full(((end - start) * CHUNK_TOKENS,), idx, dtype=torch.long) for idx, start, end in pending]
        ).to(device, non_blocking=True)
        cols = torch.cat(
            [torch.arange(start * CHUNK_TOKENS, end * CHUNK_TOKENS, dtype=torch.long) for _, start, end in pending]
        ).to(device, non_blocking=True)
        # Read the slots on the caller's stream, where the row is still this request's.
        locs = self._req_to_token[rows, cols].to(torch.long)
        if self._forward_stream is None:
            self._squeeze_slots(locs)
            return
        # Squeeze on the forward stream: after every forward that wrote these slots, before the next.
        self._forward_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self._forward_stream):
            self._squeeze_slots(locs)
        locs.record_stream(self._forward_stream)

    def _squeeze_slots(self, locs: torch.Tensor) -> None:
        pool = self._kv_pool
        for buffer in (*pool.k_buffer, *pool.v_buffer):
            self.num_rejected += squeeze_buffer_slots(buffer=buffer, pool=pool, locs=locs)
        self.num_squeezed_chunks += locs.numel() // CHUNK_TOKENS


def squeeze_buffer_slots(*, buffer: torch.Tensor, pool, locs: torch.Tensor) -> torch.Tensor:
    """Squeeze ``locs`` of one K or V buffer in place, 16 slots per chunk in the given order.

    A trailing partial chunk is left alone. Returns the number of chunks the checks rejected (on device).
    """
    chunks = locs.numel() // CHUNK_TOKENS
    locs = locs[: chunks * CHUNK_TOKENS]
    if chunks == 0:
        return torch.zeros((), dtype=torch.long, device=buffer.device)
    view = buffer.view(pool.dtype) if pool.store_dtype != pool.dtype else buffer
    _rows, heads, dim = view.shape
    values = view[locs].to(torch.float32).reshape(chunks, CHUNK_TOKENS * heads, dim)
    squeezed, ok = squeeze_chunks(values)
    encoded = squeezed.reshape(-1, heads, dim).to(pool.dtype)
    if pool.store_dtype != pool.dtype:
        encoded = encoded.view(pool.store_dtype)
    buffer[locs] = encoded
    return (~ok).sum()


class LoadBackSqueezer:
    """HiCache load-back hook: squeezes each loaded layer's K and V, as vLLM's adaptive2 unpacks
    its ZipCache-packed CPU copy into the GPU. Chunks follow the load's slot order."""

    def __init__(self, *, kv_pool) -> None:
        self._kv_pool = kv_pool
        self.num_loaded_layers = 0

    def __call__(self, layer_id: int, device_indices: torch.Tensor) -> None:
        pool = self._kv_pool
        local = layer_id - pool.start_layer
        if not 0 <= local < len(pool.k_buffer):
            return
        locs = device_indices.to(device=pool.k_buffer[local].device, dtype=torch.long)
        for buffer in (pool.k_buffer[local], pool.v_buffer[local]):
            squeeze_buffer_slots(buffer=buffer, pool=pool, locs=locs)
        self.num_loaded_layers += 1
