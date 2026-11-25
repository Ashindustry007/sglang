"""Continuum (arXiv 2511.02230) on the radix tree caches.

A pin is one more TreeLock holder taken through ``tree_cache.lock``, the same API a running
request holds its prefix with, so it works on RadixCache and UnifiedRadixCache alike.

A finished agent turn keeps its KV locked in the tree for a fixed TTL, so the next turn of
the same program, which arrives after a tool call, reuses it. The waiting queue runs
pinned programs first, then programs in order of their first arrival. The rules match the
vLLM port on codeFafnir/vllm, branch cse291-agent-evict.

A program is the request's top-level session_id when the client sends one. Otherwise a new
request joins the known program whose last prompt it extends, allowing
``match_slack_tokens`` of difference at the end of that prompt: chat templates re-render
the tail of the previous prompt (Qwen3 drops the empty think block).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import msgspec

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

UNPIN_REASONS = ("ttl", "next_turn", "pressure")
# Arbitrary; long enough to outlast any tool call seen in the Nemotron runs (max ~1000 s task).
PROGRAM_FORGET_S = 600.0


class _Program(msgspec.Struct):
    first_entry: float
    last_seen: float
    # Prompt of the program's last finished turn; the next turn extends it.
    last_prompt: Optional[Any] = None


class _Pin(msgspec.Struct):
    lock: Any
    deadline: float
    num_tokens: int


class ContinuumState:
    def __init__(
        self,
        *,
        tree_cache: BasePrefixCache,
        ttl_s: float,
        match_slack_tokens: int,
        metrics_collector: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if ttl_s <= 0 or match_slack_tokens < 0:
            raise ValueError(
                f"continuum needs ttl_s > 0 and match_slack_tokens >= 0, got {ttl_s} and {match_slack_tokens}"
            )
        self.tree_cache = tree_cache
        self.ttl_s = ttl_s
        self.match_slack_tokens = match_slack_tokens
        self.metrics_collector = metrics_collector
        self.clock = clock
        self.programs: Dict[str, _Program] = {}
        self.pins: Dict[str, _Pin] = {}
        self.num_pins = 0
        self.num_matches = 0
        self.num_unpins = {reason: 0 for reason in UNPIN_REASONS}

    def assign_program(self, req: Req) -> None:
        """Tag a request entering the waiting queue with its program; a retracted
        request keeps the program it already has."""
        now = self.clock()
        if req.continuum_program is None:
            req.continuum_program = self._program_key(req)
        program = self.programs.get(req.continuum_program)
        if program is None:
            program = _Program(first_entry=now, last_seen=now)
            self.programs[req.continuum_program] = program
        program.last_seen = now
        req.continuum_first_entry = program.first_entry

    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        """Run after the tree took the request's KV and before the request's own lock
        drops: pin a finished, non-final turn."""
        key = req.continuum_program
        if key is None or not req.finished():
            return
        if key in self.pins:
            self._unpin(key=key, reason="next_turn")
        now = self.clock()
        program = self.programs.get(key)
        if program is not None:
            program.last_prompt = req.origin_input_ids[:]
            program.last_seen = now
        if checkpointed and self._pinnable(req):
            self.pins[key] = _Pin(
                lock=self.tree_cache.lock(req.last_node),
                deadline=now + self.ttl_s,
                num_tokens=req.kv.cache_protected_len,
            )
            self.num_pins += 1
            self._inc_metric("increment_continuum_pins")
        self._update_gauges()

    def is_pinned(self, key: Optional[str]) -> bool:
        return key in self.pins

    def sweep(self, waiting_queue: List[Req]) -> None:
        """Drop pins past their TTL, except for programs with a request waiting, and
        forget idle programs."""
        waiting_programs = {r.continuum_program for r in waiting_queue}
        now = self.clock()
        expired = [
            key
            for key, pin in self.pins.items()
            if now >= pin.deadline and key not in waiting_programs
        ]
        for key in expired:
            self._unpin(key=key, reason="ttl")
        stale = [
            key
            for key, program in self.programs.items()
            if key not in self.pins
            and key not in waiting_programs
            and now - program.last_seen > PROGRAM_FORGET_S
        ]
        for key in stale:
            del self.programs[key]
        if expired:
            self._update_gauges()

    def unpin_for_pressure(self) -> bool:
        """Drop the pin with the latest deadline; False when nothing is pinned."""
        if not self.pins:
            return False
        key = max(self.pins, key=lambda k: self.pins[k].deadline)
        self._unpin(key=key, reason="pressure")
        self._update_gauges()
        return True

    def unpin_all(self) -> None:
        for key in list(self.pins):
            self._unpin(key=key, reason="pressure")
        self._update_gauges()

    def sort_waiting_queue(self, waiting_queue: List[Req]) -> None:
        """Pinned programs first, then by program first arrival, then by request arrival."""
        waiting_queue.sort(
            key=lambda r: (
                not self.is_pinned(r.continuum_program),
                _first_entry(r),
                r.time_stats.wait_queue_entry_time,
            )
        )

    def _program_key(self, req: Req) -> str:
        if req.session_id is not None:
            return f"s:{req.session_id}"
        matched = self._match_program(req.origin_input_ids)
        if matched is None:
            return f"r:{req.rid}"
        self.num_matches += 1
        self._inc_metric("increment_continuum_program_matches")
        return matched

    def _match_program(self, input_ids: Any) -> Optional[str]:
        best_key, best_len = None, -1
        for key, program in self.programs.items():
            matched = _extension_len(
                input_ids=input_ids,
                prompt=program.last_prompt,
                slack=self.match_slack_tokens,
            )
            if matched is not None and matched > best_len:
                best_key, best_len = key, matched
        return best_key

    def _pinnable(self, req: Req) -> bool:
        return not (
            is_last_step(req)
            or _is_abort(req.finished_reason)
            or req.last_node is None
            # A node object on RadixCache, a NodeId on UnifiedRadixCache; == covers both.
            or req.last_node == self.tree_cache.root_node_handle(req.extra_key)
        )

    def _unpin(self, *, key: str, reason: str) -> None:
        pin = self.pins.pop(key)
        self.tree_cache.unlock(pin.lock)
        self.num_unpins[reason] += 1
        self._inc_metric("increment_continuum_unpins", reason)

    def _inc_metric(self, name: str, *args: Any) -> None:
        if self.metrics_collector is not None:
            getattr(self.metrics_collector, name)(*args)

    def _update_gauges(self) -> None:
        if self.metrics_collector is not None:
            self.metrics_collector.set_continuum_pinned(
                num_programs=len(self.pins),
                num_tokens=sum(pin.num_tokens for pin in self.pins.values()),
            )


def is_last_step(req: Req) -> bool:
    custom_params = req.sampling_params.custom_params or {}
    return bool(custom_params.get("is_last_step", False))


def continuum_retraction_key(req: Req) -> tuple:
    """Keep-order key for reverse=True; the retract loop pops the end, so the running
    request whose program arrived latest goes first, and final turns go last."""
    return (is_last_step(req), -_first_entry(req))


def _first_entry(req: Req) -> float:
    # None for a request that never entered the waiting queue through assign_program.
    if req.continuum_first_entry is None:
        return req.time_stats.wait_queue_entry_time
    return req.continuum_first_entry


def _extension_len(
    *, input_ids: Any, prompt: Optional[Any], slack: int
) -> Optional[int]:
    """Common-prefix length when ``input_ids`` extends ``prompt`` up to ``slack`` tail
    tokens, else None."""
    if prompt is None:
        return None
    need = len(prompt) - slack
    if need <= 0 or len(input_ids) < need:
        return None
    # The slice compare runs in C; only the slack tail is walked in Python.
    if input_ids[:need] != prompt[:need]:
        return None
    matched = need
    limit = min(len(prompt), len(input_ids))
    while matched < limit and input_ids[matched] == prompt[matched]:
        matched += 1
    return matched


def _is_abort(finished_reason: Any) -> bool:
    from sglang.srt.managers.schedule_batch import FINISH_ABORT

    return isinstance(finished_reason, FINISH_ABORT)
