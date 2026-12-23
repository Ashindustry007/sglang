"""Raghu's vLLM Continuum experiments on SGLang, as switchable versions on top of ``ash``.

Ported from the uncommitted vLLM scheduler on the CSE291 box (snapshot 2026-12-10). Every
``raghu*`` version carries the two fixes his vLLM scheduler applies to plain Continuum:

- a program's pin is dropped as soon as its next turn is admitted (``next_turn``), not when that
  turn finishes; the running turn already holds the prefix;
- a pin whose TTL ran out during the tool gap is dropped when the next turn arrives, before the
  arrival can shield it as a waiting program.

On top of those, a version switches on (class flags):

- ``zipcache``: ZipCache 4/2-bit squeeze of every full KV chunk (``zipcache.py``);
- ``pressure``: TTL scaled by KV and queue pressure, a time-to-reuse score that sorts pins into
  hot / warm / cold (cold is not pinned), cold-then-warm pressure victims, a pin cap of half the
  pool, and an AIMD scale that halves on each pressure unpin;
- ``adaptive``: per finished turn, keep / quant_keep / move / evict by expected added seconds
  from the observed tool-gap sample. ``move`` drops the pin once HiCache holds the KV on the
  host, so the next turn loads it back; it needs ``--enable-hierarchical-cache``. As in vLLM,
  ``quant_keep`` is priced at half the memory but held at full size. This is the action set his
  verified-ttl2 adaptive runs used (vLLM 87b8bc93).
- ``adaptive2``: pins like plain Continuum; when a pin's TTL runs out it is quantize-and-moved to
  the host (released once HiCache holds it) if copying beats a re-prefill, else evicted. Every
  HiCache load-back is squeezed per layer on the load stream before the layer is ready, as vLLM
  unpacks its ZipCache-packed CPU copy into the GPU. No GPU-side squeeze of live KV.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import msgspec
import torch

from sglang.srt.managers.continuum import PROGRAM_FORGET_S, _Pin
from sglang.srt.managers.continuum_policies import raghu_rules as rules
from sglang.srt.managers.continuum_policies.runtime import RuntimeContinuum
from sglang.srt.managers.continuum_policies.zipcache import LoadBackSqueezer, ZipCacheSqueezer

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch

logger = logging.getLogger(__name__)

# The only tool bucket vLLM's adaptive scheduler fills; kept so the sample pooling matches it.
_TOOL = "tool"


class _PinMeta(msgspec.Struct):
    # hot / warm (pressure), keep / quant_keep / move (adaptive), or hot (plain).
    tier: str
    score: float  # pressure: TTR; adaptive: probability the gap fits tau
    tau_s: Optional[float] = None  # adaptive hold time; a TTL expiry records it as a censored gap
    node: Any = None  # move / quant_move: the node whose host backup releases the pin
    prompt_tokens: int = 0  # adaptive2 prices the re-prefill at the TTL drop from it


class RaghuContinuum(RuntimeContinuum):
    zipcache = False
    pressure = False
    adaptive = False
    adaptive2 = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.pin_meta: Dict[str, _PinMeta] = {}
        self.arrival_wall: Dict[str, float] = {}
        self.last_finish_wall: Dict[str, float] = {}
        self.turn_count: Dict[str, int] = {}
        self.ewma_gap: Dict[str, float] = {}
        self.num_cold = 0
        self.num_actions = {action: 0 for action in ("keep", "quant_keep", "move", "quant_move", "evict")}
        # Pressure state.
        self.ttl_scale = 1.0
        self.quiet_steps = 0
        self.p_mem = 0.0
        self.p_queue = 0.0
        self.pressured_this_step = False
        self.ttr_weights: Tuple[float, ...] = rules.HAND_TTR_WEIGHTS
        # Adaptive state.
        self.gap_samples: Dict[str, List[rules.GapObs]] = {}
        self.gap_global: List[rules.GapObs] = []
        self.min_move_s = rules.MIN_MOVE_S
        self.moved_programs: Set[str] = set()
        # Bound at startup.
        self._zip: Optional[ZipCacheSqueezer] = None
        self._allocator = None
        self._max_running_requests = 1

    def bind_runtime(
        self,
        *,
        kv_pool,
        req_to_token: torch.Tensor,
        forward_stream,
        token_to_kv_pool_allocator,
        max_running_requests: int,
        ttr_weights_path: Optional[str],
    ) -> None:
        if (self.adaptive or self.adaptive2) and self.tree_cache.cache_controller is None:
            raise ValueError("raghu-adaptive and raghu-adaptive2 need --enable-hierarchical-cache")
        if self.adaptive2:
            self.tree_cache.cache_controller.load_transform = LoadBackSqueezer(kv_pool=kv_pool)
        if self.zipcache:
            self._zip = ZipCacheSqueezer(
                kv_pool=kv_pool, req_to_token=req_to_token, forward_stream=forward_stream
            )
        self._allocator = token_to_kv_pool_allocator
        self._max_running_requests = max(1, max_running_requests)
        self.ttr_weights = rules.load_ttr_weights(ttr_weights_path)

    # ---- Scheduler hooks ----

    def assign_program(self, req: Req) -> None:
        super().assign_program(req)
        key = req.continuum_program
        self.arrival_wall[key] = time.time()
        pin = self.pins.get(key)
        # Expire before this arrival marks the program as waiting.
        if pin is not None and self.clock() >= pin.deadline and self.pin_meta[key].tier != "move":
            self._expire(key)
            self._update_gauges()

    def before_batch_result(self, batch: ScheduleBatch) -> None:
        if batch.forward_mode.is_extend():
            for req in batch.reqs:
                if req.continuum_program in self.pins and not self._move_pending(req.continuum_program):
                    self._unpin(key=req.continuum_program, reason="next_turn")
                    self._update_gauges()
        if self._zip is not None:
            self._zip.before_batch_result(batch)

    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        if self._zip is not None:
            self._zip.on_release(req)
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
            plan = self._plan_pin(req, key)
            if plan is not None:
                hold_s, meta = plan
                self.pins[key] = _Pin(
                    lock=self.tree_cache.lock(req.last_node),
                    deadline=now + hold_s,
                    num_tokens=req.kv.cache_protected_len,
                )
                self.pin_meta[key] = meta
                self.num_pins += 1
                self._inc_metric("increment_continuum_pins")
        self.last_finish_wall[key] = time.time()
        self._update_gauges()

    def sweep(self, waiting_queue: List[Req]) -> None:
        if self.adaptive or self.adaptive2:
            self._release_stored_moves()
        if self.pressure:
            self._update_pressure(waiting_queue)
            self._enforce_pin_cap()
        waiting_programs = {r.continuum_program for r in waiting_queue}
        now = self.clock()
        expired = [
            key
            for key, pin in self.pins.items()
            if now >= pin.deadline and key not in waiting_programs and self.pin_meta[key].tier != "move"
        ]
        for key in expired:
            self._expire(key)
        stale = [
            key
            for key, program in self.programs.items()
            if key not in self.pins and key not in waiting_programs and now - program.last_seen > PROGRAM_FORGET_S
        ]
        for key in stale:
            self._forget(key)
        self._update_gauges()

    def unpin_for_pressure(self) -> bool:
        if not self.pressure or not self.pins:
            return super().unpin_for_pressure()
        victim = rules.choose_victim(
            [(key, self.pin_meta[key].tier, self.pin_meta[key].score) for key in self.pins]
        )
        self._unpin(key=victim, reason="pressure")
        self._update_gauges()
        return True

    # ---- Pin decisions ----

    def _plan_pin(self, req: Req, key: str) -> Optional[Tuple[float, _PinMeta]]:
        """Hold seconds and labels for a new pin, or None to leave the turn's KV evictable."""
        last_gap = self._observe_turn(key)
        if self.adaptive:
            return self._plan_adaptive(req, key, last_gap)
        if self.pressure:
            return self._plan_pressure(req, key, last_gap)
        return self.ttl_s, _PinMeta(
            tier="hot", score=0.0, node=req.last_node, prompt_tokens=len(req.origin_input_ids)
        )

    def _observe_turn(self, key: str) -> Optional[float]:
        """Tool gap before this turn (its arrival minus the previous turn's finish), or None on a first turn."""
        previous = self.last_finish_wall.get(key)
        self.turn_count[key] = self.turn_count.get(key, 0) + 1
        if previous is None:
            return None
        return max(0.0, self.arrival_wall.get(key, previous) - previous)

    def _plan_pressure(self, req: Req, key: str, last_gap: Optional[float]) -> Optional[Tuple[float, _PinMeta]]:
        gap = 0.0 if last_gap is None else last_gap
        ewma_gap = self.ewma_gap.get(key, gap)
        if last_gap is not None:
            ewma_gap = rules.ewma(ewma_gap, gap, rules.EWMA_DECAY)
        self.ewma_gap[key] = ewma_gap
        turn = self.turn_count[key]
        ttr = rules.ttr_probability(
            turn=turn,
            prompt_tokens=len(req.origin_input_ids),
            last_gap_s=gap,
            ewma_gap_s=ewma_gap,
            weights=self.ttr_weights,
        )
        tier = rules.tier_of(ttr)
        turns = [self.turn_count.get(k, 1) for k in self.pins] + [turn]
        ttl_s = rules.pressure_ttl(
            base_ttl=self.ttl_s,
            avg_turns=sum(turns) / len(turns),
            p_mem=self.p_mem,
            p_queue=self.p_queue,
            ttl_scale=self.ttl_scale,
        )
        logger.info(
            "pressure_pin program=%s tier=%s ttr=%.3f ttl=%.3f p_mem=%.3f p_queue=%.3f",
            key, tier, ttr, ttl_s, self.p_mem, self.p_queue,
        )
        if tier == "cold":
            self.num_cold += 1
            return None
        return ttl_s, _PinMeta(tier=tier, score=ttr)

    def _plan_adaptive(self, req: Req, key: str, last_gap: Optional[float]) -> Optional[Tuple[float, _PinMeta]]:
        measured = self.tree_cache.last_load_back_s
        if last_gap is not None:
            self._observe_gap(last_gap, censored=False)
            if measured is not None and key in self.moved_programs and last_gap < measured:
                self.min_move_s = max(self.min_move_s, last_gap)
            self.moved_programs.discard(key)
        mem = float(max(req.kv.kv_committed_len, 1))
        prefill_s = len(req.origin_input_ids) / rules.PREFILL_TOKENS_PER_S
        copy_s = measured if measured is not None else prefill_s
        choice = rules.choose_action(
            samples=self.gap_samples.get(_TOOL, []),
            global_samples=self.gap_global,
            mem=mem,
            free=float(self._free_tokens()),
            average=mem,
            prefill_s=prefill_s,
            copy_out_s=copy_s,
            copy_back_s=copy_s,
            min_move_s=self.min_move_s,
        )
        self.num_actions[choice.action] += 1
        logger.info(
            "cache_action program=%s action=%s tau=%.3f p=%.3f expected_s=%.3f",
            key, choice.action, choice.tau_s, choice.probability, choice.expected_s,
        )
        if choice.action in ("keep", "quant_keep"):
            return choice.tau_s, _PinMeta(tier=choice.action, score=choice.probability, tau_s=choice.tau_s)
        if choice.action == "move":
            if self.tree_cache.is_backuped(req.last_node):
                self.moved_programs.add(key)
                return None
            # Hold the GPU copy until the host write-through lands; sweep releases it then.
            return choice.tau_s, _PinMeta(
                tier="move", score=choice.probability, tau_s=choice.tau_s, node=req.last_node
            )
        return None

    # ---- Upkeep ----

    def _observe_gap(self, gap_s: float, *, censored: bool) -> None:
        self.gap_samples.setdefault(_TOOL, []).append((gap_s, censored))
        self.gap_global.append((gap_s, censored))

    def _expire(self, key: str) -> None:
        meta = self.pin_meta[key]
        if self.adaptive2:
            self._adaptive2_on_drop(key, meta)
            return
        if self.adaptive and meta.tau_s is not None:
            self._observe_gap(meta.tau_s, censored=True)
        self._unpin(key=key, reason="ttl")

    def _adaptive2_on_drop(self, key: str, meta: _PinMeta) -> None:
        prefill_s = meta.prompt_tokens / rules.PREFILL_TOKENS_PER_S
        measured = self.tree_cache.last_load_back_s
        copy_s = measured if measured is not None else prefill_s
        choice = rules.choice_on_ttl_drop(
            prefill_s=prefill_s, copy_out_s=copy_s, copy_back_s=copy_s, probability=meta.score
        )
        self.num_actions[choice.action] += 1
        logger.info("cache_action program=%s action=%s on=ttl_drop expected_s=%.3f", key, choice.action, choice.expected_s)
        if choice.action == "quant_move" and not self.tree_cache.is_backuped(meta.node):
            # Hold the GPU copy until the host write-through lands; sweep releases it then.
            meta.tier = "move"
            return
        self._unpin(key=key, reason="ttl")
        if choice.action == "quant_move":
            self.moved_programs.add(key)

    def _move_pending(self, key: str) -> bool:
        meta = self.pin_meta.get(key)
        return meta is not None and meta.tier == "move" and not self.tree_cache.is_backuped(meta.node)

    def _release_stored_moves(self) -> None:
        stored = [
            key for key, meta in self.pin_meta.items() if meta.tier == "move" and self.tree_cache.is_backuped(meta.node)
        ]
        for key in stored:
            self._unpin(key=key, reason="pressure")
            self.moved_programs.add(key)

    def _free_tokens(self) -> int:
        return self._allocator.available_size() + self.tree_cache.evictable_size()

    def _update_pressure(self, waiting_queue: List[Req]) -> None:
        usage = 1.0 - self._free_tokens() / max(1, self._allocator.size)
        queue = min(1.0, len(waiting_queue) / self._max_running_requests)
        self.p_mem = rules.ewma(self.p_mem, usage, rules.EWMA_DECAY)
        self.p_queue = rules.ewma(self.p_queue, queue, rules.EWMA_DECAY)
        if not self.pressured_this_step:
            self.ttl_scale, self.quiet_steps = rules.scale_after_quiet(self.ttl_scale, self.quiet_steps)
        self.pressured_this_step = False

    def _enforce_pin_cap(self) -> None:
        cap = int(rules.PINNED_BLOCK_FRACTION * self._allocator.size)
        while self.pins and sum(pin.num_tokens for pin in self.pins.values()) > cap:
            self.unpin_for_pressure()

    def _unpin(self, *, key: str, reason: str) -> None:
        super()._unpin(key=key, reason=reason)
        self.pin_meta.pop(key, None)
        if reason == "pressure" and self.pressure:
            self.ttl_scale = rules.scale_after_pressure(self.ttl_scale)
            self.pressured_this_step = True

    def _forget(self, key: str) -> None:
        del self.programs[key]
        for table in (self.arrival_wall, self.last_finish_wall, self.turn_count, self.ewma_gap):
            table.pop(key, None)
        self.moved_programs.discard(key)


class RaghuZipCacheContinuum(RaghuContinuum):
    """Raghu's verified-ttl2 'continuum' arm: fixes + ZipCache."""

    zipcache = True


class RaghuPressureContinuum(RaghuContinuum):
    """Raghu's Dec 3 '--pressure-ttl' arm: fixes + pressure TTL."""

    pressure = True


class RaghuAdaptiveContinuum(RaghuContinuum):
    """Raghu's verified-ttl2 'adaptive' arm: fixes + adaptive cache action + ZipCache, host tier via HiCache."""

    zipcache = True
    adaptive = True


class RaghuAdaptive2Continuum(RaghuContinuum):
    """Raghu's adaptive2 runs (raghu2 branch): Continuum pins, quant_move or evict at the TTL drop,
    ZipCache on every HiCache load-back; no GPU squeeze. ZIPCACHE stays unset in his driver."""

    adaptive2 = True
