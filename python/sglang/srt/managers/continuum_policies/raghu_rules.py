"""Pure rules of Raghu's vLLM Continuum experiments, ported unchanged in math and constants.

Sources (codeFafnir CSE291 box, third_party/vllm, uncommitted as of 2026-12-10):
``vllm/v1/core/sched/pressure_ttl.py`` (pressure-scaled TTL, time-to-reuse score, pin tiers) and
``vllm/v1/core/sched/cache_policy.py`` (keep / quant_keep / move / evict chooser).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import msgspec

# ---- Pressure TTL (pressure_ttl.py) ----

PinTier = Literal["hot", "warm", "cold"]

ALPHA = 0.1
BETA = 1.0
GAMMA = 1.0
EWMA_DECAY = 0.5
AIMD_MULT = 0.5
AIMD_ADD = 0.1
SCALE_MIN = 0.25
SCALE_MAX = 2.0
QUIET_STEPS = 8
HOT_MAX = 0.4
WARM_MAX = 0.7
PINNED_BLOCK_FRACTION = 0.5
# bias, turn index, prompt tokens / 1000, last tool gap seconds, ewma gap seconds
HAND_TTR_WEIGHTS: Tuple[float, ...] = (0.0, 0.05, 0.3, 0.8, 0.5)


def ewma(previous: float, sample: float, decay: float) -> float:
    return decay * previous + (1.0 - decay) * sample


def pressure_ttl(
    *,
    base_ttl: float,
    avg_turns: float,
    p_mem: float,
    p_queue: float,
    ttl_scale: float,
) -> float:
    return base_ttl * ttl_scale * (1.0 + ALPHA * avg_turns) / (1.0 + BETA * p_mem + GAMMA * p_queue)


def scale_after_pressure(scale: float) -> float:
    return max(SCALE_MIN, scale * AIMD_MULT)


def scale_after_quiet(scale: float, quiet_steps: int) -> Tuple[float, int]:
    steps = quiet_steps + 1
    if steps < QUIET_STEPS:
        return scale, steps
    return min(SCALE_MAX, scale + AIMD_ADD), 0


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    z = math.exp(value)
    return z / (1.0 + z)


def ttr_probability(
    *, turn: int, prompt_tokens: int, last_gap_s: float, ewma_gap_s: float, weights: Sequence[float]
) -> float:
    """Logistic score that the next turn comes late (a long tool gap); higher pins colder."""
    features = (1.0, float(turn), prompt_tokens / 1000.0, last_gap_s, ewma_gap_s)
    if len(weights) != len(features):
        raise ValueError(f"ttr features {len(features)} != weights {len(weights)}")
    return _sigmoid(sum(f * w for f, w in zip(features, weights)))


def tier_of(ttr: float) -> PinTier:
    if ttr < HOT_MAX:
        return "hot"
    if ttr < WARM_MAX:
        return "warm"
    return "cold"


def choose_victim(pins: Sequence[Tuple[str, PinTier, float]]) -> str:
    """Cold, then warm, then hot; within a tier the highest TTR first; the key breaks ties."""
    if not pins:
        raise ValueError("choose_victim requires at least one pin")
    rank = {"cold": 0, "warm": 1, "hot": 2}
    return min(pins, key=lambda pin: (rank[pin[1]], -pin[2], pin[0]))[0]


def load_ttr_weights(path: Optional[str]) -> Tuple[float, ...]:
    if not path:
        return HAND_TTR_WEIGHTS
    weights = tuple(float(v) for v in json.loads(Path(path).read_text()))
    if len(weights) != len(HAND_TTR_WEIGHTS):
        raise ValueError(f"TTR weights need {len(HAND_TTR_WEIGHTS)} numbers, got {len(weights)}")
    return weights


# ---- Adaptive cache action (cache_policy.py) ----

# quant_move comes from adaptive2 (cache_policy.py on the box, 2026-12-21).
Action = Literal["keep", "quant_keep", "move", "quant_move", "evict"]
GapObs = Tuple[float, bool]  # (gap seconds, censored: the gap was at least this long)
CAP_S = 8.0
FALLBACK_COUNT = 100
QUANT_FACTOR = 2.0
QUANT_OVERHEAD_S = 0.5
MIN_MOVE_S = 2.0
# vLLM's prefill estimate for this model on the L4: 2800 prompt tokens per second.
PREFILL_TOKENS_PER_S = 2800.0


class CacheChoice(msgspec.Struct, frozen=True):
    action: Action
    tau_s: float
    probability: float
    expected_s: float


def usable_samples(samples: List[GapObs], global_samples: List[GapObs]) -> List[GapObs]:
    exact = [obs for obs in samples if not obs[1]]
    if len(exact) >= FALLBACK_COUNT:
        return samples
    return samples + global_samples


def probability_le(samples: List[GapObs], tau_s: float) -> float:
    known: List[bool] = []
    for gap_s, censored in samples:
        if not censored:
            known.append(gap_s <= tau_s)
        elif gap_s >= tau_s:
            known.append(False)
    if not known:
        return 0.0
    return sum(1 for hit in known if hit) / len(known)


def candidate_taus(samples: List[GapObs]) -> List[float]:
    taus = {min(CAP_S, gap_s) for gap_s, censored in samples if not censored and gap_s > 0.0}
    if not taus:
        return [min(CAP_S, 2.0)]
    return sorted(taus)


def _hold_cost(mem: float, average: float, tau_s: float, probability: float, prefill_s: float) -> float:
    return (mem / average) * tau_s + (1.0 - probability) * prefill_s


def choose_action(
    *,
    samples: List[GapObs],
    global_samples: List[GapObs],
    mem: float,
    free: float,
    average: float,
    prefill_s: float,
    copy_out_s: float,
    copy_back_s: float,
    min_move_s: float,
    quant_factor: float = QUANT_FACTOR,
    quant_overhead_s: float = QUANT_OVERHEAD_S,
) -> CacheChoice:
    """Cheapest expected added seconds; ``mem`` and ``free`` share a unit (vLLM blocks, SGLang tokens)."""
    if mem <= 0.0 or average <= 0.0 or quant_factor <= 1.0:
        raise ValueError("mem and average must be positive and quant_factor > 1")
    pool = usable_samples(samples, global_samples)
    taus = candidate_taus(pool)
    if mem <= free:
        return min(
            (
                CacheChoice("keep", tau_s, p, _hold_cost(mem, average, tau_s, p, prefill_s))
                for tau_s in taus
                for p in (probability_le(pool, tau_s),)
            ),
            key=lambda choice: choice.expected_s,
        )
    best: Optional[CacheChoice] = None
    for tau_s in taus:
        p = probability_le(pool, tau_s)
        options: List[Tuple[Action, float]] = []
        if mem / quant_factor <= free:
            options.append(
                ("quant_keep", _hold_cost(mem / quant_factor, average, tau_s, p, prefill_s) + quant_overhead_s)
            )
        if tau_s >= min_move_s:
            options.append(("move", copy_out_s + p * copy_back_s))
        options.append(("evict", prefill_s))
        for action, expected_s in options:
            if best is None or expected_s < best.expected_s:
                best = CacheChoice(action, tau_s, p, expected_s)
    assert best is not None
    return best


def choice_on_ttl_drop(
    *, prefill_s: float, copy_out_s: float, copy_back_s: float, probability: float
) -> CacheChoice:
    """adaptive2: when a pin's TTL runs out, quantize-and-move it to the host if that beats a re-prefill."""
    move_s = copy_out_s + probability * copy_back_s + QUANT_OVERHEAD_S
    if move_s < prefill_s:
        return CacheChoice("quant_move", 0.0, probability, move_s)
    return CacheChoice("evict", 0.0, probability, prefill_s)
