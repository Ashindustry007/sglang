import unittest
from types import SimpleNamespace

import torch

from sglang.srt.managers.continuum_policies import make_continuum
from sglang.srt.managers.continuum_policies import raghu_rules as rules
from sglang.srt.managers.continuum_policies.raghu import (
    RaghuAdaptive2Continuum,
    RaghuAdaptiveContinuum,
    RaghuPressureContinuum,
    RaghuZipCacheContinuum,
)
from sglang.srt.managers.continuum_policies.zipcache import (
    CHUNK_TOKENS,
    LoadBackSqueezer,
    ZipCacheSqueezer,
    split_rows,
    squeeze_chunks,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HEADS = 2
DIM = 8
POOL_ROWS = 8 * CHUNK_TOKENS


# ---- ZipCache codec ----


def _reference_roundtrip(block: torch.Tensor) -> torch.Tensor:
    """Raghu's vLLM pack/unpack on one block [rows, dim], bit packing left out (it is lossless)."""

    def tokenwise(values, bits):
        low = values.min(dim=-1, keepdim=True).values
        high = values.max(dim=-1, keepdim=True).values
        step = (high - low) / (pow(2, bits) - 1)
        constant = step == 0
        step = torch.where(constant, torch.ones_like(step), step)
        codes = ((values - low) / step).round_()
        codes = torch.where(constant, torch.zeros_like(codes), codes).clamp_(0, (1 << bits) - 1)
        return codes.to(torch.uint8).to(torch.float32) * step + low

    rows = block.shape[0]
    unimportant = min(max(1, int(rows * 0.4)), rows - 1)
    important = rows - unimportant
    scale = torch.sqrt(block.abs().max(dim=0, keepdim=True).values)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    scaled = block / scale
    return torch.cat((tokenwise(scaled[:important], 4), tokenwise(scaled[important:], 2))) * scale


class TestSqueezeChunks(CustomTestCase):
    def test_matches_reference_per_block(self):
        torch.manual_seed(0)
        values = torch.randn(5, CHUNK_TOKENS * HEADS, DIM) * 3
        squeezed, ok = squeeze_chunks(values)
        self.assertTrue(bool(ok.all()))
        for chunk in range(values.shape[0]):
            torch.testing.assert_close(squeezed[chunk], _reference_roundtrip(values[chunk]))

    def test_first_sixty_percent_of_rows_keep_four_bits(self):
        self.assertEqual(split_rows(32), 20)
        self.assertEqual(split_rows(2), 1)
        values = torch.randn(1, 32, DIM)
        squeezed, _ = squeeze_chunks(values)
        error = (squeezed - values).abs()[0]
        self.assertLess(error[:20].mean(), error[20:].mean())

    def test_constant_chunk_passes_the_error_bound(self):
        """vLLM counts a constant row's step as 1 in the bound; a 0 step rejected every flat chunk."""
        values = torch.full((1, 32, DIM), 0.5)
        squeezed, ok = squeeze_chunks(values)
        self.assertTrue(bool(ok.all()))
        torch.testing.assert_close(squeezed, values)


# ---- ZipCache bookkeeping ----


def _pool(dtype):
    store_dtype = torch.uint8 if dtype == torch.float8_e4m3fn else dtype
    buffers = [torch.randn(POOL_ROWS, HEADS, DIM).to(dtype) for _ in range(2)]
    if store_dtype != dtype:
        buffers = [b.view(store_dtype) for b in buffers]
    return SimpleNamespace(
        k_buffer=[buffers[0]], v_buffer=[buffers[1]], dtype=dtype, store_dtype=store_dtype, start_layer=0
    )


def _zip_req(rid, committed, retraction_count=0):
    return SimpleNamespace(
        rid=rid,
        retraction_count=retraction_count,
        kv=SimpleNamespace(kv_committed_len=committed, holds_kv=True, req_pool_idx=0),
        finished=lambda: False,
    )


def _batch(reqs, prefix_lens=None):
    extend = prefix_lens is not None
    return SimpleNamespace(reqs=reqs, prefix_lens=prefix_lens, forward_mode=SimpleNamespace(is_extend=lambda: extend))


class TestZipCacheSqueezer(CustomTestCase):
    def _squeezer(self, dtype=torch.float16):
        pool = _pool(dtype)
        # Positions map to slots in reverse, so a position-vs-slot mixup shows up.
        req_to_token = torch.arange(POOL_ROWS - 1, -1, -1, dtype=torch.int32).view(1, -1)
        return ZipCacheSqueezer(kv_pool=pool, req_to_token=req_to_token, forward_stream=None), pool, req_to_token

    def _changed(self, pool, before, req_to_token):
        slots = req_to_token[0].long()
        changed = (pool.k_buffer[0][slots] != before[slots]).reshape(len(slots), -1).any(dim=1)
        return changed.nonzero().flatten().tolist()

    def test_squeezes_each_full_owned_chunk_once(self):
        squeezer, pool, req_to_token = self._squeezer()
        before = pool.k_buffer[0].clone()
        req = _zip_req("a", committed=40)
        # A 5-token prefix-cache hit: chunk 0 is shared, so this request starts at chunk 1.
        squeezer.before_batch_result(_batch([req], prefix_lens=[5]))
        self.assertEqual(self._changed(pool, before, req_to_token), list(range(16, 32)))
        once = pool.k_buffer[0].clone()
        squeezer.before_batch_result(_batch([req]))
        torch.testing.assert_close(pool.k_buffer[0], once)
        req.kv.kv_committed_len = 50
        squeezer.before_batch_result(_batch([req]))
        self.assertEqual(self._changed(pool, before, req_to_token), list(range(16, 48)))

    def test_release_squeezes_last_full_chunk_and_forgets(self):
        squeezer, pool, req_to_token = self._squeezer()
        before = pool.k_buffer[0].clone()
        req = _zip_req("a", committed=20)
        squeezer.before_batch_result(_batch([req], prefix_lens=[0]))
        req.kv.kv_committed_len = 37
        squeezer.on_release(req)
        # Chunks 0 and 1 are full; the 5 tokens of chunk 2 keep full precision.
        self.assertEqual(self._changed(pool, before, req_to_token), list(range(0, 32)))
        self.assertNotIn("a", squeezer._chunks)

    def test_retraction_restarts_tracking(self):
        squeezer, _, _ = self._squeezer()
        squeezer.before_batch_result(_batch([_zip_req("a", committed=16)], prefix_lens=[0]))
        retried = _zip_req("a", committed=32, retraction_count=1)
        squeezer.before_batch_result(_batch([retried]))
        self.assertEqual(squeezer.num_squeezed_chunks, 1)
        squeezer.before_batch_result(_batch([retried], prefix_lens=[16]))
        self.assertEqual(squeezer.num_squeezed_chunks, 2)

    def test_fp8_pool_round_trips_through_uint8_storage(self):
        squeezer, pool, req_to_token = self._squeezer(dtype=torch.float8_e4m3fn)
        before = pool.k_buffer[0].clone()
        squeezer.before_batch_result(_batch([_zip_req("a", committed=16)], prefix_lens=[0]))
        self.assertEqual(pool.k_buffer[0].dtype, torch.uint8)
        self.assertTrue(set(self._changed(pool, before, req_to_token)) <= set(range(16)))
        self.assertTrue(bool(torch.isfinite(pool.k_buffer[0].view(torch.float8_e4m3fn).float()).all()))

    def test_rejects_paged_layout(self):
        paged = SimpleNamespace(k_buffer=[torch.zeros(2, HEADS, CHUNK_TOKENS, DIM)], v_buffer=[], dtype=torch.float16, store_dtype=torch.float16)
        with self.assertRaises(ValueError):
            ZipCacheSqueezer(kv_pool=paged, req_to_token=torch.zeros(1, 1, dtype=torch.int32), forward_stream=None)


# ---- Ported rules: Raghu's vLLM tests (swesmith/tests/test_pressure_ttl.py, test_cache_policy.py) ----


class TestRaghuRules(CustomTestCase):
    def test_pressure_ttl_shrinks_when_memory_and_queue_rise(self):
        calm = rules.pressure_ttl(base_ttl=2.0, avg_turns=1.0, p_mem=0.0, p_queue=0.0, ttl_scale=1.0)
        tight = rules.pressure_ttl(base_ttl=2.0, avg_turns=1.0, p_mem=1.0, p_queue=1.0, ttl_scale=1.0)
        self.assertAlmostEqual(calm, 2.2)
        self.assertLess(tight, calm)

    def test_aimd_clamps(self):
        self.assertAlmostEqual(rules.scale_after_pressure(0.3), 0.25)
        self.assertEqual(rules.scale_after_quiet(1.0, 6), (1.0, 7))
        scale, steps = rules.scale_after_quiet(1.0, 7)
        self.assertAlmostEqual(scale, 1.1)
        self.assertEqual(steps, 0)
        self.assertAlmostEqual(rules.scale_after_quiet(1.95, 7)[0], 2.0)

    def test_tiers_and_victim_order(self):
        self.assertEqual(rules.tier_of(0.2), "hot")
        self.assertEqual(rules.tier_of(0.5), "warm")
        self.assertEqual(rules.tier_of(0.9), "cold")
        pins = [("hot-long", "hot", 0.95), ("warm-short", "warm", 0.45), ("warm-long", "warm", 0.69)]
        self.assertEqual(rules.choose_victim(pins), "warm-long")

    def _choice(self, samples, free, prefill_s, copy_s, min_move_s=2.0):
        return rules.choose_action(
            samples=samples, global_samples=[], mem=10.0, free=free, average=10.0,
            prefill_s=prefill_s, copy_out_s=copy_s, copy_back_s=copy_s, min_move_s=min_move_s,
        )

    def test_action_choice_matches_vllm_cases(self):
        self.assertEqual(self._choice([(0.5, False)] * 4, 10.0, 20.0, 3.0).action, "keep")
        self.assertEqual(self._choice([(5.0, False)] * 4, 6.0, 20.0, 3.0).action, "quant_keep")
        self.assertEqual(self._choice([(5.0, False)] * 4, 4.0, 20.0, 3.0).action, "move")
        self.assertEqual(self._choice([(5.0, False)] * 4, 4.0, 0.2, 3.0).action, "evict")
        self.assertEqual(self._choice([(0.5, False), (5.0, False)], 10.0, 20.0, 0.01).action, "keep")

    def test_ttl_drop_choice_matches_vllm_adaptive2_cases(self):
        moved = rules.choice_on_ttl_drop(prefill_s=20.0, copy_out_s=3.0, copy_back_s=3.0, probability=1.0)
        self.assertEqual(moved.action, "quant_move")
        evicted = rules.choice_on_ttl_drop(prefill_s=0.2, copy_out_s=3.0, copy_back_s=3.0, probability=1.0)
        self.assertEqual(evicted.action, "evict")

    def test_censored_gap_counts_only_when_it_already_exceeds_tau(self):
        self.assertEqual(rules.probability_le([(3.0, True)], 2.0), 0.0)
        self.assertEqual(rules.probability_le([(1.0, True)], 2.0), 0.0)  # unknown: dropped, no evidence
        self.assertEqual(rules.probability_le([(1.0, True), (1.0, False)], 2.0), 1.0)


# ---- Raghu versions on fake caches ----


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class _Tree:
    """Just enough of a tree cache for pins: locks count holders; backups are a set of nodes."""

    def __init__(self):
        self.locks = {}
        self.backed_up = set()
        self.cache_controller = SimpleNamespace(load_transform=None)
        self.last_load_back_s = None
        self.evictable = 0

    def lock(self, node):
        self.locks[node] = self.locks.get(node, 0) + 1
        return node

    def unlock(self, lock):
        self.locks[lock] -= 1

    def root_node_handle(self, extra_key=None):
        return "root"

    def is_backuped(self, node):
        return node in self.backed_up

    def evictable_size(self):
        return self.evictable


def _version(name, clock, tree, *, free=1000, size=1000):
    state = make_continuum(name, tree_cache=tree, ttl_s=2.0, match_slack_tokens=4, clock=clock)
    allocator = SimpleNamespace(available_size=lambda: free, size=size)
    pool = _pool(torch.float16)
    state.bind_runtime(
        kv_pool=pool, req_to_token=torch.zeros(1, POOL_ROWS, dtype=torch.int32), forward_stream=None,
        token_to_kv_pool_allocator=allocator, max_running_requests=4, ttr_weights_path=None,
    )
    return state


def _turn(rid, session, node, tokens=100):
    return SimpleNamespace(
        rid=rid,
        session_id=session,
        origin_input_ids=list(range(tokens)),
        continuum_program=None,
        continuum_first_entry=None,
        time_stats=SimpleNamespace(wait_queue_entry_time=0.0),
        sampling_params=SimpleNamespace(custom_params={}),
        finished_reason=None,
        finished=lambda: True,
        last_node=node,
        extra_key=None,
        retraction_count=0,
        kv=SimpleNamespace(cache_protected_len=tokens, kv_committed_len=tokens, holds_kv=True, req_pool_idx=0),
    )


class TestRaghuVersions(CustomTestCase):
    def test_registry_builds_each_version(self):
        tree = _Tree()
        self.assertIsInstance(_version("raghu-zipcache", _Clock(), tree), RaghuZipCacheContinuum)
        self.assertIsInstance(_version("raghu-pressure", _Clock(), tree), RaghuPressureContinuum)
        self.assertIsInstance(_version("raghu-adaptive", _Clock(), tree), RaghuAdaptiveContinuum)
        state = _version("raghu-adaptive2", _Clock(), tree)
        self.assertIsInstance(state, RaghuAdaptive2Continuum)
        self.assertIsInstance(tree.cache_controller.load_transform, LoadBackSqueezer)

    def test_adaptive_refuses_to_start_without_hicache(self):
        tree = _Tree()
        tree.cache_controller = None
        for name in ("raghu-adaptive", "raghu-adaptive2"):
            with self.assertRaises(ValueError):
                _version(name, _Clock(), tree)

    def test_next_turn_admission_drops_the_pin(self):
        clock, tree = _Clock(), _Tree()
        state = _version("raghu", clock, tree)
        first = _turn("t1", "s", node="n1")
        state.assign_program(first)
        state.on_release(first, checkpointed=True)
        self.assertEqual(tree.locks["n1"], 1)
        second = _turn("t2", "s", node="n2")
        state.assign_program(second)
        state.before_batch_result(_batch([second], prefix_lens=[0]))
        self.assertEqual(tree.locks["n1"], 0)
        self.assertEqual(state.num_unpins["next_turn"], 1)

    def test_arrival_after_ttl_expires_the_pin(self):
        """Base Continuum keeps an expired pin once its program has a waiting request; raghu drops it."""
        clock, tree = _Clock(), _Tree()
        state = _version("raghu", clock, tree)
        first = _turn("t1", "s", node="n1")
        state.assign_program(first)
        state.on_release(first, checkpointed=True)
        clock.now = 5.0
        second = _turn("t2", "s", node="n2")
        state.assign_program(second)
        state.sweep(waiting_queue=[second])
        self.assertNotIn(second.continuum_program, state.pins)
        self.assertEqual(state.num_unpins["ttl"], 1)

    def test_pressure_leaves_cold_turns_unpinned(self):
        clock, tree = _Clock(), _Tree()
        state = _version("raghu-pressure", clock, tree)
        state.ttr_weights = (5.0, 0.0, 0.0, 0.0, 0.0)  # every turn scores cold
        turn = _turn("t1", "s", node="n1")
        state.assign_program(turn)
        state.on_release(turn, checkpointed=True)
        self.assertEqual(state.pins, {})
        self.assertEqual(state.num_cold, 1)

    def test_pressure_cap_halves_the_ttl_scale(self):
        clock, tree = _Clock(), _Tree()
        state = _version("raghu-pressure", clock, tree, size=150)
        turn = _turn("t1", "s", node="n1", tokens=100)  # 100 pinned > half of 150
        state.assign_program(turn)
        state.on_release(turn, checkpointed=True)
        state.sweep(waiting_queue=[])
        self.assertEqual(state.pins, {})
        self.assertEqual(state.num_unpins["pressure"], 1)
        self.assertLess(state.ttl_scale, 1.0)

    def test_adaptive_move_holds_until_the_host_copy_lands(self):
        clock, tree = _Clock(), _Tree()
        state = _version("raghu-adaptive", clock, tree, free=10)  # 100-token turn does not fit
        state.gap_global = [(5.0, False)] * 4
        state.gap_samples = {"tool": [(5.0, False)] * 4}
        tree.last_load_back_s = 0.01
        turn = _turn("t1", "s", node="n1", tokens=2800 * 5)  # 5 s to prefill again
        state.assign_program(turn)
        state.on_release(turn, checkpointed=True)
        key = turn.continuum_program
        self.assertEqual(state.pin_meta[key].tier, "move")
        clock.now = 100.0
        state.sweep(waiting_queue=[])
        self.assertIn(key, state.pins)  # a pending move never expires by TTL
        tree.backed_up.add("n1")
        state.sweep(waiting_queue=[])
        self.assertNotIn(key, state.pins)
        self.assertIn(key, state.moved_programs)

    def test_adaptive_ttl_expiry_records_a_censored_gap(self):
        clock, tree = _Clock(), _Tree()
        state = _version("raghu-adaptive", clock, tree)
        turn = _turn("t1", "s", node="n1")
        state.assign_program(turn)
        state.on_release(turn, checkpointed=True)
        tau = state.pin_meta[turn.continuum_program].tau_s
        clock.now = 100.0
        state.sweep(waiting_queue=[])
        self.assertEqual(state.gap_global[-1], (tau, True))

    def _adaptive2_pinned(self, tokens, backed_up):
        clock, tree = _Clock(), _Tree()
        state = _version("raghu-adaptive2", clock, tree)
        tree.last_load_back_s = 0.1
        turn = _turn("t1", "s", node="n1", tokens=tokens)
        if backed_up:
            tree.backed_up.add("n1")
        state.assign_program(turn)
        state.on_release(turn, checkpointed=True)
        self.assertEqual(state.pin_meta[turn.continuum_program].tier, "hot")  # pins like plain Continuum
        clock.now = 5.0
        state.sweep(waiting_queue=[])
        return state, tree, turn.continuum_program

    def test_adaptive2_quant_moves_at_ttl_when_copy_beats_prefill(self):
        state, _, key = self._adaptive2_pinned(tokens=2800 * 5, backed_up=True)
        self.assertNotIn(key, state.pins)
        self.assertEqual(state.num_actions["quant_move"], 1)
        self.assertIn(key, state.moved_programs)

    def test_adaptive2_holds_quant_move_until_the_host_copy_lands(self):
        state, tree, key = self._adaptive2_pinned(tokens=2800 * 5, backed_up=False)
        self.assertEqual(state.pin_meta[key].tier, "move")
        tree.backed_up.add("n1")
        state.sweep(waiting_queue=[])
        self.assertNotIn(key, state.pins)

    def test_adaptive2_evicts_at_ttl_when_prefill_is_cheaper(self):
        state, _, key = self._adaptive2_pinned(tokens=100, backed_up=True)  # 0.04 s prefill < 0.6 s copy
        self.assertNotIn(key, state.pins)
        self.assertEqual(state.num_actions["evict"], 1)
        self.assertNotIn(key, state.moved_programs)


class TestLoadBackSqueezer(CustomTestCase):
    def test_squeezes_only_the_loaded_slots_of_the_finished_layer(self):
        pool = _pool(torch.float16)
        pool.k_buffer.append(pool.k_buffer[0].clone())
        pool.v_buffer.append(pool.v_buffer[0].clone())
        before = [b.clone() for b in (*pool.k_buffer, *pool.v_buffer)]
        loaded = torch.arange(40, 40 + 2 * CHUNK_TOKENS + 5)  # two full chunks + a partial one
        LoadBackSqueezer(kv_pool=pool)(1, loaded)
        torch.testing.assert_close(pool.k_buffer[0], before[0])  # layer 0 untouched
        changed = (pool.k_buffer[1] != before[1]).reshape(POOL_ROWS, -1).any(dim=1).nonzero().flatten().tolist()
        self.assertTrue(changed)
        self.assertTrue(set(changed) <= set(range(40, 40 + 2 * CHUNK_TOKENS)))


if __name__ == "__main__":
    unittest.main()
