import unittest
import unittest.mock
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.managers.continuum import ContinuumState
from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _plain_cache():
    allocator = unittest.mock.Mock()
    allocator.device = torch.device("cpu")
    return RadixCache.create_simulated(mock_allocator=allocator)


def _unified_cache():
    kv_pool = MHATokenToKVPool(
        size=64,
        page_size=1,
        dtype=torch.float16,
        head_num=2,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=64,
        dtype=torch.float16,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    return UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            eviction_policy="lru",
            tree_components=(ComponentType.FULL,),
        )
    )


class _PinCases:
    """Pin semantics that must hold on every radix tree the scheduler can build."""

    def make_cache(self):
        raise NotImplementedError

    def setUp(self):
        self.cache = self.make_cache()
        self.clock = _Clock()
        self.state = ContinuumState(
            tree_cache=self.cache, ttl_s=2.0, match_slack_tokens=4, clock=self.clock
        )

    def _finished_turn(self, rid, tokens, *, finished_reason=None, last_step=False):
        """A request whose KV the tree already holds, as after checkpoint()."""
        key = RadixKey(array("q", tokens))
        allocator = self.cache.token_to_kv_pool_allocator
        value = (
            allocator.alloc(len(tokens)).to(torch.int64)
            if isinstance(self.cache, UnifiedRadixCache)
            else torch.arange(len(tokens), dtype=torch.int64)
        )
        self.cache.insert(InsertParams(key=key, value=value))
        node = self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
        req = SimpleNamespace(
            rid=rid,
            session_id=None,
            extra_key=None,
            origin_input_ids=array("q", tokens),
            continuum_program=None,
            continuum_first_entry=None,
            time_stats=SimpleNamespace(wait_queue_entry_time=0.0),
            sampling_params=SimpleNamespace(custom_params={"is_last_step": last_step}),
            finished_reason=finished_reason or FINISH_LENGTH(length=1),
            last_node=node,
            kv=SimpleNamespace(cache_protected_len=len(tokens)),
        )
        req.finished = lambda: True
        self.state.assign_program(req)
        return req

    def test_pinned_turn_survives_eviction_until_ttl(self):
        req = self._finished_turn("a1", [1, 2, 3, 4])
        self.state.on_release(req, checkpointed=True)
        self.assertEqual(self.cache.evictable_size(), 0)
        self.cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(self.cache.protected_size(), 4)

        self.clock.now = 2.5
        self.state.sweep(waiting_queue=[])
        self.assertEqual(self.state.num_unpins["ttl"], 1)
        self.assertEqual(self.cache.evictable_size(), 4)

    def test_sweep_keeps_pin_while_program_has_a_waiting_request(self):
        req = self._finished_turn("a1", [1, 2, 3, 4])
        self.state.on_release(req, checkpointed=True)
        self.clock.now = 9.0
        waiting = SimpleNamespace(continuum_program=req.continuum_program)
        self.state.sweep(waiting_queue=[waiting])
        self.assertTrue(self.state.is_pinned(req.continuum_program))

    def test_next_turn_releases_previous_pin(self):
        turn1 = self._finished_turn("a1", list(range(1, 11)))
        self.state.on_release(turn1, checkpointed=True)
        turn2 = self._finished_turn("a2", list(range(1, 13)))
        self.assertEqual(turn2.continuum_program, turn1.continuum_program)
        self.state.on_release(turn2, checkpointed=True)
        self.assertEqual(self.state.num_unpins["next_turn"], 1)
        self.assertEqual(len(self.state.pins), 1)
        # Only the new turn's path is locked; nothing leaks a lock_ref.
        self.assertEqual(self.cache.protected_size(), 12)

    def test_no_pin_for_final_turn_or_abort(self):
        final = self._finished_turn("a1", [1, 2, 3], last_step=True)
        self.state.on_release(final, checkpointed=True)
        aborted = self._finished_turn("b1", [7, 8, 9], finished_reason=FINISH_ABORT())
        self.state.on_release(aborted, checkpointed=True)
        self.assertEqual(self.state.pins, {})
        self.assertEqual(self.cache.protected_size(), 0)

    def test_pressure_drops_latest_deadline_first(self):
        early = self._finished_turn("a1", [1, 2, 3])
        self.state.on_release(early, checkpointed=True)
        self.clock.now = 1.0
        late = self._finished_turn("b1", [7, 8, 9])
        self.state.on_release(late, checkpointed=True)
        self.assertTrue(self.state.unpin_for_pressure())
        self.assertTrue(self.state.is_pinned(early.continuum_program))
        self.assertFalse(self.state.is_pinned(late.continuum_program))
        self.state.unpin_all()
        self.assertFalse(self.state.unpin_for_pressure())
        self.assertEqual(self.cache.protected_size(), 0)


class TestContinuumPinRadixCache(_PinCases, CustomTestCase):
    def make_cache(self):
        return _plain_cache()


class TestContinuumPinUnifiedRadixCache(_PinCases, CustomTestCase):
    def make_cache(self):
        return _unified_cache()


if __name__ == "__main__":
    unittest.main()
