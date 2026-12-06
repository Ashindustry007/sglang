import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.managers.continuum import ContinuumState
from sglang.srt.managers.continuum_policies import BASE, POLICIES, make_continuum
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SYSTEM = list(range(100, 200))


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _req(rid, input_ids, session_id=None, entry=0.0, last_step=False):
    return SimpleNamespace(
        rid=rid,
        session_id=session_id,
        origin_input_ids=list(input_ids),
        continuum_program=None,
        continuum_first_entry=None,
        time_stats=SimpleNamespace(wait_queue_entry_time=entry),
        sampling_params=SimpleNamespace(custom_params={"is_last_step": last_step}),
        output_ids=[0],
    )


def _state(clock, slack=4):
    tree = SimpleNamespace(
        root_node=object(), lock=lambda node: node, unlock=lambda lock: None
    )
    return ContinuumState(
        tree_cache=tree, ttl_s=2.0, match_slack_tokens=slack, clock=clock
    )


def _finish(state, req, prompt):
    """Record ``prompt`` as the program's last finished turn, as on_release does."""
    state.programs[req.continuum_program].last_prompt = list(prompt)


class TestContinuumProgramMatch(CustomTestCase):
    def test_next_turn_joins_program_despite_rerendered_tail(self):
        clock = _Clock()
        state = _state(clock)
        turn1 = SYSTEM + [1, 2, 3, 7, 7]  # the last 2 tokens are the generation tail
        first = _req("a1", turn1)
        state.assign_program(first)
        _finish(state, first, turn1)
        # Next turn: template re-renders the tail, then appends the reply and tool output.
        turn2 = SYSTEM + [1, 2, 3, 9, 50, 51, 52]
        second = _req("a2", turn2)
        state.assign_program(second)
        self.assertEqual(second.continuum_program, first.continuum_program)
        self.assertEqual(state.num_matches, 1)

    def test_other_task_with_same_system_prompt_is_a_new_program(self):
        clock = _Clock()
        state = _state(clock)
        task_a = SYSTEM + list(range(1, 40))
        first = _req("a1", task_a)
        state.assign_program(first)
        _finish(state, first, task_a)
        other = _req("b1", SYSTEM + list(range(500, 540)))
        state.assign_program(other)
        self.assertNotEqual(other.continuum_program, first.continuum_program)
        self.assertEqual(state.num_matches, 0)

    def test_session_id_wins_over_prompt_match(self):
        clock = _Clock()
        state = _state(clock)
        first = _req("a1", SYSTEM + [1, 2])
        state.assign_program(first)
        _finish(state, first, SYSTEM + [1, 2])
        tagged = _req("x", SYSTEM + [1, 2, 3], session_id="task-9")
        state.assign_program(tagged)
        self.assertEqual(tagged.continuum_program, "s:task-9")

    def test_retracted_request_keeps_program_and_first_entry(self):
        clock = _Clock()
        state = _state(clock)
        req = _req("a1", SYSTEM)
        state.assign_program(req)
        clock.now = 5.0
        state.assign_program(req)  # re-queued after retraction
        self.assertEqual(req.continuum_program, "r:a1")
        self.assertEqual(req.continuum_first_entry, 0.0)


class TestContinuumQueueOrder(CustomTestCase):
    def test_pinned_then_program_first_arrival(self):
        """A later turn of an earlier program runs before a newer program's first turn,
        and a pinned program runs before both."""
        clock = _Clock()
        state = _state(clock)
        old = _req("a1", [1], entry=0.0)
        state.assign_program(old)
        clock.now = 1.0
        new = _req("b1", [2], entry=1.0)
        state.assign_program(new)
        clock.now = 2.0
        pinned = _req("c1", [3], entry=2.0)
        state.assign_program(pinned)
        state.pins[pinned.continuum_program] = SimpleNamespace(
            deadline=9.0, lock=None, num_tokens=1
        )
        later_turn_of_old = _req("a2", [4], entry=3.0)
        later_turn_of_old.continuum_program = old.continuum_program
        state.assign_program(later_turn_of_old)

        queue = [new, later_turn_of_old, pinned]
        state.sort_waiting_queue(queue)
        self.assertEqual([r.rid for r in queue], ["c1", "a2", "b1"])


class TestContinuumRetractionOrder(CustomTestCase):
    """The retraction loop pops from the END of the returned list."""

    def _order(self, reqs):
        publish(
            ServerArgs(
                model_path="dummy",
                schedule_policy="continuum",
                retraction_policy="continuum",
            ),
            role="test",
        )
        try:
            return ScheduleBatch._get_decode_retraction_order(reqs)
        finally:
            reset_context()

    def test_latest_program_retracted_first_final_turn_kept(self):
        early = _req("a", [1])
        early.continuum_first_entry = 1.0
        late = _req("b", [1])
        late.continuum_first_entry = 5.0
        late_final = _req("c", [1], last_step=True)
        late_final.continuum_first_entry = 9.0
        order = self._order([early, late, late_final])
        self.assertEqual(order[-1], 1)  # "b": latest non-final program
        self.assertEqual(order[0], 2)  # final turn is kept longest


class _DummyPolicy(ContinuumState):
    pass


class TestContinuumPolicyRegistry(CustomTestCase):
    def _make(self, name):
        return make_continuum(
            name,
            tree_cache=SimpleNamespace(),
            ttl_s=2.0,
            match_slack_tokens=4,
            clock=_Clock(),
        )

    def test_base_is_the_frozen_continuum_state(self):
        self.assertIs(type(self._make(BASE)), ContinuumState)

    def test_unknown_policy_fails_fast(self):
        with self.assertRaises(ValueError):
            self._make("no-such-version")

    def test_registered_version_is_built(self):
        with mock.patch.dict(POLICIES, {"dummy": f"{__name__}:_DummyPolicy"}):
            self.assertIs(type(self._make("dummy")), _DummyPolicy)

    def test_entry_must_be_a_continuum_state(self):
        with mock.patch.dict(POLICIES, {"bad": f"{__name__}:_Clock"}):
            with self.assertRaises(TypeError):
                self._make("bad")


if __name__ == "__main__":
    unittest.main()
