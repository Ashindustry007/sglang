"""Continuum versions, picked at launch with ``--continuum-policy``.

``base`` is the frozen Continuum in ``managers/continuum.py`` (git tag ``continuum-base``):
fixed-TTL pins and program-level FCFS. Never edit it to run an experiment. An experiment is
a subclass of ``ContinuumState`` in its own module here, overriding only the hooks it changes
(``on_release``, ``sweep``, ``unpin_for_pressure``, ``sort_waiting_queue``, ...), plus one
line in ``POLICIES``. Switching versions is a relaunch with another name, so every version
can be compared against ``base`` on the same workload and kept or dropped by its score.

Entries are "module:Class" strings, imported only when chosen, so the argument check can
list the names without importing scheduler code.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Tuple

if TYPE_CHECKING:
    from sglang.srt.managers.continuum import ContinuumState

BASE = "base"

POLICIES = {
    BASE: "sglang.srt.managers.continuum:ContinuumState",
}


def policy_names() -> Tuple[str, ...]:
    return tuple(POLICIES)


def check_policy(name: str) -> None:
    if name not in POLICIES:
        raise ValueError(
            f"unknown --continuum-policy {name!r}; known: {', '.join(policy_names())}"
        )


def policy_class(name: str) -> type:
    from sglang.srt.managers.continuum import ContinuumState

    check_policy(name)
    module_name, class_name = POLICIES[name].split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, ContinuumState)):
        raise TypeError(
            f"continuum policy {name!r} -> {POLICIES[name]} is not a ContinuumState"
        )
    return cls


def make_continuum(name: str, **kwargs: Any) -> ContinuumState:
    """Build the chosen version with ContinuumState's constructor arguments."""
    return policy_class(name)(**kwargs)
