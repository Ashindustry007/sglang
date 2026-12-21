"""Continuum versions that also act on the scheduler's batches and KV pool, not only on pins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.managers.continuum import ContinuumState

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class RuntimeContinuum(ContinuumState):
    """The scheduler binds the KV pool once and calls ``before_batch_result`` before each batch's results."""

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
        """``forward_stream`` is None when forwards run on the scheduler's own stream."""

    def before_batch_result(self, batch: ScheduleBatch) -> None:
        """Runs while every forward that wrote this batch's committed KV is already queued."""
