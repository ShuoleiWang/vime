from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator

import ray
import torch
import torch.distributed as dist
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerSendWeightsArgs, NCCLWeightTransferEngine

from vime.utils.distributed_utils import get_gloo_group

from ..megatron_to_hf import supports_shard_local_conversion
from .checkpoint_delta import (
    CheckpointDeltaBuilder,
    CheckpointDeltaChunk,
    CheckpointDeltaSource,
    SparseCheckpointPatch,
)
from .megatron_shard_delta import MegatronShardDeltaSource
from .update_weight_from_distributed import UpdateWeightFromDistributed

logger = logging.getLogger(__name__)


class UpdateWeightFromCheckpointDelta(UpdateWeightFromDistributed):
    """Send sparse checkpoint patches while preserving native vLLM loading."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.quantization_config is not None:
            raise NotImplementedError("VIME direct DWU does not support quantized models")

        use_shard_source = False
        if self._hf_weight_iterator is None:
            use_shard_source = supports_shard_local_conversion(self.model_name) and MegatronShardDeltaSource.supports(
                self.args
            )
        if use_shard_source:
            self._wire_source = CheckpointDeltaBuilder()
            self._shard_source = MegatronShardDeltaSource(
                self.args,
                self.model,
                model_name=self.model_name,
                max_bucket_bytes=self.args.update_weight_buffer_size,
            )
        else:
            # Bridge mode and non-separable raw converters use full-export diff.
            self._wire_source = CheckpointDeltaSource()
            self._shard_source = None
        self._shard_update_active = False

    def _get_weight_update_commit(self):
        return self._wire_source.commit

    @torch.no_grad()
    def update_weights(self) -> None:
        is_source = getattr(self, "_is_pp_src_rank", False)
        self._shard_update_active = self._shard_source is not None and self._shard_source.is_seeded
        base_version = self.weight_version
        started_at = time.perf_counter()
        try:
            if self._shard_update_active:
                self._run_all_rank_phase(
                    "begin the shard-local checkpoint update",
                    lambda: self._shard_source.begin_update(
                        base_version=base_version,
                        target_version=base_version + 1,
                    ),
                )

            def begin_wire_update() -> None:
                if isinstance(self._wire_source, CheckpointDeltaBuilder):
                    self._wire_source.begin_update(
                        base_version=base_version,
                        target_version=base_version + 1,
                        encoding="indices" if self._shard_update_active else "dense",
                    )
                else:
                    self._wire_source.begin_update(
                        base_version=base_version,
                        target_version=base_version + 1,
                    )

            self._run_source_phase("begin the checkpoint delta transfer", begin_wire_update)
            super().update_weights()
        except BaseException:
            if self._shard_source is not None:
                self._shard_source.abort()
            if is_source:
                self._wire_source.abort()
            raise
        if not is_source:
            return

        if self._shard_update_active:
            total_elements = self._shard_source.total_elements
            changed_elements = self._shard_source.changed_elements
        else:
            total_elements = self._wire_source.total_elements
            changed_elements = self._wire_source.changed_elements
        density = changed_elements / total_elements if total_elements else 0.0
        elapsed = time.perf_counter() - started_at
        metrics = {
            "weight_sync/is_dense_seed": float(not self._shard_update_active and self._wire_source.is_seed_update),
            "weight_sync/total_elements": float(total_elements),
            "weight_sync/changed_elements": float(changed_elements),
            "weight_sync/delta_density": density,
            "weight_sync/wire_bytes": float(self._wire_source.wire_bytes),
            "weight_sync/seconds": elapsed,
        }
        self.update_weight_metrics.update(metrics)
        logger.info(
            "Direct DWU committed version=%d source=%s dense_seed=%s changed=%d/%d density=%.6f wire_bytes=%d seconds=%.3f",
            self.weight_version,
            "shard-local" if self._shard_update_active else "full-export",
            not self._shard_update_active and self._wire_source.is_seed_update,
            changed_elements,
            total_elements,
            density,
            self._wire_source.wire_bytes,
            elapsed,
        )

    def _run_weight_update_session(self, *, draft: bool = False) -> None:
        if draft and self._shard_source is not None:
            raise NotImplementedError("Shard-local direct DWU does not support draft-model updates")
        super()._run_weight_update_session(draft=draft)
        if self._shard_source is None:
            return
        if self._shard_update_active:
            self._shard_source.commit()
        else:
            # The receiver has applied the dense seed. Snapshot the same live
            # trainer weights before the coordinator publishes the new version.
            self._shard_source.prime(committed_version=self.weight_version)
            self._validate_seed_inventory()

    def _send_weights(self, pbar) -> None:
        if not self._shard_update_active:
            super()._send_weights(pbar)
            return

        patches = self._shard_source.gather_patches()

        def send_patches() -> None:
            assert patches is not None
            for patch_batch in _batch_sparse_patches(patches, self.args.update_weight_buffer_size):
                chunk = self._wire_source.encode_sparse(patch_batch)
                if chunk is None:
                    continue
                self._send_chunk(chunk)
                if pbar is not None:
                    pbar.update(1)

        self._run_source_phase("send shard-local checkpoint patches", send_patches)

    def _update_bucket_weights_from_distributed(
        self,
        converted_named_tensors,
        pbar=None,
    ) -> None:
        if isinstance(self._wire_source, CheckpointDeltaBuilder):
            chunk = self._wire_source.encode_dense(converted_named_tensors)
            chunks = [] if chunk is None else [chunk]
        else:
            chunks = self._wire_source.encode_chunk(converted_named_tensors)
        converted_named_tensors.clear()

        for chunk in chunks:
            self._send_chunk(chunk)
        if pbar is not None:
            pbar.update(1)

    def _send_chunk(self, chunk: CheckpointDeltaChunk) -> None:
        while not ray.get(self.rollout_engine_lock.acquire.remote()):
            time.sleep(0.1)
        try:
            refs = self._send_delta_chunk(chunk)
            ray.get(refs)
        finally:
            ray.get(self.rollout_engine_lock.release.remote())

    def _send_weights_to_rollout_engines(self) -> None:
        super()._send_weights_to_rollout_engines()

        def finish_update() -> None:
            final_chunk = self._wire_source.finish_update()
            self._send_chunk(final_chunk)

        self._run_source_phase("finish the checkpoint delta transfer", finish_update)

    def _run_rank_phase(
        self,
        phase: str,
        operation: Callable[[], None],
        *,
        run_here: bool,
    ) -> None:
        """Run on selected ranks and report any failure to every rank."""
        local_error: BaseException | None = None
        if run_here:
            try:
                operation()
            except BaseException as exc:
                local_error = exc

        local_status = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
        statuses: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(statuses, local_status, group=get_gloo_group())
        failures = [(rank, status) for rank, status in enumerate(statuses) if status is not None]
        if not failures:
            return
        if local_error is not None:
            raise local_error
        rank, status = failures[0]
        raise RuntimeError(f"Trainer rank {rank} failed to {phase}: {status}")

    def _run_all_rank_phase(self, phase: str, operation: Callable[[], None]) -> None:
        self._run_rank_phase(phase, operation, run_here=True)

    def _run_source_phase(self, phase: str, operation: Callable[[], None]) -> None:
        """Run a source-only operation and report its failure to every rank."""
        self._run_rank_phase(
            phase,
            operation,
            run_here=getattr(self, "_is_pp_src_rank", False),
        )

    def _validate_seed_inventory(self) -> None:
        def validate() -> None:
            assert isinstance(self._wire_source, CheckpointDeltaBuilder)
            expected = self._wire_source.checkpoint_inventory
            actual = self._shard_source.checkpoint_inventory
            if actual != expected:
                raise RuntimeError("Shard-local checkpoint inventory differs from the dense seed")

        self._run_source_phase("validate the shard-local checkpoint inventory", validate)

    def _send_delta_chunk(self, chunk: CheckpointDeltaChunk):
        refs = [
            engine.update_checkpoint_delta_from_distributed.remote(
                update_info=chunk.update_info(),
            )
            for engine in self.rollout_engines
        ]
        NCCLWeightTransferEngine.trainer_send_weights(
            chunk.wire_tensors(),
            NCCLTrainerSendWeightsArgs(
                group=self._model_update_groups,
                packed=False,
            ),
        )
        return refs


def _batch_sparse_patches(
    patches: list[SparseCheckpointPatch],
    max_wire_bytes: int,
) -> Iterator[list[SparseCheckpointPatch]]:
    batch: list[SparseCheckpointPatch] = []
    batch_bytes = 0
    for patch in patches:
        elements_per_chunk = max(max_wire_bytes // (patch.positions.element_size() + patch.values.element_size()), 1)
        for start in range(0, patch.values.numel(), elements_per_chunk):
            end = min(start + elements_per_chunk, patch.values.numel())
            piece = SparseCheckpointPatch(
                patch.name,
                patch.shape,
                patch.positions[start:end],
                patch.values[start:end],
            )
            piece_bytes = piece.positions.numel() * (piece.positions.element_size() + piece.values.element_size())
            if batch and batch_bytes + piece_bytes > max_wire_bytes:
                yield batch
                batch = []
                batch_bytes = 0
            batch.append(piece)
            batch_bytes += piece_bytes
    if batch:
        yield batch
