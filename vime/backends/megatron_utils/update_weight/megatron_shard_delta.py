from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from megatron.core import mpu

from vime.utils.distributed_utils import get_gloo_group

from ..megatron_to_hf import convert_to_hf
from .checkpoint_delta import SparseCheckpointPatch
from .common import merge_tensor_parallel_partitions, named_params_and_buffers
from .sparse_gather import gather_sparse_checkpoint_tensors_to_rank0


@dataclass(frozen=True)
class _CheckpointTensorSpec:
    name: str
    shape: tuple[int, ...]


@dataclass
class _LocalParameterMapping:
    name: str
    param: torch.Tensor
    checkpoint_tensors: tuple[_CheckpointTensorSpec, ...]
    checkpoint_tensor_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class _BucketParameterSlice:
    mapping: _LocalParameterMapping
    start: int
    end: int


@dataclass
class _ShardBucket:
    parameter_slices: tuple[_BucketParameterSlice, ...]
    snapshot: torch.Tensor | None = None
    pending_positions: torch.Tensor | None = None
    pending_values: torch.Tensor | None = None


class _GrowingNaNBuffer:
    """Reuse one NaN workspace per dtype and device."""

    def __init__(self) -> None:
        self._buffers: dict[tuple[torch.dtype, str], torch.Tensor] = {}

    def reserve(
        self,
        numel: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        key = (dtype, str(device))
        buffer = self._buffers.get(key)
        if buffer is None or buffer.numel() < numel:
            self._buffers[key] = torch.full(
                (numel,),
                float("nan"),
                dtype=dtype,
                device=device,
            )

    def view(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        numel = _numel(shape)
        self.reserve(numel, dtype, device)
        return self._buffers[(dtype, str(device))][:numel].view(shape)


class RawConverterShardMapper:
    """Map one local Megatron shard through VIME's raw converter.

    Other TP ranks are represented by NaN tensors instead of being gathered.
    The converter runs the same reconstruction and conversion operations as
    the full-export path. Non-NaN output positions are this rank's final
    checkpoint coordinates.
    """

    def __init__(self, args: Any, model_name: str) -> None:
        self.args = args
        self.model_name = model_name
        self._local_buffer = _GrowingNaNBuffer()
        self._nan_buffer = _GrowingNaNBuffer()

    def reserve(self, parameters: list[tuple[str, torch.Tensor]]) -> None:
        """Allocate each workspace once at the largest local parameter size."""
        largest_by_device: dict[str, tuple[int, torch.device]] = {}
        for _name, param in parameters:
            key = str(param.device)
            current = largest_by_device.get(key)
            if current is None or param.numel() > current[0]:
                largest_by_device[key] = (param.numel(), param.device)
        for numel, device in largest_by_device.values():
            self._local_buffer.reserve(numel, torch.bfloat16, device)
            self._nan_buffer.reserve(numel, torch.bfloat16, device)

    def describe_checkpoint_tensors(
        self,
        name: str,
        param: torch.Tensor,
    ) -> tuple[_CheckpointTensorSpec, ...]:
        local = self._nan_buffer.view(tuple(param.shape), torch.bfloat16, param.device)
        return tuple(
            _CheckpointTensorSpec(output_name, tuple(int(size) for size in output.shape))
            for output_name, output in self._convert(name, param, local)
        )

    def map_changes(
        self,
        mapping: _LocalParameterMapping,
        local_positions: torch.Tensor,
        local_values: torch.Tensor,
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        local = self._local_buffer.view(
            tuple(mapping.param.shape),
            local_values.dtype,
            local_values.device,
        )
        flat_local = local.view(-1)
        flat_local.index_copy_(0, local_positions, local_values)
        try:
            outputs = self._convert(mapping.name, mapping.param, local)
            actual = tuple((name, tuple(int(size) for size in output.shape)) for name, output in outputs)
            expected = tuple((tensor.name, tensor.shape) for tensor in mapping.checkpoint_tensors)
            if actual != expected:
                raise RuntimeError(f"{mapping.name}: raw checkpoint mapping changed after initialization")

            mapped = []
            for tensor_id, (_name, output) in zip(mapping.checkpoint_tensor_ids, outputs, strict=True):
                flat = output.reshape(-1)
                positions = torch.nonzero(~torch.isnan(flat), as_tuple=False).reshape(-1).to(torch.int32)
                if positions.numel():
                    values = flat.index_select(0, positions.to(torch.int64))
                    mapped.append((tensor_id, positions, values))
            return mapped
        finally:
            flat_local.index_fill_(0, local_positions, float("nan"))

    def _convert(
        self,
        name: str,
        param: torch.Tensor,
        local: torch.Tensor,
    ) -> list[tuple[str, torch.Tensor]]:
        full = self._assemble_tp_tensor(name, param, local)
        return convert_to_hf(self.args, self.model_name, name, full, quantization_config=None)

    def _assemble_tp_tensor(self, name: str, param: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        if "expert_bias" in name:
            return local
        if not getattr(param, "tensor_model_parallel", False) or getattr(param, "parallel_mode", None) == "duplicated":
            return local

        is_expert = ".experts." in name
        if is_expert:
            tp_size = mpu.get_expert_tensor_parallel_world_size()
            tp_rank = mpu.get_expert_tensor_parallel_rank()
        else:
            tp_size = mpu.get_tensor_model_parallel_world_size()
            tp_rank = mpu.get_tensor_model_parallel_rank()
        if tp_size == 1:
            return local

        nan = self._nan_buffer.view(tuple(local.shape), local.dtype, local.device)
        partitions = [nan] * tp_size
        partitions[tp_rank] = local
        return merge_tensor_parallel_partitions(name, param, partitions)


class MegatronShardDeltaSource:
    """Diff local Megatron shards and gather final checkpoint patches."""

    @staticmethod
    def supports(args: Any) -> bool:
        """Return whether the trainer topology supports the shard-local path."""
        expert_dp_world_size = getattr(mpu, "get_expert_data_parallel_world_size", None)
        expert_dp_rank = getattr(mpu, "get_expert_data_parallel_rank", None)
        expert_tp_world_size = getattr(mpu, "get_expert_tensor_parallel_world_size", None)
        return (
            callable(expert_dp_world_size)
            and callable(expert_dp_rank)
            and callable(expert_tp_world_size)
            and getattr(args, "bf16", False)
            and mpu.get_pipeline_model_parallel_world_size() == 1
            and (mpu.get_virtual_pipeline_model_parallel_world_size() or 1) == 1
            and mpu.get_context_parallel_world_size() == 1
            and expert_tp_world_size() == 1
            and not getattr(args, "offload_train", False)
            and not getattr(args, "enable_mtp_training", False)
        )

    def __init__(
        self,
        args: Any,
        model: Any,
        *,
        model_name: str,
        max_bucket_bytes: int,
        target_gather_rank_bytes_per_round: int = 256 << 20,
    ) -> None:
        self.args = args
        self.model = model
        self.mapper = RawConverterShardMapper(args, model_name)
        self.max_bucket_bytes = int(max_bucket_bytes)
        self.target_gather_rank_bytes_per_round = int(target_gather_rank_bytes_per_round)
        self._buckets: list[_ShardBucket] = []
        self._checkpoint_tensors: tuple[_CheckpointTensorSpec, ...] = ()
        self._seeded = False
        self._active = False
        self._poisoned = False
        self._committed_version = 0
        self._target_version = 0
        self.total_elements = 0
        self.changed_elements = 0

    @property
    def is_seeded(self) -> bool:
        return self._seeded

    @property
    def checkpoint_inventory(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return tuple((tensor.name, tensor.shape) for tensor in self._checkpoint_tensors)

    @torch.no_grad()
    def prime(self, *, committed_version: int) -> None:
        if self._seeded:
            raise RuntimeError("Megatron shard snapshots are already initialized")

        local_error: BaseException | None = None
        local_parameters: list[_LocalParameterMapping] | None = None
        try:
            self._validate_topology()
            local_parameters = self._build_local_mappings()
        except BaseException as exc:
            local_error = exc
        self._raise_collective_error("build the local checkpoint mapping", local_error)
        assert local_parameters is not None

        self._build_checkpoint_registry(local_parameters)
        self._buckets = self._make_buckets(local_parameters)

        local_error = None
        try:
            self._build_snapshots()
        except BaseException as exc:
            local_error = exc
        self._raise_collective_error("initialize shard snapshots", local_error)
        self._committed_version = committed_version
        self._seeded = True

    def begin_update(self, *, base_version: int, target_version: int) -> None:
        if not self._seeded:
            raise RuntimeError("The dense seed must initialize shard snapshots first")
        if self._poisoned:
            raise RuntimeError("Megatron shard snapshots require worker restart after a failed commit")
        if self._active:
            raise RuntimeError("A Megatron shard delta update is already active")
        if target_version != base_version + 1:
            raise ValueError("Megatron shard delta target_version must be base_version + 1")
        if base_version != self._committed_version:
            raise RuntimeError(
                f"Megatron shard snapshot version mismatch: committed={self._committed_version}, update={base_version}"
            )
        self._target_version = target_version
        self._active = True
        self.changed_elements = 0
        for bucket in self._buckets:
            bucket.pending_positions = None
            bucket.pending_values = None

    @torch.no_grad()
    def gather_patches(self) -> list[SparseCheckpointPatch] | None:
        self._require_active()
        local_error: BaseException | None = None
        local_payload: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        try:
            local_payload = self._build_local_payload()
        except BaseException as exc:
            local_error = exc
        self._raise_collective_error("create the local shard delta", local_error)
        assert local_payload is not None

        positions, values, counts = local_payload
        gathered = gather_sparse_checkpoint_tensors_to_rank0(
            positions,
            values,
            counts,
            target_rank_bytes_per_round=self.target_gather_rank_bytes_per_round,
            control_group=get_gloo_group(),
        )
        patches: list[SparseCheckpointPatch] | None = None
        local_error = None
        try:
            if dist.get_rank() == 0:
                assert gathered is not None
                patches = [
                    SparseCheckpointPatch(tensor.name, tensor.shape, positions, values)
                    for tensor, (positions, values) in zip(
                        self._checkpoint_tensors,
                        gathered,
                        strict=True,
                    )
                    if positions.numel()
                ]
                self.changed_elements = sum(patch.values.numel() for patch in patches)
        except BaseException as exc:
            local_error = exc
        self._raise_collective_error("finalize the gathered checkpoint patches", local_error)
        return patches

    def commit(self) -> None:
        self._require_active()
        local_error: BaseException | None = None
        try:
            pending = [bucket for bucket in self._buckets if bucket.pending_positions is not None]
            worker_count = min(16, len(pending))
            if worker_count == 1:
                self._commit_bucket(pending[0])
            elif worker_count > 1:
                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    list(executor.map(self._commit_bucket, pending))
        except BaseException as exc:
            local_error = exc
        try:
            self._raise_collective_error("commit shard snapshots", local_error)
        except BaseException:
            # Parallel CPU writes may have updated only part of a snapshot.
            # Do not allow a retry against an unknown baseline.
            self._poisoned = True
            raise
        self._committed_version = self._target_version
        self._clear_transaction()

    def abort(self) -> None:
        if self._active:
            self._clear_transaction()

    def _validate_topology(self) -> None:
        if not self.supports(self.args):
            raise RuntimeError("The trainer topology is not supported by shard-local DWU")

    def _build_local_mappings(self) -> list[_LocalParameterMapping]:
        parameters = []
        for name, param in named_params_and_buffers(self.args, self.model, convert_to_global_name=True):
            if not self._owns_parameter_shard(name, param):
                continue
            if not param.is_floating_point():
                raise NotImplementedError(f"{name}: shard-local DWU supports floating-point weights only")
            parameters.append((name, param))

        self.mapper.reserve(parameters)
        return [
            _LocalParameterMapping(
                name=name,
                param=param,
                checkpoint_tensors=self.mapper.describe_checkpoint_tensors(name, param),
            )
            for name, param in parameters
        ]

    def _build_checkpoint_registry(self, mappings: list[_LocalParameterMapping]) -> None:
        local_metadata = [(tensor.name, tensor.shape) for mapping in mappings for tensor in mapping.checkpoint_tensors]
        metadata_by_rank: list[list[tuple[str, tuple[int, ...]]] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(metadata_by_rank, local_metadata, group=get_gloo_group())

        shapes_by_name: dict[str, tuple[int, ...]] = {}
        for rank_metadata in metadata_by_rank:
            assert rank_metadata is not None
            for name, shape in rank_metadata:
                previous = shapes_by_name.setdefault(name, shape)
                if previous != shape:
                    raise RuntimeError(f"Checkpoint tensor {name!r} has inconsistent shapes: {previous} and {shape}")
        self._checkpoint_tensors = tuple(
            _CheckpointTensorSpec(name, shapes_by_name[name]) for name in sorted(shapes_by_name)
        )
        tensor_ids = {tensor.name: index for index, tensor in enumerate(self._checkpoint_tensors)}
        for mapping in mappings:
            mapping.checkpoint_tensor_ids = tuple(tensor_ids[tensor.name] for tensor in mapping.checkpoint_tensors)
        self.total_elements = sum(_numel(tensor.shape) for tensor in self._checkpoint_tensors)

    def _owns_parameter_shard(self, name: str, param: torch.Tensor) -> bool:
        if ".experts." in name:
            # Each EP/ETP owner contributes once by selecting expert-DP rank 0.
            expert_dp_size = mpu.get_expert_data_parallel_world_size()
            if expert_dp_size == 1:
                return True
            return mpu.get_expert_data_parallel_rank() == 0
        is_tp_shard = getattr(param, "tensor_model_parallel", False)
        is_duplicated = getattr(param, "parallel_mode", None) == "duplicated"
        if is_tp_shard and not is_duplicated:
            return mpu.get_data_parallel_rank(with_context_parallel=True) == 0
        return dist.get_rank() == 0

    def _make_buckets(self, mappings: list[_LocalParameterMapping]) -> list[_ShardBucket]:
        buckets: list[_ShardBucket] = []
        pending: list[_BucketParameterSlice] = []
        pending_bytes = 0
        offset = 0
        for mapping in mappings:
            mapping_bytes = mapping.param.numel() * 2
            if pending and pending_bytes + mapping_bytes > self.max_bucket_bytes:
                buckets.append(_ShardBucket(tuple(pending)))
                pending = []
                pending_bytes = 0
                offset = 0
            end = offset + mapping.param.numel()
            pending.append(_BucketParameterSlice(mapping, offset, end))
            pending_bytes += mapping_bytes
            offset = end
        if pending:
            buckets.append(_ShardBucket(tuple(pending)))
        return buckets

    def _build_snapshots(self) -> None:
        for bucket in self._buckets:
            current = self._flatten_bucket(bucket)
            try:
                snapshot = torch.empty_like(current, device="cpu", pin_memory=True)
            except RuntimeError:
                # Pageable memory keeps the feature usable when the host cannot
                # reserve the full shard snapshot as pinned memory.
                snapshot = torch.empty_like(current, device="cpu")
            snapshot.copy_(current)
            bucket.snapshot = snapshot

    def _build_local_payload(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        positions_by_tensor: list[list[torch.Tensor]] = [[] for _ in self._checkpoint_tensors]
        values_by_tensor: list[list[torch.Tensor]] = [[] for _ in self._checkpoint_tensors]
        device = torch.device("cuda", torch.cuda.current_device())

        for bucket in self._buckets:
            assert bucket.snapshot is not None
            current = self._flatten_bucket(bucket)
            previous = bucket.snapshot.to(device=current.device, non_blocking=True)
            changed = torch.nonzero(current.view(torch.int16) != previous.view(torch.int16), as_tuple=False).reshape(
                -1
            )
            changed_values = current.index_select(0, changed)
            if not changed.numel():
                continue
            if torch.isnan(changed_values).any():
                raise ValueError("Shard-local direct DWU cannot encode NaN checkpoint values")
            index_dtype = (
                torch.int32 if bucket.parameter_slices[-1].end <= torch.iinfo(torch.int32).max else torch.int64
            )
            bucket.pending_positions = changed.to(device="cpu", dtype=index_dtype, copy=True)
            bucket.pending_values = changed_values.to(device="cpu", copy=True)

            ends = torch.tensor(
                [item.end for item in bucket.parameter_slices],
                dtype=torch.int64,
                device=current.device,
            )
            cumulative = torch.searchsorted(changed, ends)
            per_parameter_counts = cumulative.clone()
            per_parameter_counts[1:] -= cumulative[:-1]
            changed_offset = 0
            counts_cpu = per_parameter_counts.cpu().tolist()
            for item, count in zip(bucket.parameter_slices, counts_cpu, strict=True):
                if not count:
                    continue
                next_offset = changed_offset + count
                local_positions = (changed[changed_offset:next_offset] - item.start).to(torch.int64)
                local_values = changed_values[changed_offset:next_offset]
                for tensor_id, positions, values in self.mapper.map_changes(
                    item.mapping,
                    local_positions,
                    local_values,
                ):
                    positions_by_tensor[tensor_id].append(positions)
                    values_by_tensor[tensor_id].append(values)
                changed_offset = next_offset

        counts = torch.tensor(
            [sum(part.numel() for part in pieces) for pieces in positions_by_tensor],
            dtype=torch.int64,
        )
        position_parts = [part for pieces in positions_by_tensor for part in pieces]
        value_parts = [part for pieces in values_by_tensor for part in pieces]
        positions = torch.cat(position_parts) if position_parts else torch.empty(0, dtype=torch.int32, device=device)
        values = torch.cat(value_parts) if value_parts else torch.empty(0, dtype=torch.bfloat16, device=device)
        return positions, values, counts

    def _flatten_bucket(self, bucket: _ShardBucket) -> torch.Tensor:
        pieces = []
        for item in bucket.parameter_slices:
            current = item.mapping.param.detach()
            if current.dtype != torch.bfloat16:
                current = current.to(torch.bfloat16)
            pieces.append(current.contiguous().reshape(-1))
        return torch.cat(pieces)

    @staticmethod
    def _commit_bucket(bucket: _ShardBucket) -> None:
        assert bucket.snapshot is not None
        assert bucket.pending_positions is not None
        assert bucket.pending_values is not None
        positions = bucket.pending_positions
        if positions.dtype != torch.int64:
            # CPU index_copy_ is faster than scatter_ but requires int64 indices.
            positions = positions.to(torch.int64)
        bucket.snapshot.index_copy_(0, positions, bucket.pending_values)

    @staticmethod
    def _raise_collective_error(phase: str, local_error: BaseException | None) -> None:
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

    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("begin_update() must be called first")

    def _clear_transaction(self) -> None:
        for bucket in self._buckets:
            bucket.pending_positions = None
            bucket.pending_values = None
        self._active = False


def _numel(shape: tuple[int, ...]) -> int:
    result = 1
    for size in shape:
        result *= int(size)
    return result
