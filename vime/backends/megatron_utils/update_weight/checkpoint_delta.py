from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

DeltaEncoding = Literal["dense", "indices"]


@dataclass(frozen=True)
class CheckpointPatchSpec:
    """Metadata for one checkpoint-coordinate patch inside a wire chunk."""

    name: str
    shape: tuple[int, ...]
    dtype_name: str
    value_start: int
    value_end: int
    position_start: int
    position_end: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype_name": self.dtype_name,
            "value_start": self.value_start,
            "value_end": self.value_end,
            "position_start": self.position_start,
            "position_end": self.position_end,
        }


@dataclass
class CheckpointDeltaChunk:
    """One dense-seed or sparse checkpoint-coordinate transfer chunk."""

    schema_version: int
    base_version: int
    target_version: int
    sequence_no: int
    is_final: bool
    encoding: DeltaEncoding
    patches: list[CheckpointPatchSpec]
    positions: torch.Tensor
    values: torch.Tensor

    @property
    def wire_bytes(self) -> int:
        return self.positions.numel() * self.positions.element_size() + self.values.numel() * self.values.element_size()

    def update_info(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "base_version": self.base_version,
            "target_version": self.target_version,
            "sequence_no": self.sequence_no,
            "is_final": self.is_final,
            "encoding": self.encoding,
            "patches": [patch.to_dict() for patch in self.patches],
            "position_count": self.positions.numel(),
            "value_count": self.values.numel(),
            "value_dtype_name": str(self.values.dtype).removeprefix("torch."),
        }

    def wire_tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        if self.positions.numel():
            yield "__positions__", self.positions
        if self.values.numel():
            yield "__values__", self.values


class DeltaWeightSource(Protocol):
    """Source-side transaction boundary shared by future delta transports."""

    def begin_update(self, *, base_version: int, target_version: int) -> None: ...

    def encode_chunk(self, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> list[CheckpointDeltaChunk]: ...

    def finish_update(self) -> CheckpointDeltaChunk: ...

    def commit(self) -> None: ...

    def abort(self) -> None: ...


@dataclass
class _PendingSnapshotUpdate:
    indices: torch.Tensor | None
    values: torch.Tensor


class CheckpointDeltaSource:
    """Create absolute HF/checkpoint-coordinate patches from full HF chunks.

    The first update is a dense seed. Later updates compare each exported BF16
    tensor with the last committed CPU snapshot and emit only changed elements.
    The snapshot advances only after the rollout workers finish applying every
    chunk.
    """

    def __init__(self, wire_dtype: torch.dtype = torch.bfloat16) -> None:
        if wire_dtype != torch.bfloat16:
            raise NotImplementedError("The direct DWU MVP supports BF16 only")
        self.wire_dtype = wire_dtype
        self._snapshot: dict[str, torch.Tensor] = {}
        self._pending: dict[str, _PendingSnapshotUpdate] = {}
        self._seen_names: set[str] = set()
        self._active = False
        self._finished = False
        self._seed_update = True
        self._committed_version = 0
        self._base_version = 0
        self._target_version = 0
        self._next_sequence_no = 0
        self.total_elements = 0
        self.changed_elements = 0
        self.wire_bytes = 0

    @property
    def is_seed_update(self) -> bool:
        return self._seed_update

    def begin_update(self, *, base_version: int, target_version: int) -> None:
        if self._active:
            raise RuntimeError("A checkpoint delta update is already active")
        if target_version != base_version + 1:
            raise ValueError("Checkpoint delta target_version must be base_version + 1")
        if not self._snapshot and base_version != 0:
            raise ValueError("The first direct DWU transaction must start at version 0")
        if self._snapshot and base_version != self._committed_version:
            raise RuntimeError(f"Checkpoint delta source version mismatch: snapshot={self._committed_version}, update={base_version}")
        self._active = True
        self._finished = False
        self._seed_update = not self._snapshot
        self._base_version = base_version
        self._target_version = target_version
        self._next_sequence_no = 0
        self._pending = {}
        self._seen_names = set()
        self.total_elements = 0
        self.changed_elements = 0
        self.wire_bytes = 0

    @torch.no_grad()
    def encode_chunk(
        self,
        named_tensors: Iterable[tuple[str, torch.Tensor]],
    ) -> list[CheckpointDeltaChunk]:
        self._require_active()
        if self._finished:
            raise RuntimeError("Cannot encode checkpoint deltas after finish_update()")
        pieces_by_dtype: dict[
            torch.dtype,
            list[tuple[str, torch.Tensor, torch.Tensor | None]],
        ] = defaultdict(list)

        for name, tensor in named_tensors:
            if name in self._seen_names:
                raise ValueError(f"Duplicate HF tensor in one update: {name!r}")
            self._seen_names.add(name)

            current = tensor.detach()
            if not current.is_floating_point():
                raise NotImplementedError(f"{name}: direct DWU supports floating-point weights only")
            if current.dtype != self.wire_dtype:
                current = current.to(self.wire_dtype)
            current = current.contiguous()
            if current.numel() >= 1 << 31:
                raise NotImplementedError(f"{name}: direct DWU int32 indices require fewer than 2^31 elements")

            current_cpu = current.to(device="cpu").clone()
            self.total_elements += current.numel()

            if self._seed_update:
                indices = None
                patch_values = current.reshape(-1)
                pending_values = current_cpu
            else:
                try:
                    previous = self._snapshot[name]
                except KeyError as exc:
                    raise RuntimeError(f"HF tensor inventory changed: new tensor {name!r}") from exc
                if previous.shape != current_cpu.shape:
                    raise RuntimeError(f"{name}: HF tensor shape changed from {tuple(previous.shape)} to {tuple(current_cpu.shape)}")
                if previous.dtype != current_cpu.dtype:
                    raise RuntimeError(f"{name}: HF tensor dtype changed from {previous.dtype} to {current_cpu.dtype}")

                changed_cpu = torch.nonzero(
                    current_cpu.view(torch.int16).reshape(-1) != previous.view(torch.int16).reshape(-1),
                    as_tuple=False,
                ).reshape(-1)
                if not changed_cpu.numel():
                    continue
                indices = changed_cpu.to(device=current.device, dtype=torch.int32)
                patch_values = current.reshape(-1).index_select(0, indices.to(torch.int64))
                pending_values = current_cpu.reshape(-1).index_select(0, changed_cpu)

            self.changed_elements += patch_values.numel()
            self._pending[name] = _PendingSnapshotUpdate(
                indices=None if indices is None else indices.cpu(),
                values=pending_values,
            )
            pieces_by_dtype[current.dtype].append((name, patch_values, indices))

        chunks = [self._build_chunk(dtype, pieces) for dtype, pieces in pieces_by_dtype.items() if pieces]
        self.wire_bytes += sum(chunk.wire_bytes for chunk in chunks)
        return chunks

    def finish_update(self) -> CheckpointDeltaChunk:
        self._require_active()
        if self._finished:
            raise RuntimeError("finish_update() was already called")
        if not self._seed_update:
            missing = set(self._snapshot) - self._seen_names
            if missing:
                sample = sorted(missing)[:5]
                raise RuntimeError(f"HF tensor inventory changed: missing tensors {sample!r}")
        self._finished = True
        chunk = CheckpointDeltaChunk(
            schema_version=1,
            base_version=self._base_version,
            target_version=self._target_version,
            sequence_no=self._next_sequence_no,
            is_final=True,
            encoding="dense" if self._seed_update else "indices",
            patches=[],
            positions=torch.empty(0, dtype=torch.int32),
            values=torch.empty(0, dtype=self.wire_dtype),
        )
        self._next_sequence_no += 1
        return chunk

    def commit(self) -> None:
        self._require_active()
        if not self._finished:
            raise RuntimeError("finish_update() must be called before commit()")
        if self._seed_update:
            self._snapshot = {name: update.values for name, update in self._pending.items()}
        else:
            for name, update in self._pending.items():
                assert update.indices is not None
                self._snapshot[name].reshape(-1).index_copy_(
                    0,
                    update.indices.to(torch.int64),
                    update.values,
                )
        self._committed_version = self._target_version
        self._clear_transaction()

    def abort(self) -> None:
        if self._active:
            self._clear_transaction()

    def _build_chunk(
        self,
        dtype: torch.dtype,
        pieces: list[tuple[str, torch.Tensor, torch.Tensor | None]],
    ) -> CheckpointDeltaChunk:
        encoding: DeltaEncoding = "dense" if self._seed_update else "indices"
        value_parts: list[torch.Tensor] = []
        position_parts: list[torch.Tensor] = []
        patches: list[CheckpointPatchSpec] = []
        value_offset = 0
        position_offset = 0

        for name, values, indices in pieces:
            value_parts.append(values)
            value_end = value_offset + values.numel()
            if indices is None:
                position_end = position_offset
            else:
                position_parts.append(indices)
                position_end = position_offset + indices.numel()
            snapshot_shape = self._pending[name].values.shape if self._seed_update else self._snapshot[name].shape
            patches.append(
                CheckpointPatchSpec(
                    name=name,
                    shape=tuple(snapshot_shape),
                    dtype_name=str(dtype).removeprefix("torch."),
                    value_start=value_offset,
                    value_end=value_end,
                    position_start=position_offset,
                    position_end=position_end,
                )
            )
            value_offset = value_end
            position_offset = position_end

        values = torch.cat(value_parts)
        positions = torch.cat(position_parts) if position_parts else torch.empty(0, dtype=torch.int32, device=values.device)
        chunk = CheckpointDeltaChunk(
            schema_version=1,
            base_version=self._base_version,
            target_version=self._target_version,
            sequence_no=self._next_sequence_no,
            is_final=False,
            encoding=encoding,
            patches=patches,
            positions=positions,
            values=values,
        )
        self._next_sequence_no += 1
        return chunk

    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("begin_update() must be called first")

    def _clear_transaction(self) -> None:
        self._pending = {}
        self._seen_names = set()
        self._active = False
        self._finished = False
