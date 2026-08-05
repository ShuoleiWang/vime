from __future__ import annotations

import torch
import torch.distributed as dist


def gather_sparse_checkpoint_tensors_to_rank0(
    positions: torch.Tensor,
    values: torch.Tensor,
    counts: torch.Tensor,
    *,
    target_rank_bytes_per_round: int,
    control_group: dist.ProcessGroup | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """Gather variable-length checkpoint tensor patches from every rank.

    ``counts`` has one entry for every checkpoint tensor in a shared registry.
    Positions and values are concatenated in that registry order. All ranks
    exchange counts once, derive the same gather rounds without splitting a
    checkpoint tensor, and return one merged ``(positions, values)`` pair per
    checkpoint tensor on global rank 0.
    """

    local_error: BaseException | None = None
    try:
        _validate_local_payload(positions, values, counts, target_rank_bytes_per_round)
    except BaseException as exc:
        local_error = exc
    _raise_collective_error(
        "validate its sparse checkpoint payload",
        local_error,
        control_group=control_group,
        data_device=positions.device,
    )

    world_size = dist.get_world_size()
    rank = dist.get_rank()
    device = positions.device
    counts_device = counts.to(device=device, dtype=torch.int64)
    counts_by_rank = [torch.zeros_like(counts_device) for _ in range(world_size)]
    dist.all_gather(counts_by_rank, counts_device)
    counts_matrix = torch.stack(counts_by_rank).cpu().tolist()

    bytes_per_element = positions.element_size() + values.element_size()
    target_rank_elements = max(target_rank_bytes_per_round // bytes_per_element, 1)
    cuts = _round_cuts(counts_matrix, target_rank_elements)
    local_offsets = _prefix_sums(counts_matrix[rank])

    merged: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        gathered = _gather_round(
            positions[local_offsets[start] : local_offsets[end]],
            values[local_offsets[start] : local_offsets[end]],
            [row[start:end] for row in counts_matrix],
            control_group=control_group,
        )
        if rank == 0:
            assert gathered is not None
            merged.extend(gathered)

    return merged if rank == 0 else None


def _validate_local_payload(
    positions: torch.Tensor,
    values: torch.Tensor,
    counts: torch.Tensor,
    target_rank_bytes_per_round: int,
) -> None:
    if positions.dtype != torch.int32:
        raise TypeError("Sparse checkpoint positions must use int32")
    if positions.ndim != 1 or values.ndim != 1 or positions.numel() != values.numel():
        raise ValueError("Sparse positions and values must be equal-length vectors")
    if positions.device != values.device:
        raise ValueError("Sparse positions and values must be on the same device")
    if counts.ndim != 1:
        raise ValueError("Sparse checkpoint tensor counts must be a vector")
    if torch.any(counts < 0) or int(counts.sum().item()) != positions.numel():
        raise ValueError("Sparse checkpoint tensor counts must be nonnegative and cover every value")
    if target_rank_bytes_per_round <= 0:
        raise ValueError("target_rank_bytes_per_round must be positive")


def _round_cuts(counts_matrix: list[list[int]], target_rank_elements: int) -> list[int]:
    tensor_count = len(counts_matrix[0]) if counts_matrix else 0
    cuts = [0]
    running = [0] * len(counts_matrix)
    for tensor_id in range(tensor_count):
        next_running = [running[rank] + counts_matrix[rank][tensor_id] for rank in range(len(counts_matrix))]
        if max(next_running, default=0) > target_rank_elements and cuts[-1] != tensor_id:
            cuts.append(tensor_id)
            running = [counts_matrix[rank][tensor_id] for rank in range(len(counts_matrix))]
        else:
            running = next_running
    cuts.append(tensor_count)
    return cuts


def _gather_round(
    positions: torch.Tensor,
    values: torch.Tensor,
    counts_matrix: list[list[int]],
    *,
    control_group: dist.ProcessGroup | None,
) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tensor_count = len(counts_matrix[0]) if counts_matrix else 0
    totals = [sum(row) for row in counts_matrix]
    max_count = max(totals, default=0)

    if max_count == 0:
        if rank == 0:
            empty_positions = positions.new_empty(0)
            empty_values = values.new_empty(0)
            return [(empty_positions, empty_values) for _ in range(tensor_count)]
        return None

    padded_positions = positions.new_zeros(max_count)
    padded_values = values.new_zeros(max_count)
    padded_positions[: positions.numel()] = positions
    padded_values[: values.numel()] = values

    if rank == 0:
        gathered_positions = [torch.empty_like(padded_positions) for _ in range(world_size)]
        gathered_values = [torch.empty_like(padded_values) for _ in range(world_size)]
    else:
        gathered_positions = None
        gathered_values = None

    dist.gather(padded_positions, gathered_positions, dst=0)
    dist.gather(padded_values, gathered_values, dst=0)
    result = None
    local_error: BaseException | None = None
    if rank == 0:
        assert gathered_positions is not None
        assert gathered_values is not None
        try:
            result = _merge_gathered_round(
                positions,
                values,
                gathered_positions,
                gathered_values,
                counts_matrix,
            )
        except BaseException as exc:
            local_error = exc
    _raise_collective_error(
        "merge a sparse checkpoint gather round",
        local_error,
        control_group=control_group,
        data_device=positions.device,
    )
    return result


def _merge_gathered_round(
    positions: torch.Tensor,
    values: torch.Tensor,
    gathered_positions: list[torch.Tensor],
    gathered_values: list[torch.Tensor],
    counts_matrix: list[list[int]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    world_size = len(counts_matrix)
    tensor_count = len(counts_matrix[0]) if counts_matrix else 0
    offsets = [_prefix_sums(row) for row in counts_matrix]
    result: list[tuple[torch.Tensor, torch.Tensor]] = []
    for tensor_id in range(tensor_count):
        position_parts = [
            gathered_positions[source][offsets[source][tensor_id] : offsets[source][tensor_id + 1]]
            for source in range(world_size)
            if counts_matrix[source][tensor_id]
        ]
        value_parts = [
            gathered_values[source][offsets[source][tensor_id] : offsets[source][tensor_id + 1]]
            for source in range(world_size)
            if counts_matrix[source][tensor_id]
        ]
        if position_parts:
            result.append((torch.cat(position_parts), torch.cat(value_parts)))
        else:
            result.append((positions.new_empty(0), values.new_empty(0)))
    return result


def _raise_collective_error(
    phase: str,
    local_error: BaseException | None,
    *,
    control_group: dist.ProcessGroup | None,
    data_device: torch.device,
) -> None:
    if not dist.is_initialized():
        if local_error is not None:
            raise local_error
        return

    backend = str(dist.get_backend(control_group)).lower()
    status_device = data_device if backend == "nccl" else torch.device("cpu")
    failed = torch.tensor([local_error is not None], dtype=torch.int32, device=status_device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=control_group)
    if not failed.item():
        return

    local_status = None if local_error is None else f"{type(local_error).__name__}: {local_error}"
    statuses: list[str | None] = [None] * dist.get_world_size(control_group)
    dist.all_gather_object(statuses, local_status, group=control_group)
    if local_error is not None:
        raise local_error
    rank, status = next((rank, status) for rank, status in enumerate(statuses) if status is not None)
    raise RuntimeError(f"Trainer rank {rank} failed to {phase}: {status}")


def _prefix_sums(counts: list[int]) -> list[int]:
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + int(count))
    return offsets
