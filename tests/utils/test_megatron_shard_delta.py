"""Focused CPU tests for the Megatron shard-local delta source."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

_tests_root = Path(__file__).resolve().parents[1]
if str(_tests_root) not in sys.path:
    sys.path.insert(0, str(_tests_root))

import _unit_stubs
import pytest
import torch

from vime.backends.megatron_utils.update_weight.sparse_gather import _merge_gathered_round, _prefix_sums, _round_cuts

NUM_GPUS = 0

SHARD_MODULE = "vime.backends.megatron_utils.update_weight.megatron_shard_delta"
COMMON_MODULE = "vime.backends.megatron_utils.update_weight.common"
CONVERTER_MODULE = "vime.backends.megatron_utils.megatron_to_hf"
_STUBBED_MODULES = (
    "megatron",
    "megatron.core",
    "megatron.core.parallel_state",
    "megatron.core.transformer",
    "megatron.core.transformer.transformer_layer",
    "vime.utils.distributed_utils",
    "triton",
    "triton.language",
    COMMON_MODULE,
    SHARD_MODULE,
)


@pytest.fixture(scope="module")
def shard_delta():
    saved = _unit_stubs.save_sys_modules(_STUBBED_MODULES)
    for name in _STUBBED_MODULES:
        sys.modules.pop(name, None)
    _unit_stubs.install_megatron_mpu_stub()
    _unit_stubs.install_vime_distributed_utils_stub()
    _unit_stubs.install_triton_stub()
    try:
        yield importlib.import_module(SHARD_MODULE)
    finally:
        _unit_stubs.restore_sys_modules(saved)


def _tp_parameter(shape: tuple[int, ...], *, partition_dim: int, partition_stride: int) -> torch.Tensor:
    param = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False)
    param.tensor_model_parallel = True
    param.parallel_mode = None
    param.partition_dim = partition_dim
    param.partition_stride = partition_stride
    return param


def _map_tp_changes(
    shard_delta,
    monkeypatch,
    *,
    name: str,
    shape: tuple[int, ...],
    partition_dim: int,
    partition_stride: int,
    local_positions: list[int],
    local_values: list[float],
    model_name: str = "qwen3moe",
):
    monkeypatch.setattr(shard_delta.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(shard_delta.mpu, "get_tensor_model_parallel_rank", lambda: 1)

    mapper = shard_delta.RawConverterShardMapper(
        SimpleNamespace(
            vocab_size=32,
            hidden_size=2,
            num_attention_heads=2,
            num_query_groups=1,
            kv_channels=1,
        ),
        model_name,
    )
    param = _tp_parameter(shape, partition_dim=partition_dim, partition_stride=partition_stride)
    checkpoint_tensors = mapper.describe_checkpoint_tensors(name, param)
    mapping = shard_delta._LocalParameterMapping(
        name=name,
        param=param,
        checkpoint_tensors=checkpoint_tensors,
        checkpoint_tensor_ids=tuple(range(len(checkpoint_tensors))),
    )
    mapped = mapper.map_changes(
        mapping,
        torch.tensor(local_positions, dtype=torch.int64),
        torch.tensor(local_values, dtype=torch.bfloat16),
    )
    return checkpoint_tensors, mapped


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "model_name",
        "name",
        "shape",
        "partition_dim",
        "partition_stride",
        "local_positions",
        "local_values",
        "expected_tensors",
        "expected_mapped",
    ),
    (
        (
            "llama",
            "module.module.decoder.layers.0.self_attention.linear_proj.weight",
            (2, 2),
            1,
            1,
            [0, 3],
            [11, 44],
            [("model.layers.0.self_attn.o_proj.weight", (2, 4))],
            [(0, [2, 7], [11, 44])],
        ),
        (
            "qwen3moe",
            "module.module.decoder.layers.0.mlp.linear_fc1.weight",
            (4, 2),
            0,
            2,
            [0, 5],
            [11, 22],
            [
                ("model.layers.0.mlp.gate_proj.weight", (4, 2)),
                ("model.layers.0.mlp.up_proj.weight", (4, 2)),
            ],
            [(0, [4], [11]), (1, [5], [22])],
        ),
        (
            "qwen3moe",
            "module.module.decoder.layers.0.mlp.linear_fc2.weight",
            (2, 2),
            0,
            1,
            [0, 3],
            [11, 44],
            [("model.layers.0.mlp.down_proj.weight", (2, 4))],
            [(0, [2, 7], [11, 44])],
        ),
    ),
)
def test_raw_converter_mapper_preserves_critical_tp_layouts(
    shard_delta,
    monkeypatch,
    model_name,
    name,
    shape,
    partition_dim,
    partition_stride,
    local_positions,
    local_values,
    expected_tensors,
    expected_mapped,
):
    checkpoint_tensors, mapped = _map_tp_changes(
        shard_delta,
        monkeypatch,
        name=name,
        shape=shape,
        partition_dim=partition_dim,
        partition_stride=partition_stride,
        local_positions=local_positions,
        local_values=local_values,
        model_name=model_name,
    )

    assert [(tensor.name, tensor.shape) for tensor in checkpoint_tensors] == expected_tensors
    assert [
        (tensor_id, positions.tolist(), values.tolist()) for tensor_id, positions, values in mapped
    ] == expected_mapped


@pytest.mark.unit
def test_raw_converter_mapper_clears_its_reused_buffer(shard_delta, monkeypatch):
    monkeypatch.setattr(shard_delta.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(shard_delta.mpu, "get_tensor_model_parallel_rank", lambda: 1)
    mapper = shard_delta.RawConverterShardMapper(
        SimpleNamespace(
            vocab_size=32,
            hidden_size=2,
            num_attention_heads=2,
            num_query_groups=1,
            kv_channels=1,
        ),
        "qwen3moe",
    )
    name = "module.module.decoder.layers.0.self_attention.linear_proj.weight"
    param = _tp_parameter((2, 2), partition_dim=1, partition_stride=1)
    checkpoint_tensors = mapper.describe_checkpoint_tensors(name, param)
    mapping = shard_delta._LocalParameterMapping(
        name=name,
        param=param,
        checkpoint_tensors=checkpoint_tensors,
        checkpoint_tensor_ids=(0,),
    )

    mapper.map_changes(
        mapping,
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([11], dtype=torch.bfloat16),
    )
    mapped = mapper.map_changes(
        mapping,
        torch.tensor([3], dtype=torch.int64),
        torch.tensor([44], dtype=torch.bfloat16),
    )

    assert len(mapped) == 1
    assert mapped[0][1].tolist() == [7]
    assert mapped[0][2].tolist() == [44]


@pytest.mark.unit
def test_shard_source_requires_the_validated_topology(shard_delta, monkeypatch):
    topology = {
        "get_pipeline_model_parallel_world_size": 1,
        "get_virtual_pipeline_model_parallel_world_size": None,
        "get_context_parallel_world_size": 1,
        "get_expert_data_parallel_world_size": 1,
        "get_expert_data_parallel_rank": 0,
        "get_expert_tensor_parallel_world_size": 1,
    }
    for name, value in topology.items():
        monkeypatch.setattr(shard_delta.mpu, name, lambda value=value: value)

    args = SimpleNamespace(bf16=True, offload_train=False, enable_mtp_training=False)
    assert shard_delta.MegatronShardDeltaSource.supports(args)

    monkeypatch.setattr(shard_delta.mpu, "get_expert_tensor_parallel_world_size", lambda: 2)
    assert not shard_delta.MegatronShardDeltaSource.supports(args)


@pytest.mark.unit
def test_sparse_gather_plans_bounded_rounds():
    counts_by_rank = [[4, 0, 2, 7], [1, 3, 4, 0]]
    assert _prefix_sums(counts_by_rank[0]) == [0, 4, 4, 6, 13]
    # A checkpoint tensor larger than the target stays intact in its own round.
    assert _round_cuts(counts_by_rank, target_rank_elements=6) == [0, 2, 3, 4]


@pytest.mark.unit
def test_merge_gathered_round_preserves_checkpoint_then_rank_order():
    positions = torch.empty(0, dtype=torch.int32)
    values = torch.empty(0, dtype=torch.bfloat16)
    merged = _merge_gathered_round(
        positions,
        values,
        gathered_positions=[
            torch.tensor([10, 11, 30], dtype=torch.int32),
            torch.tensor([12, 20, 21], dtype=torch.int32),
        ],
        gathered_values=[
            torch.tensor([100, 101, 300], dtype=torch.bfloat16),
            torch.tensor([102, 200, 201], dtype=torch.bfloat16),
        ],
        counts_matrix=[[2, 0, 1, 0], [1, 2, 0, 0]],
    )

    assert [(item_positions.tolist(), item_values.tolist()) for item_positions, item_values in merged] == [
        ([10, 11, 12], [100, 101, 102]),
        ([20, 21], [200, 201]),
        ([30], [300]),
        ([], []),
    ]


def _seeded_source(shard_delta):
    source = shard_delta.MegatronShardDeltaSource(
        SimpleNamespace(),
        [],
        model_name="qwen3moe",
        max_bucket_bytes=1024,
    )
    source._seeded = True
    source._committed_version = 1
    source._buckets = [
        shard_delta._ShardBucket(
            parameter_slices=(),
            snapshot=torch.tensor([1], dtype=torch.bfloat16),
        )
    ]
    return source


@pytest.mark.unit
def test_shard_snapshot_commit_and_abort(shard_delta, monkeypatch):
    source = _seeded_source(shard_delta)
    monkeypatch.setattr(source, "_raise_collective_error", lambda _phase, error: None)
    source.begin_update(base_version=1, target_version=2)
    source._buckets[0].pending_positions = torch.tensor([0], dtype=torch.int32)
    source._buckets[0].pending_values = torch.tensor([2], dtype=torch.bfloat16)
    source.commit()

    assert source._buckets[0].snapshot.tolist() == [2]
    source.begin_update(base_version=2, target_version=3)
    source.abort()
    assert source._buckets[0].snapshot.tolist() == [2]
