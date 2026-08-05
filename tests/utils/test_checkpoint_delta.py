"""Pure-CPU tests for checkpoint-coordinate delta source transactions."""

from __future__ import annotations

import pytest
import torch

from vime.backends.megatron_utils.update_weight.checkpoint_delta import (
    CheckpointDeltaBuilder,
    CheckpointDeltaSource,
    SparseCheckpointPatch,
)

NUM_GPUS = 0


def _bf16(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bfloat16)


def _commit_seed(
    source: CheckpointDeltaSource,
    named_tensors: list[tuple[str, torch.Tensor]],
) -> None:
    source.begin_update(base_version=0, target_version=1)
    assert source.encode_chunk(named_tensors)
    source.finish_update()
    source.commit()


@pytest.mark.unit
def test_dense_seed_emits_final_with_versions_and_monotonic_sequences():
    source = CheckpointDeltaSource()
    source.begin_update(base_version=0, target_version=1)

    first = source.encode_chunk([("model.a", _bf16([1, 2]))])
    second = source.encode_chunk([("model.b", _bf16([[3, 4], [5, 6]]))])
    final = source.finish_update()

    assert len(first) == len(second) == 1
    assert [first[0].sequence_no, second[0].sequence_no, final.sequence_no] == [0, 1, 2]
    for chunk in (first[0], second[0], final):
        assert chunk.schema_version == 1
        assert chunk.base_version == 0
        assert chunk.target_version == 1
        assert chunk.encoding == "dense"

    assert not first[0].is_final
    assert not second[0].is_final
    assert final.is_final
    assert first[0].positions.numel() == 0
    assert second[0].positions.numel() == 0
    assert torch.equal(first[0].values, _bf16([1, 2]))
    assert torch.equal(second[0].values, _bf16([3, 4, 5, 6]))
    assert [patch.name for patch in first[0].patches + second[0].patches] == [
        "model.a",
        "model.b",
    ]
    assert final.patches == []
    assert list(final.wire_tensors()) == []
    assert final.update_info() == {
        "schema_version": 1,
        "base_version": 0,
        "target_version": 1,
        "sequence_no": 2,
        "is_final": True,
        "encoding": "dense",
        "patches": [],
        "position_count": 0,
        "value_count": 0,
        "value_dtype_name": "bfloat16",
    }


@pytest.mark.unit
def test_steady_update_emits_absolute_sparse_checkpoint_values():
    source = CheckpointDeltaSource()
    _commit_seed(
        source,
        [
            ("model.a", _bf16([[1, 2], [3, 4]])),
            ("model.b", _bf16([0.0, 20, 30])),
        ],
    )

    source.begin_update(base_version=1, target_version=2)
    chunks = source.encode_chunk(
        [
            ("model.a", _bf16([[1, 9], [3, -4]])),
            ("model.b", _bf16([-0.0, 20, 30])),
        ]
    )
    final = source.finish_update()

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.encoding == "indices"
    assert (chunk.base_version, chunk.target_version, chunk.sequence_no) == (1, 2, 0)
    assert not chunk.is_final
    assert torch.equal(chunk.positions, torch.tensor([1, 3, 0], dtype=torch.int32))
    # These are the absolute target values, not arithmetic deltas from the seed.
    assert torch.equal(chunk.values, _bf16([9, -4, -0.0]))
    assert torch.signbit(chunk.values[-1])
    assert [patch.name for patch in chunk.patches] == ["model.a", "model.b"]
    assert [
        (
            patch.value_start,
            patch.value_end,
            patch.position_start,
            patch.position_end,
        )
        for patch in chunk.patches
    ] == [(0, 2, 0, 2), (2, 3, 2, 3)]
    assert final.is_final
    assert final.encoding == "indices"
    assert final.sequence_no == 1
    assert source.total_elements == 7
    assert source.changed_elements == 3
    assert source.wire_bytes == 18

    source.commit()
    source.begin_update(base_version=2, target_version=3)
    assert (
        source.encode_chunk(
            [
                ("model.a", _bf16([[1, 9], [3, -4]])),
                ("model.b", _bf16([-0.0, 20, 30])),
            ]
        )
        == []
    )
    source.abort()


@pytest.mark.unit
def test_noop_steady_update_emits_only_an_empty_final_chunk():
    source = CheckpointDeltaSource()
    seed = _bf16([1, 2, 3])
    weights = [("model.a", seed)]
    _commit_seed(source, weights)

    # The committed snapshot must not share storage with a CPU input tensor.
    seed[0] = 9
    weights = [("model.a", _bf16([1, 2, 3]))]
    source.begin_update(base_version=1, target_version=2)
    assert source.encode_chunk(weights) == []
    final = source.finish_update()

    assert final.is_final
    assert final.encoding == "indices"
    assert (final.base_version, final.target_version, final.sequence_no) == (1, 2, 0)
    assert final.patches == []
    assert final.positions.numel() == 0
    assert final.values.numel() == 0
    assert list(final.wire_tensors()) == []
    assert source.total_elements == 3
    assert source.changed_elements == 0

    source.commit()
    # A no-op is still a committed version transition.
    source.begin_update(base_version=2, target_version=3)
    source.abort()


@pytest.mark.unit
def test_abort_keeps_the_last_committed_baseline():
    source = CheckpointDeltaSource()
    _commit_seed(source, [("model.a", _bf16([1, 2, 3]))])

    source.begin_update(base_version=1, target_version=2)
    aborted = source.encode_chunk([("model.a", _bf16([10, 2, 3]))])
    assert torch.equal(aborted[0].positions, torch.tensor([0], dtype=torch.int32))
    source.finish_update()
    source.abort()

    # If abort had advanced the baseline to [10, 2, 3], index 0 would also be
    # reported here. Retrying version 2 must still compare with committed v1.
    source.begin_update(base_version=1, target_version=2)
    retried = source.encode_chunk([("model.a", _bf16([1, 8, 3]))])
    assert len(retried) == 1
    assert torch.equal(retried[0].positions, torch.tensor([1], dtype=torch.int32))
    assert torch.equal(retried[0].values, _bf16([8]))
    source.abort()


@pytest.mark.unit
def test_commit_updates_independent_buckets():
    source = CheckpointDeltaSource()
    source.begin_update(base_version=0, target_version=1)
    source.encode_chunk([("model.a", _bf16([1, 2]))])
    source.encode_chunk([("model.b", _bf16([3, 4]))])
    source.finish_update()
    source.commit()

    source.begin_update(base_version=1, target_version=2)
    source.encode_chunk([("model.a", _bf16([10, 2]))])
    source.encode_chunk([("model.b", _bf16([3, 40]))])
    source.finish_update()
    source.commit()

    source.begin_update(base_version=2, target_version=3)
    assert source.encode_chunk([("model.a", _bf16([10, 2]))]) == []
    assert source.encode_chunk([("model.b", _bf16([3, 40]))]) == []
    source.abort()


@pytest.mark.unit
def test_inventory_drift_and_version_mismatch_are_rejected():
    source = CheckpointDeltaSource()
    _commit_seed(
        source,
        [
            ("model.a", _bf16([1, 2])),
            ("model.b", _bf16([3, 4])),
        ],
    )

    with pytest.raises(RuntimeError, match=r"snapshot=1, update=0"):
        source.begin_update(base_version=0, target_version=1)
    with pytest.raises(ValueError, match=r"target_version must be base_version \+ 1"):
        source.begin_update(base_version=1, target_version=3)

    source.begin_update(base_version=1, target_version=2)
    with pytest.raises(RuntimeError, match=r"bucket 0 tensor count changed: expected 2, got 3"):
        source.encode_chunk(
            [
                ("model.a", _bf16([1, 2])),
                ("model.b", _bf16([3, 4])),
                ("model.c", _bf16([5, 6])),
            ]
        )
    source.abort()

    source.begin_update(base_version=1, target_version=2)
    with pytest.raises(RuntimeError, match=r"bucket 0 tensor count changed: expected 2, got 1"):
        source.encode_chunk([("model.a", _bf16([1, 2]))])
    source.abort()

    bucketed = CheckpointDeltaSource()
    bucketed.begin_update(base_version=0, target_version=1)
    bucketed.encode_chunk([("model.a", _bf16([1, 2]))])
    bucketed.encode_chunk([("model.b", _bf16([3, 4]))])
    bucketed.finish_update()
    bucketed.commit()

    bucketed.begin_update(base_version=1, target_version=2)
    assert bucketed.encode_chunk([("model.a", _bf16([1, 2]))]) == []
    with pytest.raises(RuntimeError, match=r"bucket count changed: expected 2, got 1"):
        bucketed.finish_update()
    bucketed.abort()

    fresh = CheckpointDeltaSource()
    with pytest.raises(ValueError, match="must start at version 0"):
        fresh.begin_update(base_version=1, target_version=2)


@pytest.mark.unit
def test_checkpoint_builder_accepts_dense_seed_then_external_sparse_patches():
    builder = CheckpointDeltaBuilder()
    builder.begin_update(base_version=0, target_version=1, encoding="dense")
    dense = builder.encode_dense([("model.a", _bf16([1, 2, 3]))])
    assert dense is not None
    assert builder.checkpoint_inventory == (("model.a", (3,)),)
    builder.finish_update()
    # The shard-local source validates its registry against the committed seed
    # after transfer finishes but before this source transaction commits.
    assert builder.checkpoint_inventory == (("model.a", (3,)),)
    builder.commit()
    assert builder.checkpoint_inventory == ()

    builder.begin_update(base_version=1, target_version=2, encoding="indices")
    assert builder.checkpoint_inventory == ()
    sparse = builder.encode_sparse(
        [
            SparseCheckpointPatch(
                name="model.a",
                shape=(3,),
                positions=torch.tensor([0, 2], dtype=torch.int32),
                values=_bf16([-0.0, 9]),
            )
        ]
    )
    final = builder.finish_update()

    assert sparse is not None
    assert sparse.encoding == "indices"
    assert torch.equal(sparse.positions, torch.tensor([0, 2], dtype=torch.int32))
    assert torch.equal(sparse.values, _bf16([-0.0, 9]))
    assert torch.signbit(sparse.values[0])
    assert sparse.patches[0].name == "model.a"
    assert final.is_final
    assert final.sequence_no == 1
    builder.abort()
