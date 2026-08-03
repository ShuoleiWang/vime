"""CPU protocol tests for VIME's custom vLLM direct-DWU receiver."""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

NUM_GPUS = 0


@pytest.fixture
def receiver_module():
    module_names = [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.weight_transfer",
        "vllm.distributed.weight_transfer.base",
        "vllm.distributed.weight_transfer.nccl_engine",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.ep_weight_filter",
        "vllm.model_executor.model_loader.reload",
    ]
    saved = {name: sys.modules.get(name) for name in module_names}

    class Factory:
        registry = {}

        @classmethod
        def register_engine(cls, name, engine_cls):
            cls.registry[name] = engine_cls

    class WeightTransferUpdateInfo:
        pass

    class NCCLWeightTransferEngine:
        def __init__(self, config, vllm_config, device, model):
            self.config = config
            self.vllm_config = vllm_config
            self.parallel_config = vllm_config.parallel_config
            self.model_config = vllm_config.model_config
            self.device = device
            self.model = model
            self.model_update_group = None

        def update_weights(self, update_info):
            typed = self.update_info_cls(**update_info)
            self.receive_weights(typed)
            torch.accelerator.synchronize()

        def shutdown(self):
            self.model_update_group = None

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    distributed = types.ModuleType("vllm.distributed")
    distributed.__path__ = []
    weight_transfer = types.ModuleType("vllm.distributed.weight_transfer")
    weight_transfer.__path__ = []
    weight_transfer.WeightTransferEngineFactory = Factory
    base = types.ModuleType("vllm.distributed.weight_transfer.base")
    base.WeightTransferUpdateInfo = WeightTransferUpdateInfo
    nccl = types.ModuleType("vllm.distributed.weight_transfer.nccl_engine")
    nccl.NCCLWeightTransferEngine = NCCLWeightTransferEngine

    model_executor = types.ModuleType("vllm.model_executor")
    model_executor.__path__ = []
    model_loader = types.ModuleType("vllm.model_executor.model_loader")
    model_loader.__path__ = []
    ep_filter_name = "vllm.model_executor.model_loader.ep_weight_filter"
    ep_weight_filter = types.ModuleType(ep_filter_name)
    ep_weight_filter.compute_local_expert_ids = lambda *args, **kwargs: None

    def should_skip_weight(name, local_ids):
        if ".experts." not in name:
            return False
        expert_id = name.split(".experts.", 1)[1].split(".", 1)[0]
        return (
            local_ids is not None
            and expert_id.isdigit()
            and int(expert_id) not in local_ids
            and name.endswith(".weight")
        )

    ep_weight_filter.should_skip_weight = should_skip_weight
    reload_module = types.ModuleType("vllm.model_executor.model_loader.reload")
    reload_module.events = []
    reload_module.initialize_layerwise_reload = lambda model: reload_module.events.append(("initialize", model))
    reload_module.finalize_layerwise_reload = lambda model, config: reload_module.events.append(
        ("finalize", model, config)
    )

    sys.modules.update(
        {
            "vllm": vllm,
            "vllm.distributed": distributed,
            "vllm.distributed.weight_transfer": weight_transfer,
            "vllm.distributed.weight_transfer.base": base,
            "vllm.distributed.weight_transfer.nccl_engine": nccl,
            "vllm.model_executor": model_executor,
            "vllm.model_executor.model_loader": model_loader,
            "vllm.model_executor.model_loader.ep_weight_filter": ep_weight_filter,
            "vllm.model_executor.model_loader.reload": reload_module,
        }
    )

    module_path = Path(__file__).resolve().parents[2] / "vime" / "backends" / "vllm_utils" / "checkpoint_delta.py"
    module_name = "test_vime_checkpoint_delta_receiver_module"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module._test_factory = Factory
    module._test_reload = reload_module

    try:
        yield module
    finally:
        sys.modules.pop(module_name, None)
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@dataclass
class _Patch:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    values: torch.Tensor
    indices: torch.Tensor | None = None


class _ReceiveGroup:
    def __init__(self, payloads):
        self.payloads = list(payloads)

    def broadcast(self, destination, *, src, stream):
        assert src == 0
        assert stream == "current-stream"
        destination.copy_(self.payloads.pop(0))


def _make_engine(module, monkeypatch):
    loaded = []

    def load_patches(model, patches, *, validate_unique_indices):
        assert validate_unique_indices is False
        loaded.extend(patches)
        return {patch.name for patch in patches}

    monkeypatch.setattr(
        module,
        "_checkpoint_patch_api",
        lambda: (_Patch, load_patches),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: "current-stream")
    model = object()
    engine = object.__new__(module.VimeDeltaNCCLWeightTransferEngine)
    engine.config = types.SimpleNamespace()
    engine.vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
    )
    engine.parallel_config = engine.vllm_config.parallel_config
    engine.model_config = engine.vllm_config.model_config
    engine.device = torch.device("cpu")
    engine.model = model
    engine.model_update_group = None
    engine._committed_version = 0
    engine._session_base_version = None
    engine._session_target_version = None
    engine._session_encoding = None
    engine._next_sequence_no = 0
    engine._reload_initialized = False
    engine._final_received = False
    engine._update_failed = False
    engine._local_expert_ids = None
    return engine, loaded


def _info(module, **overrides):
    values = dict(
        schema_version=1,
        base_version=0,
        target_version=1,
        sequence_no=0,
        is_final=False,
        encoding="dense",
        patches=[
            {
                "name": "model.weight",
                "shape": [2],
                "dtype_name": "bfloat16",
                "value_start": 0,
                "value_end": 2,
                "position_start": 0,
                "position_end": 0,
            }
        ],
        position_count=0,
        value_count=2,
        value_dtype_name="bfloat16",
    )
    values.update(overrides)
    return module.VimeDeltaNCCLUpdateInfo(**values)


@pytest.mark.unit
def test_worker_extension_import_registers_direct_backend(receiver_module):
    assert receiver_module._test_factory.registry["vime_delta_nccl"] is (
        receiver_module.VimeDeltaNCCLWeightTransferEngine
    )


@pytest.mark.unit
def test_constructor_runs_capability_checks_before_nccl_init(
    receiver_module,
    monkeypatch,
):
    monkeypatch.setattr(
        receiver_module,
        "_checkpoint_patch_api",
        lambda: (_Patch, lambda *args, **kwargs: set()),
    )
    vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
        quant_config=None,
        speculative_config=None,
    )

    with pytest.raises(NotImplementedError, match="requires CUDA"):
        receiver_module.VimeDeltaNCCLWeightTransferEngine(
            types.SimpleNamespace(),
            vllm_config,
            torch.device("cpu"),
            object(),
        )


@pytest.mark.unit
def test_dense_seed_uses_reload_lifecycle_and_commits_version(
    receiver_module,
    monkeypatch,
):
    engine, loaded = _make_engine(receiver_module, monkeypatch)
    engine.model_update_group = _ReceiveGroup([torch.tensor([1, 2], dtype=torch.bfloat16)])

    engine.start_weight_update()
    engine.receive_weights(_info(receiver_module))
    engine.receive_weights(
        _info(
            receiver_module,
            sequence_no=1,
            is_final=True,
            patches=[],
            value_count=0,
        )
    )
    engine.finish_weight_update()

    assert [event[0] for event in receiver_module._test_reload.events] == [
        "initialize",
        "finalize",
    ]
    assert len(loaded) == 1
    assert loaded[0].indices is None
    assert torch.equal(loaded[0].values, torch.tensor([1, 2], dtype=torch.bfloat16))
    assert engine._committed_version == 1


@pytest.mark.unit
def test_sparse_patch_and_noop_both_advance_transaction_version(
    receiver_module,
    monkeypatch,
):
    engine, loaded = _make_engine(receiver_module, monkeypatch)
    engine._committed_version = 1
    engine.model_update_group = _ReceiveGroup(
        [
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([9], dtype=torch.bfloat16),
        ]
    )

    sparse_patch = _info(
        receiver_module,
        base_version=1,
        target_version=2,
        encoding="indices",
        position_count=1,
        value_count=1,
        patches=[
            {
                "name": "model.weight",
                "shape": [2],
                "dtype_name": "bfloat16",
                "value_start": 0,
                "value_end": 1,
                "position_start": 0,
                "position_end": 1,
            }
        ],
    )
    sparse_final = _info(
        receiver_module,
        base_version=1,
        target_version=2,
        sequence_no=1,
        is_final=True,
        encoding="indices",
        patches=[],
        position_count=0,
        value_count=0,
    )
    engine.start_weight_update()
    engine.receive_weights(sparse_patch)
    engine.receive_weights(sparse_final)
    engine.finish_weight_update()

    assert torch.equal(loaded[0].indices, torch.tensor([1], dtype=torch.int32))
    assert torch.equal(loaded[0].values, torch.tensor([9], dtype=torch.bfloat16))
    assert engine._committed_version == 2
    assert receiver_module._test_reload.events == []

    engine.start_weight_update()
    engine.receive_weights(
        _info(
            receiver_module,
            base_version=2,
            target_version=3,
            is_final=True,
            encoding="indices",
            patches=[],
            value_count=0,
        )
    )
    engine.finish_weight_update()
    assert engine._committed_version == 3
    assert len(loaded) == 1


@pytest.mark.unit
def test_ep_filter_skips_nonlocal_expert_weights(
    receiver_module,
    monkeypatch,
):
    engine, loaded = _make_engine(receiver_module, monkeypatch)
    engine._local_expert_ids = {0}
    engine.model_update_group = _ReceiveGroup(
        [
            torch.tensor([0, 0, 0], dtype=torch.int32),
            torch.tensor([1, 2, 3], dtype=torch.bfloat16),
        ]
    )

    names = [
        "model.dense.weight",
        "model.experts.0.up_proj.weight",
        "model.experts.1.up_proj.weight",
    ]
    patches = [
        {
            "name": name,
            "shape": [1],
            "dtype_name": "bfloat16",
            "value_start": i,
            "value_end": i + 1,
            "position_start": i,
            "position_end": i + 1,
        }
        for i, name in enumerate(names)
    ]
    engine.start_weight_update()
    engine.receive_weights(
        _info(
            receiver_module,
            encoding="indices",
            patches=patches,
            position_count=3,
            value_count=3,
        )
    )

    assert [patch.name for patch in loaded] == [
        "model.dense.weight",
        "model.experts.0.up_proj.weight",
    ]
    assert engine.model_update_group.payloads == []


@pytest.mark.unit
def test_receiver_rejects_base_or_sequence_mismatch_and_poison_fails_stop(
    receiver_module,
    monkeypatch,
):
    engine, _ = _make_engine(receiver_module, monkeypatch)
    engine.model_update_group = _ReceiveGroup([])
    engine.start_weight_update()

    with pytest.raises(RuntimeError, match="base version mismatch"):
        engine.receive_weights(
            _info(
                receiver_module,
                base_version=2,
                target_version=3,
                is_final=True,
                encoding="indices",
                patches=[],
                value_count=0,
            )
        )

    with pytest.raises(RuntimeError, match="restart and dense-seed"):
        engine.start_weight_update()


@pytest.mark.unit
def test_data_payload_is_drained_before_worker_local_version_error(
    receiver_module,
    monkeypatch,
):
    engine, _ = _make_engine(receiver_module, monkeypatch)
    engine._committed_version = 4
    group = _ReceiveGroup(
        [
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([9], dtype=torch.bfloat16),
        ]
    )
    engine.model_update_group = group
    engine.start_weight_update()

    with pytest.raises(RuntimeError, match="base version mismatch"):
        engine.receive_weights(
            _info(
                receiver_module,
                base_version=1,
                target_version=2,
                encoding="indices",
                position_count=1,
                value_count=1,
                patches=[
                    {
                        "name": "model.weight",
                        "shape": [2],
                        "dtype_name": "bfloat16",
                        "value_start": 0,
                        "value_end": 1,
                        "position_start": 0,
                        "position_end": 1,
                    }
                ],
            )
        )

    assert group.payloads == []


@pytest.mark.unit
def test_parse_or_synchronize_failure_poisons_receiver(
    receiver_module,
    monkeypatch,
):
    engine, _ = _make_engine(receiver_module, monkeypatch)
    with pytest.raises(TypeError):
        engine.update_weights({"schema_version": 1})
    assert engine._update_failed is True

    engine, _ = _make_engine(receiver_module, monkeypatch)
    engine.model_update_group = _ReceiveGroup([])
    monkeypatch.setattr(
        torch.accelerator,
        "synchronize",
        lambda: (_ for _ in ()).throw(RuntimeError("sync failed")),
    )
    final = _info(
        receiver_module,
        is_final=True,
        encoding="indices",
        patches=[],
        value_count=0,
    )
    with pytest.raises(RuntimeError, match="sync failed"):
        engine.update_weights(final.__dict__)
    assert engine._update_failed is True
