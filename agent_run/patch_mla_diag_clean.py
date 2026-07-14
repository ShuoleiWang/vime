"""
Clean MLA diagnostic patch.
Step 1: Restore original vLLM files from backup
Step 2: Apply minimal, targeted patches
Step 3: Verify syntax + import
"""
import ast
import os
import shutil
import subprocess
import sys

VLLM = "/usr/local/lib/python3.12/dist-packages/vllm"
BACKUP = "/mnt/shared/aoshen/vime/projects/vime-pr286/agent_run/vllm_originals"

TARGETS = {
    "layerwise": f"{VLLM}/model_executor/model_loader/reload/layerwise.py",
    "fp8": f"{VLLM}/model_executor/layers/quantization/fp8.py",
    "quant_utils": f"{VLLM}/model_executor/layers/quantization/utils/quant_utils.py",
    "mla": f"{VLLM}/model_executor/layers/attention/mla_attention.py",
    "gpu_worker": f"{VLLM}/v1/worker/gpu_worker.py",
}

# === Step 1: Restore originals ===
for name, path in TARGETS.items():
    backup = os.path.join(BACKUP, os.path.basename(path))
    if os.path.exists(backup):
        shutil.copy2(backup, path)

# === Step 2: Apply patches ===
def patch(name, old, new):
    path = TARGETS[name]
    with open(path) as f:
        code = f.read()
    if old not in code:
        print(f"WARN: {name}: target not found, skipping")
        return False
    code = code.replace(old, new, 1)
    try:
        ast.parse(code)
    except SyntaxError as e:
        print(f"SYNTAX ERROR in {name}: {e}")
        return False
    with open(path, "w") as f:
        f.write(code)
    return True

results = []

# 2a. layerwise.py — log _finalize_attention_layer + pre/post MLA process
#     This file has `logger = init_logger(__name__)` at module level.
results.append(("lw:finalize", patch("layerwise",
    old="""def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    if info.load_numel > 0 and info.kernel_tensors is not None:""",
    new="""def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    logger.info("[MLA-DIAG] finalize_attn cls=%s numel=%s total=%s kt=%s",
                layer.__class__.__name__, info.load_numel, info.load_numel_total,
                info.kernel_tensors is not None)
    if info.load_numel > 0 and info.kernel_tensors is not None:"""
)))

results.append(("lw:mla_process", patch("layerwise",
    old="    layer.process_weights_after_loading(model_config.dtype)",
    new="""    for _n, _m in layer._modules.items():
        if "kv_b_proj" in _n:
            _w = getattr(_m, "weight", None)
            _s = getattr(_m, "weight_scale_inv", None)
            logger.info("[MLA-DIAG] PRE_MLA w=%s/%s/%.4f s=%s/%s/%.4f",
                        _w.dtype if _w is not None else "-", list(_w.shape) if _w is not None else "-",
                        _w.float().abs().max().item() if _w is not None else -1,
                        _s.dtype if _s is not None else "-", list(_s.shape) if _s is not None else "-",
                        _s.float().abs().max().item() if _s is not None else -1)
            break
    layer.process_weights_after_loading(model_config.dtype)
    for _n, _m in layer._modules.items():
        if "kv_b_proj" in _n:
            _w = getattr(_m, "weight", None)
            _s = getattr(_m, "weight_scale_inv", None)
            logger.info("[MLA-DIAG] POST_MLA w=%s/%s/%.4f s=%s/%s/%.4f",
                        _w.dtype if _w is not None else "-", list(_w.shape) if _w is not None else "-",
                        _w.float().abs().max().item() if _w is not None else -1,
                        _s.dtype if _s is not None else "-", list(_s.shape) if _s is not None else "-",
                        _s.float().abs().max().item() if _s is not None else -1)
            break"""
)))

# 2b. fp8.py — log before/after DeepGEMM kernel process
#     This file has `logger = init_logger(__name__)` at module level.
results.append(("fp8:kernel", patch("fp8",
    old="        self.fp8_linear.process_weights_after_loading(layer)",
    new="""        _s0 = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _s0 is not None:
            logger.info("[MLA-DIAG] FP8_PRE s=%s/%s/%.4f", _s0.dtype, list(_s0.shape), _s0.float().abs().max().item())
        self.fp8_linear.process_weights_after_loading(layer)
        _s1 = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _s1 is not None:
            logger.info("[MLA-DIAG] FP8_POST s=%s/%s/%.4f ptr_same=%s", _s1.dtype, list(_s1.shape), _s1.float().abs().max().item(), _s0.data_ptr() == _s1.data_ptr() if _s0 is not None else "-")"""
)))

# 2c. quant_utils.py — log identity-matrix dequant
#     This file has NO logger. We use inline import.
results.append(("qu:dequant", patch("quant_utils",
    old="    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)\n    return dequant_weights.T",
    new="""    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)
    import logging as _qlog
    _qlog.getLogger("vllm.quant").info("[MLA-DIAG] dequant_id sh=%s nan=%s abs=%.4f", list(dequant_weights.shape), dequant_weights.isnan().any().item(), dequant_weights.abs().max().item())
    return dequant_weights.T"""
)))

# 2d. mla_attention.py — log W_UK/W_UV split
#     This file has `logger = init_logger(__name__)` at module level.
results.append(("mla:split", patch("mla",
    old="""        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )""",
    new="""        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        logger.info("[MLA-DIAG] SPLIT kv_b=%s nan=%s abs=%.4f UK=%.4f UV=%.4f",
                    list(kv_b_proj_weight.shape), kv_b_proj_weight.isnan().any().item(),
                    kv_b_proj_weight.abs().max().item(), W_UK.abs().max().item(), W_UV.abs().max().item())"""
)))

# 2e. gpu_worker.py — Point A/C snapshots (keep from before)
results.append(("gw:snapshot", patch("gpu_worker",
    old="    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:",
    new="""    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        if not hasattr(self, '_snap_done'):
            self._snap_done = True
            import logging as _swlog
            _l = _swlog.getLogger("vllm.worker")
            for _n, _p in self.model_runner.model.named_parameters():
                if "layers.3.self_attn.kv_b_proj.weight" in _n:
                    _l.info("[WEIGHT-SNAP-A] %s dt=%s sh=%s abs=%.4f", _n, _p.dtype, list(_p.shape), _p.float().abs().max().item())
            for _n, _mod in self.model_runner.model.named_modules():
                if "layers.3." in _n and hasattr(_mod, "W_UV"):
                    _l.info("[WEIGHT-SNAP-A-MLA] W_UV=%s/%.4f W_UK_T=%s/%.4f", list(_mod.W_UV.shape), _mod.W_UV.float().abs().max().item(), list(_mod.W_UK_T.shape) if hasattr(_mod,"W_UK_T") else "-", _mod.W_UK_T.float().abs().max().item() if hasattr(_mod,"W_UK_T") else -1)
                    break"""
)))

results.append(("gw:snap_c", patch("gpu_worker",
    old="        self._weight_update_active = False\n        self._is_checkpoint_format = True\n\n    def shutdown(self) -> None:",
    new="""        import logging as _fwlog
        _l = _fwlog.getLogger("vllm.worker")
        for _n, _p in self.model_runner.model.named_parameters():
            if "layers.3.self_attn.kv_b_proj.weight" in _n:
                _l.info("[WEIGHT-SNAP-C] %s dt=%s sh=%s abs=%.4f", _n, _p.dtype, list(_p.shape), _p.float().abs().max().item())
        for _n, _mod in self.model_runner.model.named_modules():
            if "layers.3." in _n and hasattr(_mod, "W_UV"):
                _l.info("[WEIGHT-SNAP-C-MLA] W_UV=%s/%.4f W_UK_T=%s/%.4f", list(_mod.W_UV.shape), _mod.W_UV.float().abs().max().item(), list(_mod.W_UK_T.shape) if hasattr(_mod,"W_UK_T") else "-", _mod.W_UK_T.float().abs().max().item() if hasattr(_mod,"W_UK_T") else -1)
                break
        self._weight_update_active = False
        self._is_checkpoint_format = True

    def shutdown(self) -> None:"""
)))

# === Step 3: Verify imports ===
all_ok = all(ok for _, ok in results)
if all_ok:
    for mod_path, label in [
        ("vllm.model_executor.model_loader.reload.layerwise", "layerwise"),
        ("vllm.model_executor.layers.quantization.fp8", "fp8"),
        ("vllm.model_executor.layers.quantization.utils.quant_utils", "quant_utils"),
        ("vllm.model_executor.layers.attention.mla_attention", "mla"),
        ("vllm.v1.worker.gpu_worker", "gpu_worker"),
    ]:
        r = subprocess.run(["python3", "-c", f"import {mod_path}"], capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            print(f"IMPORT FAIL: {label}: {r.stderr[-300:]}")
            all_ok = False
        else:
            print(f"  import {label}: OK")

for name, ok in results:
    status = "OK" if ok else "FAIL"
    print(f"  patch {name}: {status}")

if all_ok:
    print(f"SUCCESS: {len(results)} patches applied and verified")
else:
    print("ERRORS — see above")
    sys.exit(1)
