"""
Restore vLLM originals + apply minimal diagnostic patches.
All patches use each file's EXISTING module-level logger.
Every patch is verified with ast.parse before writing.
"""
import ast
import sys
import shutil
import os

VLLM = "/usr/local/lib/python3.12/dist-packages/vllm"
BACKUP = "/mnt/shared/aoshen/vime/projects/vime-pr286/agent_run/vllm_originals"

TARGETS = {
    "fp8": f"{VLLM}/model_executor/layers/quantization/fp8.py",
    "gpu_worker": f"{VLLM}/v1/worker/gpu_worker.py",
    "layerwise": f"{VLLM}/model_executor/model_loader/reload/layerwise.py",
    "mla": f"{VLLM}/model_executor/layers/attention/mla_attention.py",
    "quant_utils": f"{VLLM}/model_executor/layers/quantization/utils/quant_utils.py",
}

# ── Step 1: Restore all originals ──
for name, dst in TARGETS.items():
    src = os.path.join(BACKUP, os.path.basename(dst))
    if not os.path.exists(src):
        print(f"FATAL: backup missing: {src}")
        sys.exit(1)
    shutil.copy2(src, dst)

print("Step 1: all originals restored")

# ── Step 2: Apply patches ──
def apply(name, old, new):
    path = TARGETS[name]
    with open(path) as f:
        code = f.read()
    if old not in code:
        return f"FAIL: anchor not found in {name}"
    code = code.replace(old, new, 1)
    try:
        ast.parse(code)
    except SyntaxError as e:
        return f"FAIL: syntax error in {name}: {e}"
    with open(path, "w") as f:
        f.write(code)
    return "ok"

results = []

# ── 2a: gpu_worker.py — Point A snapshot (before first update_weights) ──
# gpu_worker.py has NO module-level logger; use inline import once.
results.append(("gpu_worker:snap_a", apply("gpu_worker",
    "    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:",
    """    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        if not hasattr(self, '_snap_a_done'):
            self._snap_a_done = True
            import logging as _gwlog
            _gl = _gwlog.getLogger("vllm.snap")
            for _pn, _pp in self.model_runner.model.named_parameters():
                if "layers.3.self_attn.kv_b_proj.weight" in _pn or "layers.3.mlp.gate_proj.weight" in _pn:
                    _gl.info("[SNAP-A] %s dt=%s sh=%s abs=%.4f nan=%s",
                             _pn, _pp.dtype, list(_pp.shape), _pp.float().abs().max().item(), _pp.isnan().any().item())
                if "layers.3.self_attn.kv_b_proj.weight_scale" in _pn:
                    _gl.info("[SNAP-A] %s dt=%s sh=%s abs=%.4f", _pn, _pp.dtype, list(_pp.shape), _pp.float().abs().max().item())
            for _mn, _mm in self.model_runner.model.named_modules():
                if "layers.3." in _mn and hasattr(_mm, "W_UV"):
                    _gl.info("[SNAP-A-MLA] %s W_UV=%s abs=%.4f", _mn, list(_mm.W_UV.shape), _mm.W_UV.float().abs().max().item())
                    break"""
)))

# ── 2b: gpu_worker.py — Point C snapshot (after finish_weight_update) ──
results.append(("gpu_worker:snap_c", apply("gpu_worker",
    "        self._weight_update_active = False\n        self._is_checkpoint_format = True\n\n    def shutdown(self) -> None:",
    """        import logging as _gwlog2
        _gl2 = _gwlog2.getLogger("vllm.snap")
        for _pn, _pp in self.model_runner.model.named_parameters():
            if "layers.3.self_attn.kv_b_proj.weight" in _pn or "layers.3.mlp.gate_proj.weight" in _pn:
                _gl2.info("[SNAP-C] %s dt=%s sh=%s abs=%.4f nan=%s",
                          _pn, _pp.dtype, list(_pp.shape), _pp.float().abs().max().item(), _pp.isnan().any().item())
            if "layers.3.self_attn.kv_b_proj.weight_scale" in _pn:
                _gl2.info("[SNAP-C] %s dt=%s sh=%s abs=%.4f", _pn, _pp.dtype, list(_pp.shape), _pp.float().abs().max().item())
        for _mn, _mm in self.model_runner.model.named_modules():
            if "layers.3." in _mn and hasattr(_mm, "W_UV"):
                _gl2.info("[SNAP-C-MLA] %s W_UV=%s abs=%.4f", _mn, list(_mm.W_UV.shape), _mm.W_UV.float().abs().max().item())
                break
        self._weight_update_active = False
        self._is_checkpoint_format = True

    def shutdown(self) -> None:"""
)))

# ── 2c: layerwise.py — log finalize_attention_layer entry ──
# layerwise.py HAS `logger = init_logger(__name__)` at module level.
results.append(("layerwise:finalize", apply("layerwise",
    """def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    if info.load_numel > 0 and info.kernel_tensors is not None:""",
    """def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    logger.info("[MLA-DIAG] finalize_attn cls=%s numel=%s kt=%s",
                layer.__class__.__name__, info.load_numel, info.kernel_tensors is not None)
    if info.load_numel > 0 and info.kernel_tensors is not None:"""
)))

# ── 2d: layerwise.py — pre/post MLA process_weights_after_loading ──
results.append(("layerwise:mla", apply("layerwise",
    "    layer.process_weights_after_loading(model_config.dtype)",
    """    _kvb = None
    for _cn, _cm in layer._modules.items():
        if "kv_b_proj" in _cn:
            _kvb = _cm
            break
    if _kvb is not None:
        _pw = getattr(_kvb, "weight", None)
        _ps = getattr(_kvb, "weight_scale_inv", None)
        logger.info("[MLA-DIAG] PRE_MLA kv_b w=%s/%s/abs=%.4f s=%s/%s/abs=%.4f",
                    _pw.dtype if _pw is not None else "-",
                    list(_pw.shape) if _pw is not None else "-",
                    _pw.float().abs().max().item() if _pw is not None else -1,
                    _ps.dtype if _ps is not None else "-",
                    list(_ps.shape) if _ps is not None else "-",
                    _ps.float().abs().max().item() if _ps is not None else -1)
    layer.process_weights_after_loading(model_config.dtype)
    if _kvb is not None:
        _pw2 = getattr(_kvb, "weight", None)
        _ps2 = getattr(_kvb, "weight_scale_inv", None)
        logger.info("[MLA-DIAG] POST_MLA kv_b w=%s/%s/abs=%.4f s=%s/%s/abs=%.4f",
                    _pw2.dtype if _pw2 is not None else "-",
                    list(_pw2.shape) if _pw2 is not None else "-",
                    _pw2.float().abs().max().item() if _pw2 is not None else -1,
                    _ps2.dtype if _ps2 is not None else "-",
                    list(_ps2.shape) if _ps2 is not None else "-",
                    _ps2.float().abs().max().item() if _ps2 is not None else -1)"""
)))

# ── 2e: fp8.py — pre/post kernel process ──
# fp8.py HAS `logger = init_logger(__name__)` at module level.
# NOTE: "self.fp8_linear.process_weights_after_loading(layer)" appears TWICE
# in the same method — once in Marlin branch (returns early), once in non-Marlin.
# Must use unique anchors to avoid UnboundLocalError from Python scoping.
#
# Patch the NON-Marlin path (line ~444, after "layer.input_scale = None"):
results.append(("fp8:kernel", apply("fp8",
    """        else:
            layer.input_scale = None

        self.fp8_linear.process_weights_after_loading(layer)""",
    """        else:
            layer.input_scale = None

        _fp8_s_before = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _fp8_s_before is not None:
            logger.info("[MLA-DIAG] FP8_PRE scale dt=%s sh=%s abs=%.4f",
                        _fp8_s_before.dtype, list(_fp8_s_before.shape),
                        _fp8_s_before.float().abs().max().item())
        self.fp8_linear.process_weights_after_loading(layer)
        _fp8_s_after = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _fp8_s_after is not None:
            logger.info("[MLA-DIAG] FP8_POST scale dt=%s sh=%s abs=%.4f same_ptr=%s",
                        _fp8_s_after.dtype, list(_fp8_s_after.shape),
                        _fp8_s_after.float().abs().max().item(),
                        _fp8_s_before.data_ptr() == _fp8_s_after.data_ptr() if _fp8_s_before is not None else "N/A")"""
)))

# ── 2f: quant_utils.py — log identity dequant ──
# quant_utils.py has NO logger. Add inline import.
results.append(("quant_utils:dequant", apply("quant_utils",
    "    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)\n    return dequant_weights.T",
    """    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)
    import logging as _qulog
    _qulog.getLogger("vllm.snap").info("[MLA-DIAG] dequant_id sh=%s nan=%s abs=%.4f",
                                        list(dequant_weights.shape),
                                        dequant_weights.isnan().any().item(),
                                        dequant_weights.abs().max().item())
    return dequant_weights.T"""
)))

# ── 2g: mla_attention.py — log W_UK/W_UV split ──
# mla_attention.py HAS `logger = init_logger(__name__)` at module level.
results.append(("mla:split", apply("mla",
    """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )""",
    """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        logger.info("[MLA-DIAG] SPLIT kv_b=%s nan=%s abs=%.4f UK=%.4f UV=%.4f",
                    list(kv_b_proj_weight.shape), kv_b_proj_weight.isnan().any().item(),
                    kv_b_proj_weight.abs().max().item(), W_UK.abs().max().item(), W_UV.abs().max().item())"""
)))

# ── Step 3: Report ──
fail = False
for name, r in results:
    print(f"  {name}: {r}")
    if r != "ok":
        fail = True

if fail:
    print("ERRORS — aborting")
    sys.exit(1)
else:
    print(f"Step 2: {len(results)} patches applied, all syntax-verified")
