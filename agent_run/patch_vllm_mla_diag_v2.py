"""
Patch vLLM for MLA reload diagnostics — v2 (fixed logging import issues).
Tests syntax locally before writing.
"""
import sys
import ast
import textwrap

FILES = {
    "layerwise": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/reload/layerwise.py",
    "fp8": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/fp8.py",
    "quant": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/quant_utils.py",
    "mla": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/mla_attention.py",
}

def safe_patch(filepath, old, new, label, max_count=1):
    """Apply patch only if old text found and new code parses correctly."""
    with open(filepath) as f:
        code = f.read()
    if "[MLA-DIAG]" in code and label in code:
        return "skip"
    if old not in code:
        return f"FAIL:target_not_found({label})"
    # Verify the replacement is valid Python by parsing a wrapper
    try:
        ast.parse(f"def _test():\n{textwrap.indent(new, '    ')}")
    except SyntaxError as e:
        return f"FAIL:syntax({label}): {e}"
    code = code.replace(old, new, max_count)
    with open(filepath, "w") as f:
        f.write(code)
    return "ok"

results = []

# ============================================================
# 1. layerwise.py — _finalize_attention_layer entry log
#    Uses the file's existing logger (init_logger at top)
# ============================================================
r = safe_patch(
    FILES["layerwise"],
    old="""def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    if info.load_numel > 0 and info.kernel_tensors is not None:""",
    new="""def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    logger.info(
        "[MLA-DIAG] _finalize_attention cls=%s load_numel=%s total=%s has_kt=%s n_loaded=%s",
        layer.__class__.__name__, info.load_numel, info.load_numel_total,
        info.kernel_tensors is not None, len(info.loaded_weights),
    )
    if info.load_numel > 0 and info.kernel_tensors is not None:""",
    label="_finalize_attention",
)
results.append(("layerwise:finalize", r))

# 2. layerwise.py — after process_weights_after_loading, log kv_b_proj state
r = safe_patch(
    FILES["layerwise"],
    old="    layer.process_weights_after_loading(model_config.dtype)",
    new="""    _has_kv = False
    for _cn, _cm in layer._modules.items():
        if "kv_b_proj" in _cn:
            _has_kv = True
            _cw = getattr(_cm, "weight", None)
            _cs = getattr(_cm, "weight_scale_inv", None)
            logger.info(
                "[MLA-DIAG] PRE_MLA_PROCESS kv_b_proj.weight dt=%s sh=%s abs=%.6f | scale dt=%s sh=%s abs=%.6f",
                _cw.dtype if _cw is not None else None, list(_cw.shape) if _cw is not None else None,
                _cw.float().abs().max().item() if _cw is not None else -1,
                _cs.dtype if _cs is not None else None, list(_cs.shape) if _cs is not None else None,
                _cs.float().abs().max().item() if _cs is not None else -1,
            )
            break
    layer.process_weights_after_loading(model_config.dtype)
    if _has_kv:
        for _cn, _cm in layer._modules.items():
            if "kv_b_proj" in _cn:
                _cw = getattr(_cm, "weight", None)
                _cs = getattr(_cm, "weight_scale_inv", None)
                logger.info(
                    "[MLA-DIAG] POST_MLA_PROCESS kv_b_proj.weight dt=%s sh=%s abs=%.6f | scale dt=%s sh=%s abs=%.6f",
                    _cw.dtype if _cw is not None else None, list(_cw.shape) if _cw is not None else None,
                    _cw.float().abs().max().item() if _cw is not None else -1,
                    _cs.dtype if _cs is not None else None, list(_cs.shape) if _cs is not None else None,
                    _cs.float().abs().max().item() if _cs is not None else -1,
                )
                break""",
    label="PRE_MLA_PROCESS",
)
results.append(("layerwise:mla_process", r))

# ============================================================
# 3. quant_utils.py — log identity-matrix dequant output
# ============================================================
r = safe_patch(
    FILES["quant"],
    old='    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)\n    return dequant_weights.T',
    new="""    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)
    import logging as _logging_mod
    _logging_mod.getLogger("vllm.worker").info(
        "[MLA-DIAG] dequant_identity out_sh=%s nan=%s abs=%.6f first3=%s",
        list(dequant_weights.shape), dequant_weights.isnan().any().item(),
        dequant_weights.abs().max().item(), dequant_weights.flatten()[:3].tolist(),
    )
    return dequant_weights.T""",
    label="dequant_identity",
)
results.append(("quant:dequant", r))

# ============================================================
# 4. mla_attention.py — log W_UK/W_UV after split
# ============================================================
r = safe_patch(
    FILES["mla"],
    old="""        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )""",
    new="""        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        import logging as _logging_mod
        _logging_mod.getLogger("vllm.worker").info(
            "[MLA-DIAG] MLA_SPLIT kv_b sh=%s abs=%.6f nan=%s | W_UK abs=%.6f | W_UV abs=%.6f",
            list(kv_b_proj_weight.shape), kv_b_proj_weight.abs().max().item(),
            kv_b_proj_weight.isnan().any().item(),
            W_UK.abs().max().item(), W_UV.abs().max().item(),
        )""",
    label="MLA_SPLIT",
)
results.append(("mla:split", r))

# ============================================================
# 5. fp8.py — log before/after kernel process_weights
#    fp8.py uses init_logger, so use that logger
# ============================================================
r = safe_patch(
    FILES["fp8"],
    old="        self.fp8_linear.process_weights_after_loading(layer)",
    new="""        _ws_pre = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _ws_pre is not None:
            logger.info(
                "[MLA-DIAG] FP8_PRE_KERNEL scale dt=%s sh=%s abs=%.6f ptr=%s",
                _ws_pre.dtype, list(_ws_pre.shape),
                _ws_pre.float().abs().max().item(), _ws_pre.data_ptr(),
            )
        self.fp8_linear.process_weights_after_loading(layer)
        _ws_post = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _ws_post is not None:
            logger.info(
                "[MLA-DIAG] FP8_POST_KERNEL scale dt=%s sh=%s abs=%.6f ptr=%s same=%s",
                _ws_post.dtype, list(_ws_post.shape),
                _ws_post.float().abs().max().item(), _ws_post.data_ptr(),
                _ws_pre.data_ptr() == _ws_post.data_ptr() if _ws_pre is not None else "N/A",
            )""",
    label="FP8_PRE_KERNEL",
)
results.append(("fp8:kernel", r))

# Report
ok = sum(1 for _, r in results if r == "ok")
skip = sum(1 for _, r in results if r == "skip")
fail = sum(1 for _, r in results if r.startswith("FAIL"))
for name, r in results:
    if r.startswith("FAIL"):
        print(f"  {name}: {r}")
print(f"Patched {ok}, skipped {skip}, failed {fail}")
if fail > 0:
    sys.exit(1)
