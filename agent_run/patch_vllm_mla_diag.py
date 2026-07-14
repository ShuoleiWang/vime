"""
Patch vLLM to add diagnostic logging at every critical point in the MLA
weight reload lifecycle. Targets: layerwise.py, mla_attention.py, quant_utils.py.
"""
import sys

FILES = {
    "layerwise": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/reload/layerwise.py",
    "mla": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/mla_attention.py",
    "quant": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/quant_utils.py",
    "fp8": "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/fp8.py",
}

patched = 0

# ============================================================
# 1. layerwise.py: log _copy_and_restore_kernel_tensors detail
# ============================================================
with open(FILES["layerwise"]) as f:
    code = f.read()

if "[MLA-DIAG]" not in code:
    # Patch _copy_and_restore_kernel_tensors to log shape/dtype of old vs new for layer 3
    OLD = """def _copy_and_restore_kernel_tensors(layer, info):
    assert info.kernel_tensors is not None
    parameters, buffers = info.kernel_tensors
    for name, param in parameters.items():
        param.data.copy_(getattr(layer, name))"""

    NEW = """def _copy_and_restore_kernel_tensors(layer, info):
    assert info.kernel_tensors is not None
    parameters, buffers = info.kernel_tensors
    for name, param in parameters.items():
        new_val = getattr(layer, name)
        _cls = layer.__class__.__name__
        if "layers.3." in str(getattr(layer, '_mla_diag_path', '')) or (hasattr(param, 'shape') and 'scale' in name):
            import logging
            logging.getLogger("vllm.worker").info(
                f"[MLA-DIAG] _copy_kernel cls={_cls} name={name} "
                f"old_dtype={param.dtype} old_shape={list(param.shape)} "
                f"new_dtype={new_val.dtype} new_shape={list(new_val.shape)} "
                f"old_ptr={param.data_ptr()} new_ptr={new_val.data_ptr()} "
                f"match={param.shape == new_val.shape and param.dtype == new_val.dtype}"
            )
        param.data.copy_(new_val)"""

    if OLD in code:
        code = code.replace(OLD, NEW)
        patched += 1
    else:
        print(f"WARNING: _copy_and_restore target not found in layerwise.py")

    # Patch _finalize_attention_layer to log when MLA process_weights is called
    OLD2 = "    layer.process_weights_after_loading(model_config.dtype)"
    NEW2 = """    import logging
    _logger = logging.getLogger("vllm.worker")
    _layer_path = ""
    for n, m in layer._modules.items():
        if "kv_b_proj" in n:
            _w = getattr(m, "weight", None)
            _s = getattr(m, "weight_scale_inv", None)
            _layer_path = getattr(m, '_mla_diag_path', '')
            _logger.info(
                f"[MLA-DIAG] PRE_MLA_PROCESS layer={layer.__class__.__name__} "
                f"kv_b_proj.weight dtype={_w.dtype if _w is not None else 'N/A'} shape={list(_w.shape) if _w is not None else 'N/A'} "
                f"absmax={_w.float().abs().max().item():.6f if _w is not None else 'N/A'} "
                f"kv_b_proj.scale dtype={_s.dtype if _s is not None else 'N/A'} shape={list(_s.shape) if _s is not None else 'N/A'} "
                f"absmax={_s.float().abs().max().item():.6f if _s is not None else 'N/A'}"
            )
            break
    layer.process_weights_after_loading(model_config.dtype)
    for n, m in layer._modules.items():
        if "kv_b_proj" in n:
            _w = getattr(m, "weight", None)
            _s = getattr(m, "weight_scale_inv", None)
            _logger.info(
                f"[MLA-DIAG] POST_MLA_PROCESS layer={layer.__class__.__name__} "
                f"kv_b_proj.weight dtype={_w.dtype if _w is not None else 'N/A'} shape={list(_w.shape) if _w is not None else 'N/A'} "
                f"absmax={_w.float().abs().max().item():.6f if _w is not None else 'N/A'} "
                f"kv_b_proj.scale dtype={_s.dtype if _s is not None else 'N/A'} shape={list(_s.shape) if _s is not None else 'N/A'} "
                f"absmax={_s.float().abs().max().item():.6f if _s is not None else 'N/A'}"
            )
            break"""

    if OLD2 in code:
        code = code.replace(OLD2, NEW2, 1)  # only first occurrence
        patched += 1
    else:
        print(f"WARNING: process_weights_after_loading target not found in layerwise.py")

    # Patch _finalize_attention_layer entry to log whether it was called
    OLD3 = """def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    if info.load_numel > 0 and info.kernel_tensors is not None:"""
    NEW3 = """def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    import logging
    logging.getLogger("vllm.worker").info(
        f"[MLA-DIAG] _finalize_attention cls={layer.__class__.__name__} "
        f"load_numel={info.load_numel} load_numel_total={info.load_numel_total} "
        f"has_kernel_tensors={info.kernel_tensors is not None} "
        f"n_loaded_weights={len(info.loaded_weights)}"
    )
    if info.load_numel > 0 and info.kernel_tensors is not None:"""

    if OLD3 in code:
        code = code.replace(OLD3, NEW3)
        patched += 1
    else:
        print(f"WARNING: _finalize_attention_layer target not found")

    with open(FILES["layerwise"], "w") as f:
        f.write(code)

# ============================================================
# 2. quant_utils.py: log get_and_maybe_dequant_weights output
# ============================================================
with open(FILES["quant"]) as f:
    code = f.read()

if "[MLA-DIAG]" not in code:
    OLD_Q = '    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)\n    return dequant_weights.T'
    NEW_Q = """    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)
    import logging
    _logger = logging.getLogger("vllm.worker")
    _logger.info(
        f"[MLA-DIAG] get_dequant_weights(identity) cls={layer.__class__.__name__} "
        f"eye_shape={list(eye.shape)} out_shape={list(dequant_weights.shape)} "
        f"has_nan={dequant_weights.isnan().any().item()} "
        f"absmax={dequant_weights.abs().max().item():.6f} "
        f"first5={dequant_weights.flatten()[:5].tolist()}"
    )
    return dequant_weights.T"""

    if OLD_Q in code:
        code = code.replace(OLD_Q, NEW_Q)
        patched += 1
    else:
        print(f"WARNING: get_and_maybe_dequant target not found in quant_utils.py")

    with open(FILES["quant"], "w") as f:
        f.write(code)

# ============================================================
# 3. mla_attention.py: log W_UV/W_UK_T after computation
# ============================================================
with open(FILES["mla"]) as f:
    code = f.read()

if "[MLA-DIAG]" not in code:
    # Find the split that creates W_UK and W_UV
    OLD_M = """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )"""
    NEW_M = """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        import logging
        logging.getLogger("vllm.worker").info(
            f"[MLA-DIAG] MLA_SPLIT kv_b_proj_weight shape={list(kv_b_proj_weight.shape)} "
            f"has_nan={kv_b_proj_weight.isnan().any().item()} "
            f"absmax={kv_b_proj_weight.abs().max().item():.6f} "
            f"W_UK shape={list(W_UK.shape)} absmax={W_UK.abs().max().item():.6f} "
            f"W_UV shape={list(W_UV.shape)} absmax={W_UV.abs().max().item():.6f}"
        )"""

    if OLD_M in code:
        code = code.replace(OLD_M, NEW_M, 1)
        patched += 1
    else:
        print(f"WARNING: W_UK/W_UV split not found in mla_attention.py")

    with open(FILES["mla"], "w") as f:
        f.write(code)

# ============================================================
# 4. fp8.py: log Fp8LinearMethod.process_weights_after_loading
#    for block-quant layers in layer 3
# ============================================================
with open(FILES["fp8"]) as f:
    code = f.read()

if "[MLA-DIAG]" not in code:
    OLD_F = "        self.fp8_linear.process_weights_after_loading(layer)"
    NEW_F = """        import logging
        _fp8_logger = logging.getLogger("vllm.worker")
        _ws = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        _w = getattr(layer, "weight", None)
        if _ws is not None:
            _fp8_logger.info(
                f"[MLA-DIAG] FP8_PRE_KERNEL_PROCESS weight dtype={_w.dtype if _w is not None else 'N/A'} "
                f"shape={list(_w.shape) if _w is not None else 'N/A'} "
                f"scale dtype={_ws.dtype} shape={list(_ws.shape)} "
                f"absmax={_ws.float().abs().max().item():.6f}"
            )
        self.fp8_linear.process_weights_after_loading(layer)
        _ws2 = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _ws2 is not None:
            _fp8_logger.info(
                f"[MLA-DIAG] FP8_POST_KERNEL_PROCESS "
                f"scale dtype={_ws2.dtype} shape={list(_ws2.shape)} "
                f"absmax={_ws2.float().abs().max().item():.6f} "
                f"same_ptr={_ws.data_ptr() == _ws2.data_ptr() if _ws is not None else 'N/A'}"
            )"""

    if OLD_F in code:
        code = code.replace(OLD_F, NEW_F, 1)  # first occurrence only (block-quant path)
        patched += 1
    else:
        print(f"WARNING: fp8_linear.process_weights target not found")

    with open(FILES["fp8"], "w") as f:
        f.write(code)

print(f"Patched {patched} locations")
if patched < 4:
    print("WARNING: Some patches failed, check output above")
    sys.exit(1)
