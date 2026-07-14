"""
Final MLA diagnostic patch. Writes complete replacement snippets.
Each patch is self-contained — no dependency on previous patches.
Tests every patched file by parsing AND importing before proceeding.
"""
import ast
import subprocess
import sys

def read(path):
    with open(path) as f:
        return f.read()

def write(path, code):
    with open(path, "w") as f:
        f.write(code)

def verify_syntax(code, label):
    try:
        ast.parse(code)
    except SyntaxError as e:
        print(f"SYNTAX ERROR in {label}: {e}")
        return False
    return True

def verify_import(module, label):
    r = subprocess.run(
        ["python3", "-c", f"import {module}"],
        capture_output=True, text=True, timeout=30,
    )
    if r.returncode != 0:
        print(f"IMPORT ERROR in {label}: {r.stderr[-200:]}")
        return False
    return True

# ============================================================
# Strategy: use each file's EXISTING logger, not import new ones.
# - layerwise.py: has `logger = init_logger(__name__)` at top
# - fp8.py: has `logger = init_logger(__name__)` at top
# - quant_utils.py: NO logger — we add one at top
# - mla_attention.py: has `logger = init_logger(__name__)` at top
# ============================================================

patches = []
all_ok = True

# --- 1. layerwise.py ---
PATH_LW = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/reload/layerwise.py"
code = read(PATH_LW)

# Remove ALL old MLA-DIAG patches first
if "[MLA-DIAG]" in code:
    # We need to revert. Simplest: pip show vllm and get original, but we can't.
    # Instead, remove lines containing MLA-DIAG (they were inserted, not replacements)
    lines = code.split("\n")
    clean = []
    skip_block = False
    for line in lines:
        if "MLA-DIAG" in line:
            continue
        if "_mla_diag_path" in line:
            continue
        if "_has_kv" in line and "False" in line:
            continue
        if "_cn, _cm" in line and "kv_b_proj" in line:
            continue
        if "_cw = getattr" in line and "weight" in line and "_cm" in line:
            continue
        if "_cs = getattr" in line and "weight_scale_inv" in line:
            continue
        if "logger.info(" in line and "PRE_MLA" in line:
            continue
        if "logger.info(" in line and "POST_MLA" in line:
            continue
        if "logger.info(" in line and "_finalize_attention" in line:
            continue
        if "_cls = layer.__class__" in line:
            continue
        if "_lg" in line:
            continue
        clean.append(line)
    code = "\n".join(clean)

# Now apply clean patches using the file's existing `logger`
# Patch 1a: _finalize_attention_layer entry
if "def _finalize_attention_layer(" in code and "[MLA-DIAG]" not in code:
    code = code.replace(
        """def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    if info.load_numel > 0 and info.kernel_tensors is not None:""",
        """def _finalize_attention_layer(
    layer: torch.nn.Module, info: LayerReloadingInfo, model_config: ModelConfig
) -> None:
    logger.info("[MLA-DIAG] finalize_attn cls=%s numel=%s total=%s kt=%s n_lw=%s",
                layer.__class__.__name__, info.load_numel, info.load_numel_total,
                info.kernel_tensors is not None, len(info.loaded_weights))
    if info.load_numel > 0 and info.kernel_tensors is not None:""",
    )

# Patch 1b: before/after layer.process_weights_after_loading
if "    layer.process_weights_after_loading(model_config.dtype)" in code:
    code = code.replace(
        "    layer.process_weights_after_loading(model_config.dtype)",
        """    for _n, _m in layer._modules.items():
        if "kv_b_proj" in _n:
            _w, _s = getattr(_m, "weight", None), getattr(_m, "weight_scale_inv", None)
            logger.info("[MLA-DIAG] PRE_MLA w_dt=%s w_sh=%s w_abs=%.4f s_dt=%s s_sh=%s s_abs=%.4f",
                        _w.dtype if _w is not None else "-", list(_w.shape) if _w is not None else "-",
                        _w.float().abs().max().item() if _w is not None else -1,
                        _s.dtype if _s is not None else "-", list(_s.shape) if _s is not None else "-",
                        _s.float().abs().max().item() if _s is not None else -1)
            break
    layer.process_weights_after_loading(model_config.dtype)
    for _n, _m in layer._modules.items():
        if "kv_b_proj" in _n:
            _w, _s = getattr(_m, "weight", None), getattr(_m, "weight_scale_inv", None)
            logger.info("[MLA-DIAG] POST_MLA w_dt=%s w_sh=%s w_abs=%.4f s_dt=%s s_sh=%s s_abs=%.4f",
                        _w.dtype if _w is not None else "-", list(_w.shape) if _w is not None else "-",
                        _w.float().abs().max().item() if _w is not None else -1,
                        _s.dtype if _s is not None else "-", list(_s.shape) if _s is not None else "-",
                        _s.float().abs().max().item() if _s is not None else -1)
            break""",
        1  # only first occurrence
    )

if verify_syntax(code, "layerwise"):
    write(PATH_LW, code)
    patches.append(("layerwise", True))
else:
    all_ok = False
    patches.append(("layerwise", False))

# --- 2. fp8.py ---
PATH_FP8 = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/fp8.py"
code = read(PATH_FP8)

# Remove old patches
lines = code.split("\n")
clean = [l for l in lines if "MLA-DIAG" not in l and "_fp8_logger" not in l and "_ws_pre" not in l and "_ws_post" not in l and "_ws2" not in l and "_lg" not in l]
code = "\n".join(clean)

# Add clean patch — fp8.py has `logger` at module level
if "        self.fp8_linear.process_weights_after_loading(layer)" in code:
    code = code.replace(
        "        self.fp8_linear.process_weights_after_loading(layer)",
        """        _s0 = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _s0 is not None:
            logger.info("[MLA-DIAG] FP8_PRE s_dt=%s s_sh=%s s_abs=%.4f", _s0.dtype, list(_s0.shape), _s0.float().abs().max().item())
        self.fp8_linear.process_weights_after_loading(layer)
        _s1 = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
        if _s1 is not None:
            logger.info("[MLA-DIAG] FP8_POST s_dt=%s s_sh=%s s_abs=%.4f same_ptr=%s", _s1.dtype, list(_s1.shape), _s1.float().abs().max().item(), _s0.data_ptr() == _s1.data_ptr() if _s0 is not None else "-")""",
        1
    )

if verify_syntax(code, "fp8"):
    write(PATH_FP8, code)
    patches.append(("fp8", True))
else:
    all_ok = False
    patches.append(("fp8", False))

# --- 3. quant_utils.py ---
PATH_QU = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/quant_utils.py"
code = read(PATH_QU)

# Remove old patches
lines = code.split("\n")
clean = [l for l in lines if "MLA-DIAG" not in l and "get_dequant_weights" not in l or "def get_and_maybe_dequant" in l]
code = "\n".join(clean)

# quant_utils.py doesn't have a logger, add one after imports if not present
if "init_logger" not in code:
    code = code.replace(
        "def get_and_maybe_dequant_weights(",
        """import logging as _qu_logging
_qu_logger = _qu_logging.getLogger("vllm.quant_utils")

def get_and_maybe_dequant_weights(""",
        1
    )
    _logger_name = "_qu_logger"
else:
    _logger_name = "logger"

# Add log at identity matrix dequant
if "    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)\n    return dequant_weights.T" in code:
    code = code.replace(
        "    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)\n    return dequant_weights.T",
        f"""    dequant_weights = layer.quant_method.apply(layer, eye, bias=None).to(out_dtype)
    {_logger_name}.info("[MLA-DIAG] dequant_id out=%s nan=%s abs=%.4f", list(dequant_weights.shape), dequant_weights.isnan().any().item(), dequant_weights.abs().max().item())
    return dequant_weights.T""",
    )

if verify_syntax(code, "quant_utils"):
    write(PATH_QU, code)
    patches.append(("quant_utils", True))
else:
    all_ok = False
    patches.append(("quant_utils", False))

# --- 4. mla_attention.py ---
PATH_MLA = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/mla_attention.py"
code = read(PATH_MLA)

# Remove old patches
lines = code.split("\n")
clean = [l for l in lines if "MLA-DIAG" not in l and "_lg" not in l and "_logging_mod" not in l]
code = "\n".join(clean)

# mla_attention.py has `logger` at module level
if """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )""" in code:
    code = code.replace(
        """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )""",
        """        W_UK, W_UV = kv_b_proj_weight.split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        )
        logger.info("[MLA-DIAG] SPLIT kv_b=%s nan=%s abs=%.4f UK=%.4f UV=%.4f",
                    list(kv_b_proj_weight.shape), kv_b_proj_weight.isnan().any().item(),
                    kv_b_proj_weight.abs().max().item(), W_UK.abs().max().item(), W_UV.abs().max().item())""",
        1
    )

if verify_syntax(code, "mla_attention"):
    write(PATH_MLA, code)
    patches.append(("mla_attention", True))
else:
    all_ok = False
    patches.append(("mla_attention", False))

# --- Final verification: import all modules ---
if all_ok:
    for mod, label in [
        ("vllm.model_executor.model_loader.reload.layerwise", "layerwise"),
        ("vllm.model_executor.layers.quantization.fp8", "fp8"),
        ("vllm.model_executor.layers.quantization.utils.quant_utils", "quant_utils"),
        ("vllm.model_executor.layers.attention.mla_attention", "mla_attention"),
    ]:
        if not verify_import(mod, label):
            all_ok = False

# Report
for name, ok in patches:
    print(f"  {name}: {'OK' if ok else 'FAIL'}")
if all_ok:
    print(f"All {len(patches)} patches applied and verified")
else:
    print("ERRORS detected — see above")
    sys.exit(1)
