"""
Patch vLLM gpu_worker.py to add 3-point weight snapshot logging.
Replaces the previous WU-DIAG patch.
Run inside each container: python3 /mnt/shared/.../patch_vllm_snapshot.py
"""

TARGET = "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"

with open(TARGET) as f:
    code = f.read()

# Remove old WU-DIAG patch if present
if "[WU-DIAG]" in code:
    # Revert the old patch by replacing the logging wrapper with original
    OLD_PATCH = """                    # Use layerwise reload pattern for checkpoint format weights
                    _wu_log_count = [0]
                    _wu_dtype_stats = {}
                    _orig_load_weights = model.load_weights
                    def _logging_load_weights(weights):
                        import logging
                        logger = logging.getLogger("vllm.worker")
                        for name, tensor in weights:
                            dt = str(tensor.dtype)
                            _wu_dtype_stats[dt] = _wu_dtype_stats.get(dt, 0) + 1
                            if _wu_log_count[0] < 20:
                                logger.info(
                                    f"[WU-DIAG] load name={name} dtype={tensor.dtype} "
                                    f"shape={list(tensor.shape)}"
                                )
                                _wu_log_count[0] += 1
                        _orig_load_weights(weights)
                        logger.info(f"[WU-DIAG] dtype_stats={_wu_dtype_stats}")
                    self.weight_transfer_engine.receive_weights(
                        typed_update_info,
                        load_weights=_logging_load_weights,
                    )"""
    ORIG = """                    # Use layerwise reload pattern for checkpoint format weights
                    self.weight_transfer_engine.receive_weights(
                        typed_update_info,
                        load_weights=model.load_weights,
                    )"""
    if OLD_PATCH in code:
        code = code.replace(OLD_PATCH, ORIG)
        print("Removed old WU-DIAG patch")

if "WEIGHT-SNAP" in code:
    print("Snapshot patch already present, reverting to re-apply fix")
    # Read original file from backup or just revert by removing the snapshot function
    # Simplest: re-read and strip our additions
    import subprocess
    subprocess.run(["pip", "show", "vllm"], capture_output=True)
    # Reinstall gpu_worker.py from package
    result = subprocess.run(
        ["python3", "-c", "import vllm; import os; print(os.path.dirname(vllm.__file__))"],
        capture_output=True, text=True
    )
    # Can't easily revert, so just patch in-place by replacing the broken MLA section
    code = code.replace(
        '''            uk_absmax = w_uk.float().abs().max().item():.6f if w_uk is not None else "N/A"''',
        '''            uk_absmax = f"{w_uk.float().abs().max().item():.6f}" if uk_exists else "N/A"''',
    ) if "uk_absmax = w_uk" in code else code
    # If it has the old broken f-string, fix it
    if ".6f if w_uk" in code:
        code = code.replace(
            'f"absmax={w_uk.float().abs().max().item():.6f if w_uk is not None else \'N/A\'}"',
            'f"absmax={uk_absmax}"'
        )
    with open(TARGET, "w") as f:
        f.write(code)
    print("Fixed in-place")
    exit(0)

# Add the snapshot helper function after imports
IMPORT_MARKER = "import gc"
SNAPSHOT_FUNC = '''import gc


def _log_weight_snapshot(point, model):
    """Dump structural properties of target layers for A/C comparison."""
    import logging
    logger = logging.getLogger("vllm.worker")
    targets = [
        "layers.3.mlp.gate_proj.weight",
        "layers.3.mlp.gate_proj.weight_scale_inv",
        "layers.3.self_attn.kv_b_proj.weight",
        "layers.3.self_attn.kv_b_proj.weight_scale_inv",
        "layers.3.self_attn.kv_a_proj_with_mqa.weight",
        "layers.3.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
    ]
    for name, param in model.named_parameters():
        for t in targets:
            if name.endswith(t):
                p = param.data.float()
                logger.info(
                    f"[WEIGHT-SNAP-{point}] name={name} dtype={param.dtype} "
                    f"shape={list(param.shape)} has_nan={p.isnan().any().item()} "
                    f"absmax={p.abs().max().item():.6f} "
                    f"first5={param.data.flatten()[:5].tolist()}"
                )
                break
    # Check MLA derived matrices (W_UV, W_UK_T)
    for name, module in model.named_modules():
        if "layers.3." in name and hasattr(module, "W_UV"):
            w_uv = module.W_UV
            w_uk = getattr(module, "W_UK_T", None)
            uv_nan = w_uv.float().isnan().any().item()
            uv_absmax = w_uv.float().abs().max().item()
            uk_exists = w_uk is not None
            uk_shape = list(w_uk.shape) if uk_exists else "N/A"
            uk_nan = w_uk.float().isnan().any().item() if uk_exists else "N/A"
            uk_absmax = f"{w_uk.float().abs().max().item():.6f}" if uk_exists else "N/A"
            logger.info(
                f"[WEIGHT-SNAP-{point}-MLA] module={name} "
                f"W_UV exists=True shape={list(w_uv.shape)} "
                f"has_nan={uv_nan} absmax={uv_absmax:.6f} | "
                f"W_UK_T exists={uk_exists} shape={uk_shape} "
                f"has_nan={uk_nan} absmax={uk_absmax}"
            )
            break'''

if IMPORT_MARKER in code:
    code = code.replace(IMPORT_MARKER, SNAPSHOT_FUNC, 1)
else:
    print("ERROR: Could not find import marker")
    exit(1)

# Patch start_weight_update for Point A
OLD_START = "    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:"
NEW_START = """    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        if not hasattr(self, '_point_a_logged'):
            self._point_a_logged = True
            _log_weight_snapshot("A", self.model_runner.model)
"""

if OLD_START in code:
    code = code.replace(OLD_START, NEW_START, 1)
else:
    print("ERROR: Could not find start_weight_update")
    exit(1)

# Patch finish_weight_update for Point C
OLD_FINISH = "        self._weight_update_active = False\n        self._is_checkpoint_format = True\n\n    def shutdown(self) -> None:"
NEW_FINISH = """        _log_weight_snapshot("C", self.model_runner.model)
        self._weight_update_active = False
        self._is_checkpoint_format = True

    def shutdown(self) -> None:"""

if OLD_FINISH in code:
    code = code.replace(OLD_FINISH, NEW_FINISH, 1)
else:
    print("ERROR: Could not find finish_weight_update end")
    exit(1)

with open(TARGET, "w") as f:
    f.write(code)
print("Snapshot patch applied successfully")
