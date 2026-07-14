"""
Patch vLLM's gpu_worker.py to add weight update debug logging.
Run inside each container: python3 /mnt/shared/.../patch_vllm_debug.py
"""
import re

TARGET = "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"

with open(TARGET) as f:
    code = f.read()

# Check if already patched
if "[WU-DIAG]" in code:
    print("Already patched, skipping")
    exit(0)

# Patch 1: In update_weights, after receive_weights call for checkpoint format,
# wrap model.load_weights to log what's being loaded
OLD = """                    # Use layerwise reload pattern for checkpoint format weights
                    self.weight_transfer_engine.receive_weights(
                        typed_update_info,
                        load_weights=model.load_weights,
                    )"""

NEW = """                    # Use layerwise reload pattern for checkpoint format weights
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

if OLD in code:
    code = code.replace(OLD, NEW)
    with open(TARGET, "w") as f:
        f.write(code)
    print("Patched successfully")
else:
    print("ERROR: Could not find patch target in gpu_worker.py")
    # Show context for debugging
    import subprocess
    subprocess.run(["grep", "-n", "layerwise reload", TARGET])
    exit(1)
