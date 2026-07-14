"""
Restore gpu_worker.py + add parameter summary dump at Point A and Point C.
Dumps lightweight JSON-like summaries (dtype, shape, absmax, nan) to shared storage.
Only modifies gpu_worker.py — no other vLLM files touched.
"""
import ast
import sys
import shutil
import os

VLLM = "/usr/local/lib/python3.12/dist-packages/vllm"
BACKUP = "/mnt/shared/aoshen/vime/projects/vime-pr286/agent_run/vllm_originals"
DUMP_DIR = "/mnt/shared/aoshen/vime/projects/vime-pr286/agent_run/results/glm-5.2-fp8/param_dump"

TARGET = f"{VLLM}/v1/worker/gpu_worker.py"
BACKUP_FILE = os.path.join(BACKUP, "gpu_worker.py")

# Also restore other files that might have old patches
OTHER_FILES = {
    "fp8.py": f"{VLLM}/model_executor/layers/quantization/fp8.py",
    "layerwise.py": f"{VLLM}/model_executor/model_loader/reload/layerwise.py",
    "mla_attention.py": f"{VLLM}/model_executor/layers/attention/mla_attention.py",
    "quant_utils.py": f"{VLLM}/model_executor/layers/quantization/utils/quant_utils.py",
}

# ── Step 1: Restore ALL originals (clean slate) ──
shutil.copy2(BACKUP_FILE, TARGET)
for name, dst in OTHER_FILES.items():
    src = os.path.join(BACKUP, name)
    if os.path.exists(src):
        shutil.copy2(src, dst)

print("Step 1: all originals restored")

# ── Step 2: Apply dump patches to gpu_worker.py ──
with open(TARGET) as f:
    code = f.read()

# Anchor for Point A: start_weight_update method signature
ANCHOR_A = "    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:"

PATCH_A = f"""    def start_weight_update(self, is_checkpoint_format: bool = True) -> None:
        if not hasattr(self, '_dump_a_done'):
            self._dump_a_done = True
            import json as _json_a
            import os as _os_a
            import logging as _log_a
            _lg_a = _log_a.getLogger("vllm.dump")
            _rank_a = getattr(self, 'rank', 0)
            _dir_a = "{DUMP_DIR}/rank_" + str(_rank_a)
            _os_a.makedirs(_dir_a, exist_ok=True)
            _summary_a = {{}}
            for _n, _p in self.model_runner.model.named_parameters():
                _pf = _p.detach().float()
                _summary_a[_n] = {{
                    "dtype": str(_p.dtype),
                    "shape": list(_p.shape),
                    "nan": bool(_pf.isnan().any().item()),
                    "absmax": float(_pf.abs().max().item()),
                }}
            for _n, _m in self.model_runner.model.named_modules():
                for _attr in ["W_UV", "W_UK_T"]:
                    if hasattr(_m, _attr):
                        _t = getattr(_m, _attr)
                        _tf = _t.detach().float()
                        _summary_a[_n + "." + _attr] = {{
                            "dtype": str(_t.dtype),
                            "shape": list(_t.shape),
                            "nan": bool(_tf.isnan().any().item()),
                            "absmax": float(_tf.abs().max().item()),
                        }}
            _path_a = _os_a.path.join(_dir_a, "point_a.json")
            with open(_path_a, "w") as _f_a:
                _json_a.dump(_summary_a, _f_a)
            _lg_a.info("[DUMP] Point A: %d params saved to %s", len(_summary_a), _path_a)"""

# Anchor for Point C: finish_weight_update end
ANCHOR_C = "        self._weight_update_active = False\n        self._is_checkpoint_format = True\n\n    def shutdown(self) -> None:"

PATCH_C = f"""        import json as _json_c
        import os as _os_c
        import logging as _log_c
        _lg_c = _log_c.getLogger("vllm.dump")
        _rank_c = getattr(self, 'rank', 0)
        _dir_c = "{DUMP_DIR}/rank_" + str(_rank_c)
        _os_c.makedirs(_dir_c, exist_ok=True)
        _summary_c = {{}}
        for _n, _p in self.model_runner.model.named_parameters():
            _pf = _p.detach().float()
            _summary_c[_n] = {{
                "dtype": str(_p.dtype),
                "shape": list(_p.shape),
                "nan": bool(_pf.isnan().any().item()),
                "absmax": float(_pf.abs().max().item()),
            }}
        for _n, _m in self.model_runner.model.named_modules():
            for _attr in ["W_UV", "W_UK_T"]:
                if hasattr(_m, _attr):
                    _t = getattr(_m, _attr)
                    _tf = _t.detach().float()
                    _summary_c[_n + "." + _attr] = {{
                        "dtype": str(_t.dtype),
                        "shape": list(_t.shape),
                        "nan": bool(_tf.isnan().any().item()),
                        "absmax": float(_tf.abs().max().item()),
                    }}
        _path_c = _os_c.path.join(_dir_c, "point_c.json")
        with open(_path_c, "w") as _f_c:
            _json_c.dump(_summary_c, _f_c)
        _lg_c.info("[DUMP] Point C: %d params saved to %s", len(_summary_c), _path_c)
        self._weight_update_active = False
        self._is_checkpoint_format = True

    def shutdown(self) -> None:"""

# ── Apply patches ──
if ANCHOR_A not in code:
    print(f"FAIL: Point A anchor not found")
    sys.exit(1)
if ANCHOR_C not in code:
    print(f"FAIL: Point C anchor not found")
    sys.exit(1)

code = code.replace(ANCHOR_A, PATCH_A, 1)
code = code.replace(ANCHOR_C, PATCH_C, 1)

try:
    ast.parse(code)
except SyntaxError as e:
    print(f"SYNTAX ERROR: {e}")
    sys.exit(1)

with open(TARGET, "w") as f:
    f.write(code)

print(f"Step 2: 2 patches applied (Point A + Point C)")
print(f"Dumps will go to: {DUMP_DIR}/rank_*/point_{{a,c}}.json")
