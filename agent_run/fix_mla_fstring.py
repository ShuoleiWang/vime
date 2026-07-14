"""Fix the broken MLA f-string in gpu_worker.py snapshot patch."""
TARGET = "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"

with open(TARGET) as f:
    code = f.read()

if ".6f if w_uk is not None" not in code:
    print("Already fixed or not patched")
    exit(0)

# Replace the entire MLA section
old_block = '''            w_uv = module.W_UV
            w_uk = getattr(module, "W_UK_T", None)
            logger.info(
                f"[WEIGHT-SNAP-{point}-MLA] module={name} "
                f"W_UV exists=True shape={list(w_uv.shape)} "
                f"has_nan={w_uv.float().isnan().any().item()} "
                f"absmax={w_uv.float().abs().max().item():.6f} | "
                f"W_UK_T exists={w_uk is not None} "
                f"shape={list(w_uk.shape) if w_uk is not None else 'N/A'} "
                f"has_nan={w_uk.float().isnan().any().item() if w_uk is not None else 'N/A'} "
                f"absmax={w_uk.float().abs().max().item():.6f if w_uk is not None else 'N/A'}"
            )'''

new_block = '''            w_uv = module.W_UV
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
            )'''

if old_block in code:
    code = code.replace(old_block, new_block)
    with open(TARGET, "w") as f:
        f.write(code)
    print("Fixed")
else:
    print("Block not found exactly, trying line-level fix")
    lines = code.split("\n")
    for i, line in enumerate(lines):
        if ".6f if w_uk is not None" in line:
            lines[i] = '                f"absmax=see_W_UK_T_above"'
    code = "\n".join(lines)
    with open(TARGET, "w") as f:
        f.write(code)
    print("Fixed (line-level)")
