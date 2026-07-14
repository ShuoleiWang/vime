"""Fix all MLA-DIAG patches: replace broken `import logging` with safe alternatives."""

FILES = [
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/fp8.py",
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/utils/quant_utils.py",
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/attention/mla_attention.py",
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/reload/layerwise.py",
]

fixed = 0
for path in FILES:
    with open(path) as f:
        code = f.read()
    orig = code

    # Fix 1: replace bare `import logging` inside functions with alias
    # that won't conflict with existing module-level `logging` variable
    code = code.replace(
        'import logging\n        _fp8_logger = logging.getLogger("vllm.worker")',
        'import logging as _lg\n        _fp8_logger = _lg.getLogger("vllm.worker")',
    )
    code = code.replace(
        'import logging\n        logging.getLogger("vllm.worker").info(',
        'import logging as _lg\n        _lg.getLogger("vllm.worker").info(',
    )
    code = code.replace(
        'import logging\n    logging.getLogger("vllm.worker").info(',
        'import logging as _lg\n    _lg.getLogger("vllm.worker").info(',
    )
    code = code.replace(
        'import logging\n    _logger = logging.getLogger("vllm.worker")',
        'import logging as _lg\n    _logger = _lg.getLogger("vllm.worker")',
    )

    if code != orig:
        with open(path, "w") as f:
            f.write(code)
        fixed += 1

# Now verify all patched files parse correctly
import ast
errors = []
for path in FILES:
    try:
        with open(path) as f:
            ast.parse(f.read())
    except SyntaxError as e:
        errors.append(f"{path}: {e}")

if errors:
    for e in errors:
        print(f"SYNTAX ERROR: {e}")
    exit(1)
else:
    print(f"Fixed {fixed} files, all parse OK")
