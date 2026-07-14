# FP8 Block-Quant Weight Update Bug — Handoff

## 一句话

GLM-5.2 744B FP8 RL 训练中，`update_weights` 后推理乱码（resp_len=2，随机 token）。训练全程 BF16，FP8 仅在权重传输时做在线量化。

## 当前状态

**已完成：**
- BF16 全链路测试通过（正常输出）
- FP8 乱码 100% 复现
- 7 点 MLA 诊断 log 已跑完，数据已收集
- 3-Point Weight Snapshot（A/B/C）数据已收集
- 交叉框架分析（Miles/SGLang、TRT-LLM、vLLM 对比）
- Bug snapshot 文档：`agent_run/results/glm-5.2-fp8/snapshot/bug_fp8_blockquant_scale_corruption.md`

**待做：**
- [ ] **dump 参数离线对比**：patch 已写好（`agent_run/restore_and_dump.py`），需要在有空闲 GPU 的机器上跑一次，dump Point A / Point C 的参数摘要，找出具体哪个参数在 reload 后坏了
- [ ] 根据对比结果定位根因，写 fix
- [ ] 提交 upstream vLLM issue

## 关键发现

### 1. DeepGEMM scale 变换（已证实）

vLLM 初始加载 FP8 模型时，`process_weights_after_loading` 中的 DeepGEMM kernel 会把 scale：
- **dtype**: float32 → int32
- **shape**: [28, 4] → [3584, 1]
- **分配新 tensor**（`same_ptr=False`）

这是 GB300 硬件特有行为，DeepGEMM 把多个 float32 scale 值打包成 int32 元素。

### 2. layers.3 kv_b_proj 链路验证通过

通过 MLA 诊断 log 确认：
- dequant 输出在初始加载和 reload 后数值范围一致（abs 0.1~0.25），无 NaN
- W_UV/W_UK_T split 正常
- **这个参数的 reload 是正确的**

### 3. 问题在其他参数

既然 layers.3.kv_b_proj 没问题，乱码的根因在模型的其他 700+ 参数中。下一步需要 **全参数扫描**（dump Point A/C 摘要对比）来定位。

### 4. Miles 的做法（参考）

Miles（slime fork，用 SGLang）在 **Megatron 侧就做 scale 格式转换**：
```python
qweight, scale = quant_weight_ue8m0(weight, weight_block_size=weight_block_size)
scale = transform_scale_ue8m0(scale, mn=qweight.shape[-2])
```
发给 SGLang 的 scale 已经是正确格式，不依赖推理侧后处理。代码在 `miles/miles/backends/megatron_utils/megatron_to_hf/processors/quantizer_fp8.py`。

## 核心代码路径

### vLLM reload（问题所在）

```
update_weights API calls (per parameter shard)
  → _layerwise_process (layerwise.py:322)
    → weight_loader (load new weights)
    → process_weights_after_loading (FP8 DeepGEMM transform)
    → _copy_and_restore_kernel_tensors (copy into CUDA graph addresses)
  → _finalize_attention_layer (layerwise.py:280)
    → _place_kernel_tensors
    → layer.process_weights_after_loading (MLA dequant → W_UV/W_UK_T)
```

关键文件：
- `vllm/model_executor/model_loader/reload/layerwise.py` — reload 主逻辑
- `vllm/model_executor/layers/quantization/fp8.py` — FP8 process_weights_after_loading
- `vllm/model_executor/layers/quantization/utils/quant_utils.py` — identity matrix dequant
- `vllm/model_executor/layers/attention/mla_attention.py` — MLA weight absorption
- `vllm/model_executor/layers/quantization/utils/fp8_utils.py` — DeepGEMM scale 变换

### vime 侧（正常）

```
Megatron BF16 weights
  → convert_to_hf (name mapping)
  → quantize_params_fp8 (online FP8 quantize)
  → IPC transfer to vLLM
```

## 复现步骤

1. 用 `fp8-debug-glm52` 分支
2. 16 节点 GB300 集群（64 GPUs）
3. `bash scripts/run-glm5.2-744B-A40B.sh`
4. 等 update_weights 完成后的第一次 rollout → 乱码

## 下一步具体操作

1. 在有 16 台空闲 GPU 的机器上，部署 `agent_run/restore_and_dump.py` 到所有容器（`docker exec vime-fleet python3 /mnt/shared/.../restore_and_dump.py`）
2. 跑训练，等 Point A + Point C 的 JSON dump 出现在 `agent_run/results/glm-5.2-fp8/param_dump/rank_*/`
3. 离线对比：
   ```python
   import json
   a = json.load(open("point_a.json"))
   c = json.load(open("point_c.json"))
   for name in a:
       if name not in c: print(f"MISSING: {name}")
       elif c[name]["nan"]: print(f"NAN: {name}")
       elif a[name]["dtype"] != c[name]["dtype"]: print(f"DTYPE: {name}")
       elif a[name]["shape"] != c[name]["shape"]: print(f"SHAPE: {name}")
   ```
4. 找到坏的参数后，在 `_layerwise_process` 中针对该参数加断点/log 定位精确失败步骤

## 不要做的事情

- **不要直接在容器里改 vLLM 代码然后忘记测试** — 必须先 `ast.parse` + `import` 验证（见下方 SOP）
- **不要用 `code.replace(old, new, 1)` patch 时不数目标出现次数** — 同一个 method 里多次出现会导致 Python 作用域 `UnboundLocalError`。先 `grep -c '<target>' <file>` 数一下
- **不要 `import logging` 在有 `logger = init_logger(__name__)` 的 vLLM 文件里** — 用已有的 `logger` 或 `import logging as _alias`
- **不要假设 int32 ~1.9B 的 scale 值是"垃圾"** — 那是 DeepGEMM 的正常打包格式

## vLLM Patch SOP（精简版）

vLLM 代码在 `vime-fleet` Docker 容器内（`/usr/local/lib/python3.12/dist-packages/vllm/`）。部署流程：

1. **备份原始文件**（已有：`agent_run/vllm_originals/`）
2. **写 patch 脚本放共享存储**，脚本必须：先恢复原始文件 → 再打 patch → `ast.parse` 验证
3. **本地测试**：`docker exec vime-fleet python3 <script>` + `docker exec vime-fleet python3 -c "import <module>"`
4. **部署到所有节点**：`ssh trayXX "docker exec vime-fleet python3 /mnt/shared/.../script.py"`
5. **启动后 2 分钟内检查**：`grep "UnboundLocalError\|SyntaxError" <log>`

## Miles FP8 参考实现

Miles（slime fork，用 SGLang）的解决方案在 `miles/miles/backends/megatron_utils/megatron_to_hf/processors/quantizer_fp8.py`。
它在 Megatron 侧就把 scale 转成推理侧要求的格式（`quant_weight_ue8m0` + `transform_scale_ue8m0`），不依赖推理侧后处理。
clone 参考：`git clone --depth=1 https://github.com/radixark/miles.git`

## 文件索引

所有文件都已提交到 `fp8-debug-glm52` 分支：

| 路径 | 用途 |
|------|------|
| `HANDOFF.md` | 本文件 |
| `agent_run/restore_and_dump.py` | 参数 dump patch 脚本（Point A + C），下一步要用 |
| `agent_run/restore_and_patch.py` | MLA 诊断 log patch 脚本（已完成使命） |
| `agent_run/patch_mla_diag_clean.py` | 早期 MLA 诊断 patch（参考） |
| `agent_run/vllm_originals/` | vLLM 原始文件备份（fp8.py, gpu_worker.py, layerwise.py, mla_attention.py, quant_utils.py） |
| `agent_run/results/glm-5.2-fp8/snapshot/` | Bug snapshot 文档 + metadata |
| `scripts/run-glm5.2-744B-A40B.sh` | 训练启动脚本 |
| `scripts/vllm_glm52_744B_A40B.yaml` | vLLM 引擎配置 |
| `scripts/eval-glm5.2-gsm8k.yaml` | GSM8K eval 配置 |
| `scripts/convert-glm5.2-ckpt.sh` | checkpoint 转换 |
