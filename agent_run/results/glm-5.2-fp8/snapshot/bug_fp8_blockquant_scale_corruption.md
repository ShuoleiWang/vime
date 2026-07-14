# Bug Snapshot: FP8 Block-Quant Scale Corruption During update_weights

## Signature

| Field | Value |
|-------|-------|
| Component | vLLM `layerwise_reload` (weight update path) |
| Trigger | FP8 block-quant (`weight_block_size: [128, 128]`) + `update_weights(is_checkpoint_format=True)` |
| Expected | After update_weights, `weight_scale_inv` remains float32 with block-quant shape |
| Actual | `weight_scale_inv` becomes int32 with wrong shape; dequant produces garbage; output is garbled (resp_len=2) |
| Severity | Critical — FP8 block-quant models cannot train with online weight update |

## Reproduction

### Config
- Model: GLM-5.2 744B-A40B (MLA + MoE + DSA)
- HF checkpoint: `GLM-5.2-FP8` (`quantization_config.weight_block_size: [128, 128]`)
- Training: BF16 (no FP8 training); FP8 quantization only during update_weights
- Parallelism: TP=8, PP=4, EP=16, CP=2 (64 GPUs, 16 nodes)
- vLLM: `is_checkpoint_format=True` (default), `megatron_to_hf_mode=raw`

### Command
```bash
bash scripts/run-glm5.2-744B-A40B.sh
# --hf-checkpoint GLM-5.2-FP8
# --load GLM-5.2_torch_dist (BF16)
```

### Steps
1. vLLM loads FP8 checkpoint → inference works (correct output)
2. Megatron trains 1 step in BF16
3. `update_weights`: BF16 → online FP8 quantize (`quantize_params_fp8`) → IPC to vLLM
4. vLLM `finalize_layerwise_reload` → `process_weights_after_loading`
5. Next rollout: **garbled output** (resp_len=2, random tokens)

## Evidence (3-Point Weight Snapshot)

### Point A — After initial FP8 load (inference works)
```
[WEIGHT-SNAP-A] name=model.layers.3.self_attn.kv_b_proj.weight
  dtype=torch.float8_e4m3fn shape=[3584, 512] absmax=0.000000 first5=[0,0,0,0,0]
[WEIGHT-SNAP-A] name=model.layers.3.self_attn.kv_b_proj.weight_scale_inv
  dtype=torch.int32 shape=[3584, 1] absmax=0.000000 first5=[0,0,0,0,0]
[WEIGHT-SNAP-A-MLA] W_UV shape=[8, 512, 256] has_nan=False absmax=0.000000
                     W_UK_T shape=[8, 192, 512] has_nan=False absmax=0.000000
```
Note: All zeros because `process_weights_after_loading` absorbed weights into kernel tensors (CUDA graph compiled). The actual computation uses compiled kernel memory, not `named_parameters()`.

### Point B — Megatron online FP8 quantization output (sent to vLLM)
```
[WEIGHT-SNAP-B] name=model.layers.3.self_attn.kv_b_proj.weight
  dtype=torch.float8_e4m3fn shape=[28672, 512] absmax=448.000000 first5=[3.5, 0.9375, 1.75, 64.0, 18.0]
[WEIGHT-SNAP-B] name=model.layers.3.self_attn.kv_b_proj.weight_scale_inv
  dtype=torch.float32 shape=[224, 4] absmax=0.000488 first5=[0.000122, 0.000122, 0.000244, ...]
```
Valid FP8 weight + float32 block-quant scale. Shape [224, 4] = ceildiv(28672, 128) × ceildiv(512, 128).

### Point C — After finalize_layerwise_reload (inference broken)
```
[WEIGHT-SNAP-C] name=model.layers.3.self_attn.kv_b_proj.weight
  dtype=torch.float8_e4m3fn shape=[3584, 512] absmax=448.000000 first5=[52.0, -36.0, -3.0, 6.0, 72.0]
[WEIGHT-SNAP-C] name=model.layers.3.self_attn.kv_b_proj.weight_scale_inv
  dtype=torch.int32 shape=[3584, 1] absmax=1937011584.000000 first5=[1936946035, ...]  ← GARBAGE
[WEIGHT-SNAP-C-MLA] W_UV shape=[8, 512, 256] has_nan=False absmax=0.050781
                     W_UK_T shape=[8, 192, 512] has_nan=False absmax=0.140625
```

### Root Cause

`weight_scale_inv` after reload:
- **dtype**: `int32` (should be `float32`) — the reload path reused the initial load's kernel tensor placeholder which was int32
- **shape**: `[3584, 1]` (should be `[224, 4]` for block-quant) — per-tensor scale shape, not block-quant shape
- **values**: `1936946035` — int32 reinterpretation of the original float32 zeros, now containing the raw FP8 weight bytes

The `finalize_layerwise_reload` → `_place_kernel_tensors` copies the new scale into the old kernel tensor's memory. Since the old kernel tensor is int32 [3584, 1] (from initial load's absorbed state), the new float32 [224, 4] scale is **bit-cast** into int32 — producing garbage.

MLA's `process_weights_after_loading` then calls `get_and_maybe_dequant_weights(kv_b_proj)` which uses this garbage scale to dequantize → W_UV and W_UK_T are numerically wrong → attention output is garbage → model outputs random tokens.

## Additional Finding: Moonlight-16B-A3B

Moonlight-16B-A3B FP8 (also MLA + MoE, also block-quant [128, 128]) does NOT produce garbled output after update_weights. However:
- `train_rollout_logprob_abs_diff ≈ 1.7-1.8` (should be < 0.1)
- `loss = 0.0`, `grad_norm = 0.0` — training completely ineffective
- This suggests the scale corruption may affect logprob computation differently on smaller models

## Code Author

vLLM layerwise reload: `vllm/model_executor/model_loader/reload/layerwise.py`
- Check `git blame` on `_place_kernel_tensors` and `_finalize_attention_layer`

## Runtime State

| Component | Version |
|-----------|---------|
| vLLM | 0.24.0 |
| PyTorch | 2.11.0+cu130 |
| GPU | NVIDIA GB300 |
| Driver | 595.71.05 |

## Code State

- Repo: vime (PR #307 branch `pr-286`)
- Commit: 073452f3
- Dirty files: scripts/run-glm5.2-744B-A40B.sh, hf_weight_iterator_bridge.py, hf_weight_iterator_direct.py, vllm_rollout.py

## Files

| Artifact | Path |
|----------|------|
| FP8 snapshot log | `agent_run/results/glm-5.2-fp8/train-fp8-snap2-20260707-015618.log` |
| BF16 baseline log | `agent_run/results/glm-5.2/train-20260706-142212.log` |
| Previous diag logs | `agent_run/results/glm-5.2-fp8/train-fp8-diag4-20260707-004620.log` |
| Moonlight FP8 log | `moonlight.log` |
