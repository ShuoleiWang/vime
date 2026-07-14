#!/bin/bash
# Colocated FP8 training: bf16 megatron + fp8 HF checkpoint.
# Megatron trains bf16; at weight sync, quantizer_fp8.py converts to fp8+scales → vLLM.
# Based on run-qwen3-30B-A3B-colocate.TEMPLATE.sh with fp8-specific changes.
set -euo pipefail

pkill -9 -f "[v]llm serve" 2>/dev/null || true
pkill -9 -f "VLLM::" 2>/dev/null || true
sleep 3
ray stop --force 2>/dev/null || true
pkill -9 ray 2>/dev/null || true
sleep 3
pkill -9 ray 2>/dev/null || true
pkill -9 redis 2>/dev/null || true

set -ex

export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

source "${SCRIPT_DIR}/models/qwen3-30B-A3B.sh"

RUN_STEPS="${RUN_STEPS:-10}"
WANDB_PROJECT="${WANDB_PROJECT:-vime-ab-30b-h200}"
WANDB_GROUP="${WANDB_GROUP:-fp8-colocate-$(date -u +%Y%m%d_%H%M%S)}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "${NVLINK_COUNT}" -gt 0 ]; then HAS_NVLINK=1; else HAS_NVLINK=0; fi
echo "HAS_NVLINK: ${HAS_NVLINK}"

CKPT_ARGS=(
   # FP8 HF checkpoint: tells vLLM engine to load fp8 weights;
   # quantization_config from this config.json triggers quantizer_fp8.py at weight-sync time.
   --hf-checkpoint /root/models/Qwen3-30B-A3B-FP8
   # bf16 torch_dist: megatron trains in bf16; weights quantized to fp8 dynamically at sync.
   --ref-load /root/models/Qwen3-30B-A3B_torch_dist
   --load /root/models/Qwen3-30B-A3B_torch_dist
   --save /root/localckpt/ckpt-fp8
   --save-interval 10
)

ROLLOUT_ARGS=(
   --prompt-data /root/datasets/dapo-math-17k/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rollout-seed 42
   --rm-type deepscaler
   --num-rollout "${RUN_STEPS}"
   --rollout-batch-size 32
   --n-samples-per-prompt 8
   --rollout-max-response-len 8192
   --rollout-temperature 1
   --global-batch-size 256
   --balance-data
)

PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 2
   --expert-model-parallel-size 8
   --expert-tensor-parallel-size 1
   --recompute-granularity selective
   --recompute-modules moe
   --use-dynamic-batch-size
   --max-tokens-per-gpu 49152
   # FP8 megatron training via TransformerEngine
   --transformer-impl transformer_engine
   --fp8-format e4m3
   --fp8-recipe blockwise
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   --use-wandb
   --wandb-project "${WANDB_PROJECT}"
   --wandb-group "${WANDB_GROUP}"
   --wandb-dir /root/runs/wandb
)

VLLM_ARGS=(
   --rollout-num-gpus 8
   --rollout-num-gpus-per-engine 2
   --vllm-gpu-memory-utilization 0.8
   --vllm-data-parallel-size 1
   --vllm-server-concurrency 128
   --vllm-router-policy consistent_hash
   --vllm-moe-backend triton
   # Note: no deepep_high_throughput for fp8 (use standard alltoall)
)

MISC_ARGS=(
   --actor-num-nodes 1
   --actor-num-gpus-per-node 8
   --colocate
   --bf16
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   # alltoall dispatcher (no deepep for fp8 run)
   --moe-token-dispatcher-type alltoall
   --train-memory-margin-bytes 2147483648
   # Required for H200: suppress pow2 scale enforcement in TE fp8 block scaling
   --train-env-vars '{"NVTE_FP8_BLOCK_SCALING_FP32_SCALES":"0"}'
)

ray start \
   --head \
   --node-ip-address "${MASTER_ADDR}" \
   --num-gpus 8 \
   --disable-usage-stats \
   --dashboard-host=0.0.0.0 \
   --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/root/Megatron-LM/\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"0\",
    \"no_proxy\": \"127.0.0.1,${MASTER_ADDR}\",
    \"MASTER_ADDR\": \"${MASTER_ADDR}\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${VLLM_ARGS[@]}" \
   "${MISC_ARGS[@]}"
