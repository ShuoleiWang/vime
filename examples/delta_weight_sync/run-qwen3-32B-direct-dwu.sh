#!/usr/bin/env bash
# Qwen3-32B direct delta-weight-update MVP on one 8-GPU node.
#
# Ray resource split (Ray chooses the physical device ordinals):
#   - 6 GPUs: Megatron actors, TP=2 / PP=1 / CP=1 / DP=3
#   - 2 GPUs: one VIME-launched vLLM engine, TP=2 / PP=1 / DP=1
#
# This script intentionally does not stop Ray or kill existing processes. Set
# START_RAY=0 when submitting to an already-running local Ray cluster.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
VIME_ROOT="$(cd -- "${SCRIPT_DIR}/../.." >/dev/null 2>&1 && pwd)"

MODEL_DIR=${MODEL_DIR:-/root/Qwen3-32B}
TRAIN_CKPT_DIR=${TRAIN_CKPT_DIR:-/root/Qwen3-32B_torch_dist}
ACTOR_CKPT_DIR=${ACTOR_CKPT_DIR:-/root/Qwen3-32B_vime}
DATA_PATH=${DATA_PATH:-/root/datasets/dapo-math-17k/dapo-math-17k.jsonl}
MEGATRON_LM_DIR=${MEGATRON_LM_DIR:-/root/Megatron-LM}
VLLM_SRC_DIR=${VLLM_SRC_DIR:-/root/vllm}

MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}
RAY_DASHBOARD_ADDRESS=${RAY_DASHBOARD_ADDRESS:-http://${MASTER_ADDR}:${RAY_DASHBOARD_PORT}}
START_RAY=${START_RAY:-1}

NUM_ROLLOUT=${NUM_ROLLOUT:-3}
ROLLOUT_BATCH_SIZE=${ROLLOUT_BATCH_SIZE:-3}
SAMPLES_PER_PROMPT=${SAMPLES_PER_PROMPT:-4}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))}
MAX_CONTEXT_LEN=${MAX_CONTEXT_LEN:-2048}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-256}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-2048}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.70}
UPDATE_WEIGHT_BUFFER_SIZE=${UPDATE_WEIGHT_BUFFER_SIZE:-536870912}

EXPECTED_VLLM_COMMIT=fd07acd5b596c11f949fa71b5f0ee926b9e6bf17
if ! git -C "${VLLM_SRC_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
   echo "VLLM_SRC_DIR must point to the vLLM PR #50723 source checkout: ${VLLM_SRC_DIR}" >&2
   exit 2
fi
ACTUAL_VLLM_COMMIT="$(git -C "${VLLM_SRC_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_VLLM_COMMIT}" != "${EXPECTED_VLLM_COMMIT}" ]]; then
   echo "VIME direct DWU requires vLLM PR #50723 at ${EXPECTED_VLLM_COMMIT}." >&2
   echo "VLLM_SRC_DIR currently points to ${ACTUAL_VLLM_COMMIT}." >&2
   exit 2
fi

for REQUIRED_PATH in "${MODEL_DIR}" "${TRAIN_CKPT_DIR}" "${DATA_PATH}" "${MEGATRON_LM_DIR}"; do
   if [[ ! -e "${REQUIRED_PATH}" ]]; then
      echo "Required path does not exist: ${REQUIRED_PATH}" >&2
      exit 2
   fi
done

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

source "${VIME_ROOT}/scripts/models/qwen3-32B.sh"

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_DIR}"
   --ref-load "${TRAIN_CKPT_DIR}"
   --load "${ACTOR_CKPT_DIR}"
   --save "${ACTOR_CKPT_DIR}"
   --save-interval 20
)

ROLLOUT_ARGS=(
   --prompt-data "${DATA_PATH}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type deepscaler
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${SAMPLES_PER_PROMPT}"
   --rollout-max-context-len "${MAX_CONTEXT_LEN}"
   --rollout-max-response-len "${MAX_RESPONSE_LEN}"
   --rollout-temperature 1
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --balance-data
)

WEIGHT_SYNC_ARGS=(
   --update-weight-mode delta
   --update-weight-transport nccl
   --update-weight-buffer-size "${UPDATE_WEIGHT_BUFFER_SIZE}"
)

PARALLEL_ARGS=(
   --tensor-model-parallel-size 2
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1
   --sequence-parallel
)

TRAIN_ARGS=(
   --bf16
   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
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

GRPO_ARGS=(
   --advantage-estimator grpo
   --entropy-coef 0.0
   --eps-clip 0.2
   --eps-clip-high 0.28
)

VLLM_ARGS=(
   --rollout-num-gpus-per-engine 2
   --vllm-pipeline-parallel-size 1
   --vllm-data-parallel-size 1
   --vllm-max-model-len "${MAX_CONTEXT_LEN}"
   --vllm-gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --attention-softmax-in-fp32
   --attention-backend flash
)

if [[ "${START_RAY}" == "1" ]]; then
   ray start --head \
      --node-ip-address "${MASTER_ADDR}" \
      --num-gpus 8 \
      --disable-usage-stats \
      --dashboard-host 0.0.0.0 \
      --dashboard-port "${RAY_DASHBOARD_PORT}"
elif [[ "${START_RAY}" != "0" ]]; then
   echo "START_RAY must be 0 or 1; got ${START_RAY}" >&2
   exit 2
fi

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${VLLM_SRC_DIR}:${VIME_ROOT}:${MEGATRON_LM_DIR}\",
    \"PYTHONUNBUFFERED\": \"1\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${NCCL_NVLS_ENABLE:-0}\"
  }
}"

ray job submit \
   --address "${RAY_DASHBOARD_ADDRESS}" \
   --runtime-env-json "${RUNTIME_ENV_JSON}" \
   --working-dir "${VIME_ROOT}" \
   -- python3 train.py \
   --train-backend megatron \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 6 \
   --rollout-num-gpus 2 \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${WEIGHT_SYNC_ARGS[@]}" \
   "${PARALLEL_ARGS[@]}" \
   "${TRAIN_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${VLLM_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "$@"
