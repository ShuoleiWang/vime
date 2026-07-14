#!/bin/bash
# Convert GLM-5.2 bf16 HF checkpoint to torch_dist format.
# PP=4, EP=8 → world_size=32 (8 GB200 nodes × 4 GPUs).
#
# Usage: run inside each node's exp-aoshen container with NODE_RANK set.
#   NODE_RANK=0  bash scripts/convert-glm5.2-ckpt.sh  # rack1-02
#   NODE_RANK=1  bash scripts/convert-glm5.2-ckpt.sh  # rack1-03
#   ...

set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/glm5.2-744B-A40B.sh"

MODEL_ROOT="${MODEL_ROOT:-/mnt/lustre/aoshen/models}"
MASTER_ADDR="${MASTER_ADDR:-192.168.0.102}"
NODE_RANK="${NODE_RANK:-0}"

HF_CKPT="${MODEL_ROOT}/GLM-5.2"
SAVE_DIR="${MODEL_ROOT}/GLM-5.2_torch_dist"

if [ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" ]; then
  echo "Checkpoint already converted at ${SAVE_DIR}"
  exit 0
fi

PYTHONPATH="${PROJECT_ROOT}:/root/Megatron-LM/" \
torchrun \
  --nproc-per-node 4 \
  --nnodes 8 \
  --master-addr "${MASTER_ADDR}" \
  --master-port 23456 \
  --node-rank "${NODE_RANK}" \
  "${PROJECT_ROOT}/tools/convert_hf_to_torch_dist.py" \
  ${MODEL_ARGS[@]} \
  --hf-checkpoint "${HF_CKPT}" \
  --save "${SAVE_DIR}" \
  --pipeline-model-parallel-size 2 \
  --tensor-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --expert-model-parallel-size 16 \
  --allgather-cp
