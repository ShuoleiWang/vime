#!/bin/bash
# Convert GLM-5.2 BF16 HF → torch_dist on 4 nodes (16 GPUs).
# TP=2, PP=4, EP=2 with DSA-aware layer split (first=18, last=20).
#
# Megatron uses 1-indexed layers. Computing layers: 1,2,3,7,11,15,19,...,75
# PP=4 stage starts (1-idx): [1, 19, 39, 59] — all computing ✓
# Sizes: [18, 20, 20, 20]. EP=2 halves expert memory per GPU (~92GB vs 184GB).
#
# Usage (run on each node):
#   MASTER_ADDR=<head_ip> NODE_RANK=0 bash scripts/convert-glm5.2-torchdist-2node.sh
#   MASTER_ADDR=<head_ip> NODE_RANK=1 bash scripts/convert-glm5.2-torchdist-2node.sh
#   MASTER_ADDR=<head_ip> NODE_RANK=2 bash scripts/convert-glm5.2-torchdist-2node.sh
#   MASTER_ADDR=<head_ip> NODE_RANK=3 bash scripts/convert-glm5.2-torchdist-2node.sh

set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/glm5.2-744B-A40B.sh"

MODEL_ROOT="${MODEL_ROOT:-/mnt/shared/weights}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK (0 or 1)}"

HF_CKPT="${MODEL_ROOT}/GLM-5.2"
SAVE_DIR="${MODEL_ROOT}/GLM-5.2_torch_dist"

if [ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" ]; then
  echo "Checkpoint already converted at ${SAVE_DIR}"
  exit 0
fi

PYTHONPATH="${PROJECT_ROOT}:/root/Megatron-LM/" \
torchrun \
  --nproc-per-node 4 \
  --nnodes 4 \
  --master-addr "${MASTER_ADDR}" \
  --master-port 23456 \
  --node-rank "${NODE_RANK}" \
  "${PROJECT_ROOT}/tools/convert_hf_to_torch_dist.py" \
  ${MODEL_ARGS[@]} \
  --tensor-model-parallel-size 2 \
  --pipeline-model-parallel-size 4 \
  --decoder-first-pipeline-num-layers 18 \
  --decoder-last-pipeline-num-layers 20 \
  --expert-model-parallel-size 2 \
  --hf-checkpoint "${HF_CKPT}" \
  --save "${SAVE_DIR}" \
  --bf16
