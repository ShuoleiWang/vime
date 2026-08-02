# Delta Weight Sync

VIME currently provides a direct delta-weight-update (DWU) MVP for a
non-colocated Megatron trainer and VIME-launched vLLM rollout engines. The
trainer exports canonical Hugging Face/checkpoint-coordinate tensors, keeps a
committed CPU snapshot, and sends:

- a dense BF16 seed for version 1; then
- absolute BF16 values plus flattened `int32` checkpoint indices for elements
  whose bit patterns changed after a committed optimizer step.

The vLLM worker applies those patches through the model's native
`load_weights()` mapping. Consequently, VIME does not need to know vLLM's
runtime QKV/gate-up packing or tensor-parallel parameter names.

```text
Megatron TP/DP weights
        -> canonical HF export
        -> dense seed or absolute sparse checkpoint patches
        -> NCCL
        -> vLLM CheckpointWeightPatch
        -> native model.load_weights()
```

## Exact vLLM dependency

Direct DWU requires
[vLLM PR #50723](https://github.com/vllm-project/vllm/pull/50723), exactly:

```text
fd07acd5b596c11f949fa71b5f0ee926b9e6bf17
```

That revision supplies `CheckpointWeightPatch` and
`load_checkpoint_weight_patches()`. The Qwen3-32B example checks
`VLLM_SRC_DIR` against this commit before starting; merely installing a vLLM
release without this change is insufficient.

## Qwen3-32B: one node, eight GPUs

`run-qwen3-32B-direct-dwu.sh` uses this fixed placement:

| Workload | GPUs | Parallelism |
| --- | ---: | --- |
| Megatron actor | 6 | TP=2, PP=1, CP=1, DP=3 |
| VIME-launched vLLM rollout | 2 | TP=2, PP=1, DP=1 |

It is non-colocated, uses BF16 weights and direct NCCL delta sync, and does not
set `--rollout-external`. VIME therefore starts and owns the vLLM process.

Prepare the HF model and its converted Megatron `torch_dist` checkpoint, then
run from a clean eight-GPU node:

```bash
MODEL_DIR=/models/Qwen3-32B \
TRAIN_CKPT_DIR=/checkpoints/Qwen3-32B_torch_dist \
ACTOR_CKPT_DIR=/checkpoints/Qwen3-32B_vime \
DATA_PATH=/datasets/dapo-math-17k.jsonl \
MEGATRON_LM_DIR=/workspace/Megatron-LM \
VLLM_SRC_DIR=/workspace/vllm \
bash examples/delta_weight_sync/run-qwen3-32B-direct-dwu.sh
```

The script starts a local Ray head by default but never runs `ray stop`,
`pkill`, or another broad cleanup command. For an existing Ray cluster, use:

```bash
START_RAY=0 \
RAY_DASHBOARD_ADDRESS=http://127.0.0.1:8265 \
bash examples/delta_weight_sync/run-qwen3-32B-direct-dwu.sh
```

Rollout counts, context lengths, GPU memory utilization, and the weight bucket
size also have environment-variable overrides in the script. Additional CLI
arguments may be appended after the script name.

## Current MVP boundary

The direct path currently requires:

- `--train-backend megatron`;
- non-colocated, VIME-launched rollout engines;
- BF16, unquantized weights;
- Megatron PP=1 and VPP=1;
- vLLM PP=1 and DP=1;
- no rollout offload, speculative decoding, MTP draft update, fault-tolerant
  worker replacement, or fully-async rollout; and
- version 0 startup followed by a mandatory dense seed.

The source currently performs a full canonical-HF export and keeps the
committed weights in CPU memory. Steady-state network traffic is sparse, but
source traversal and snapshot memory are not yet sparse or sharded.

Delta over disk is only a reserved interface. The current argument validator
rejects:

```bash
--update-weight-mode delta --update-weight-transport disk
```

with `NotImplementedError`. The existing GLM disk script is retained as
historical interface material; it is not a runnable path for the current MVP.

## H20 acceptance evidence

This example alone is not H20 acceptance. At the current evidence boundary,
Qwen3-32B standalone vLLM TP=2 loading/generation has passed, while the combined
Qwen3-32B VIME direct-DWU run still requires an end-to-end acceptance log.

Retain the full Ray job log and both repository SHAs. A successful acceptance
must contain all of the following:

1. Version 1 logs `dense_seed=True` with `changed == total`.
2. After a real optimizer step, version 2 or later logs
   `dense_seed=False`, `0 < changed < total`, and a smaller `wire_bytes` than
   the dense seed.
3. Training reports a finite, nonzero `train/grad_norm`.
4. Rollout generation succeeds after the sparse commit and no worker reports a
   base-version, sequence, final-manifest, or failed-session error.

The updater exports these step metrics after a committed update:

```text
weight_sync/is_dense_seed
weight_sync/total_elements
weight_sync/changed_elements
weight_sync/delta_density
weight_sync/wire_bytes
weight_sync/seconds
```

Its summary line has this form:

```text
Direct DWU committed version=<N> dense_seed=<bool> changed=<M>/<T> \
density=<ratio> wire_bytes=<bytes> seconds=<seconds>
```

Do not treat process launch, a dense seed alone, static tests, or the earlier
Qwen3-4B prototype logs as Qwen3-32B direct-DWU acceptance.
