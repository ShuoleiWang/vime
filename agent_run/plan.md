# Solo Session: GLM-5.2 744B Reward + LogProb Fix

## Session Contract

**Goal**: Fix three issues with GLM-5.2 744B RL training:
1. Run GSM8K eval before training to verify model capability matches official benchmarks
2. Fix low raw_reward (0.015625) — determine correct rm-type, ensure first-step reward > Qwen3-30B
3. Fix high logprob_abs_diff (0.135) — enable triton moe_backend + R3, compare operators, try fp32 lm_head

**Mode**: Implementation

**Acceptance criteria**:
- GSM8K eval score within 5% of official GLM-5.2 benchmark
- raw_reward significantly higher than 0.015625 on first rollout step
- train_rollout_logprob_abs_diff < 0.1

**Repo**: `/mnt/shared/aoshen/vime/projects/vime-pr286` branch `pr-286`

**Mutable surface**:
- `scripts/run-glm5.2-744B-A40B.sh` (rm-type, eval config, moe-backend, r3 flags)
- `scripts/eval-glm5.2-gsm8k.sh` (new, eval-only script)
- `scripts/vllm_glm52_744B_A40B.yaml` (if needed)
- `agent_run/` (results, logs, events)

**Frozen surface**:
- Model weights (`GLM-5.2`, `GLM-5.2_torch_dist`)
- Data (`dapo-math-17k-hf/dapo-math-17k-flat.jsonl`)
- vime core code (rollout, training pipeline)
- Reward function implementations (`rm_hub/`)
- PP/TP/EP/CP configuration

**Timeout**: 90 min per training run
**Max iterations**: 6
**Stop conditions**: All 3 acceptance criteria met, or max iterations

## Findings

### Reward Root Cause Analysis
- GLM-5.2 DOES use `<think>...</think>` tags (confirmed from chat_template.jinja)
- `deepscaler` rm-type splits on `</think>` then extracts `\boxed{}` — should work
- 79 samples with reward=0, 1 with reward=1 out of 80 rollout samples
- raw_reward=0.015625 = 1/64 in global batch
- Response lengths 8000-30000 tokens — model IS generating but not getting correct answers
- DAPO-Math is competition-level difficulty — low accuracy may be expected for GLM-5.2 base

### LogProb Diff Root Cause
- Computed at `vime/backends/megatron_utils/loss.py:1075-1089`
- For MoE models, routing mismatch between Megatron and vLLM is primary cause
- R3 (`--use-rollout-routing-replay`) replays vLLM routing decisions in Megatron
- Blackwell requires `--vllm-moe-backend triton` for R3 to work (FlashInfer bypasses capture hook)
- Known bug pattern: `knowledge/bug-patterns/r3-triton-moe-blackwell.md`

## Iteration Table

| Iter | Hypothesis | Status | Metric | Log |
|------|-----------|--------|--------|-----|
