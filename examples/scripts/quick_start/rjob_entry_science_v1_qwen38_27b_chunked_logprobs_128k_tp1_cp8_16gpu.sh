#!/usr/bin/env bash
# Experimental chunked LM-head logprobs: policy TP1/CP8, rollout TP8.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
SCI_RESEARCH_ROOT="${SCI_RESEARCH_ROOT:-$GPFS2_ROOT/scientific_reasoning_and_research}"

export MODEL_PATH="${MODEL_PATH:-$GPFS2_ROOT/yangqingyu/workspace/model/qwen38_27b_sft500_visual}"
export DATASET="${DATASET:-$SCI_RESEARCH_ROOT/yangqingyu/rft/molt_science_legacy/train.jsonl}"
export MAX_SAMPLES="${MAX_SAMPLES:-3000}"
export N_SAMPLES_PER_PROMPT=8 ROLLOUT_BATCH_SIZE=8 TRAIN_BATCH_SIZE=64
export ACTOR_GPUS_PER_NODE=8 VLLM_TP_SIZE=8 FSDP_EP_SIZE=1 FSDP_CP_SIZE=8 FSDP_TP_SIZE=1
# PyTorch TP styles require torch Linear; attention can still use TE.
export MOLT_LINEAR_BACKEND=torch
export MOLT_EXPERIMENTAL_LINEAR_LOGPROBS="${MOLT_EXPERIMENTAL_LINEAR_LOGPROBS:-1}"
# Reduce-scatter each microbatch to avoid retaining full dense gradients.
export MOLT_DEFER_GRAD_SYNC=0
export ROLLOUT_VLLM_GENERATE_BATCH_SIZE=8
export DYNAMIC_FILTERING_ENABLE=0 GROUP_LENGTH_PENALTY_ENABLE=0
export PARTIAL_ROLLOUT_ENABLE=1
export MAX_LEN=131072 MAX_NEW_TOKENS=131072
export MAX_IMAGES_PER_PROMPT=1 AGENT_EVAL_ENABLE_MODEL_IMAGE_INPUTS=1
export AGENT_CONTEXT_COMPACTION=0 AGENT_EVAL_FORCE_FINALIZE=0
export AGENT_CONTEXT_COMPACT_THRESHOLD_TOKENS=131072
export TRAIN_MAX_TOKENS_PER_GPU="${TRAIN_MAX_TOKENS_PER_GPU:-25000}"
export SCIENCE_AGENT_SANDBOX_RESOURCE="${SCIENCE_AGENT_SANDBOX_RESOURCE:-10.12.111.143/ailab-ai4sgi}"
export SCIENCE_AGENT_ROOT="${SCIENCE_AGENT_ROOT:-$GPFS2_ROOT/yangqingyu/workspace/harness/science-agent-sandbox}"
export AGENT_PATH="$REPO_ROOT/examples/python/agents/science_legacy_react_sandbox.py"
export TRAIN_SCRIPT="$SCRIPT_DIR/rl_science_vendor6000_sandbox_batch8x8_length_penalty_h200_8gpu_4plus4.sh"
export RJOB_NAME="${RJOB_NAME:-science-v1-qwen38-27b-geo-no-lenpen-128k-chunked-tp1-cp8-16gpu}"
export RUN_NAME="${RUN_NAME:-science_v1_qwen38_27b_geo_no_lenpen_128k_chunked_tp1_cp8_batch8x8_64conc_16gpu_8plus8_$(date +%Y%m%d_%H%M%S)}"

# Keep new run logs off the exhausted primary disk; checkpoint and TensorBoard
# writes can fall back to the other shared disk, then the personal disk.
export RUN_ROOT="${RUN_ROOT:-$SCI_RESEARCH_ROOT/yangqingyu/molt_runs/$RUN_NAME}"
export MOLT_CKPT_FALLBACK_ROOT="${MOLT_CKPT_FALLBACK_ROOT-/mnt/shared-storage-user/ai4sgi-gpfs1/yangqingyu/molt_checkpoints:/mnt/shared-storage-user/yangqingyu/molt_checkpoints}"

exec bash "$SCRIPT_DIR/rjob_entry_science_legacy_react_h200_8gpu_4plus4.sh" \
  --vllm.disable_custom_all_reduce \
  --actor.adam.lr 1e-6 --actor.freeze_visual_encoder --actor.log_entropy \
  --algo.advantage.estimator reinforce_baseline \
  --actor.loss_agg_mode token-mean --actor.eps_clip_low_high 0.2 0.27 \
  --algo.advantage.is_correction_level geo \
  --algo.advantage.is_correction_gating ratio \
  --algo.advantage.is_correction_mode mask --algo.advantage.is_correction_threshold 0.5 5.0 \
  --algo.advantage.score_centering_top_k 0 \
  --train.async_queue_size 2 --train.partial_rollout_enable \
  --train.rollout_dump_dir "" \
  --ckpt.save_steps 50 --ckpt.save_hf \
  --rollout.temperature 1.0 --rollout.top_p 1.0 --train.max_epochs 1 \
  "$@"
