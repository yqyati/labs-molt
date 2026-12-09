#!/usr/bin/env bash
# Typed numeric judges; save after each dataset pass without changing async sampling.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
export DATASET="${DATASET:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/mixed800_v4_typed_judge_20261208/train800.jsonl}"
export SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST=0
export MOLT_EXPERIMENTAL_LINEAR_LOGPROBS=0
export SCIENCE_AGENT_SANDBOX_UPLOAD_WORKER=1
export RJOB_NAME="${RJOB_NAME:-science-mixed800-v4-exomind35b-noblock}"
export RUN_NAME="${RUN_NAME:-science_mixed800_v4_exomind35b_84k_48conc_8gpu_2epochs_noblock_$(date +%Y%m%d_%H%M%S)}"
GPFS1_USER_ROOT="${GPFS1_USER_ROOT:-/mnt/shared-storage-user/ai4sgi-gpfs1/yangqingyu}"
export RUN_ROOT="${RUN_ROOT:-$GPFS1_USER_ROOT/workspace/labs-molt-qwen4-dev/runs/$RUN_NAME}"
export SAVE_ROOT="${SAVE_ROOT:-$RUN_ROOT/checkpoint}"
export ROLLOUT_DUMP_DIR="${ROLLOUT_DUMP_DIR:-$SAVE_ROOT/rollout_dump}"
export MOLT_CKPT_FALLBACK_ROOT="$GPFS2_ROOT/scientific_reasoning_and_research/yangqingyu/molt_checkpoints:/mnt/shared-storage-user/yangqingyu/molt_checkpoints"
# The dataset manifest records six questions still requiring condition/identity review.
exec bash "$SCRIPT_DIR/rjob_entry_science_mixed800_turing180_exomind35b_84k_48conc_8gpu_2epochs.sh" \
  --train.rollout_dump_dir "$ROLLOUT_DUMP_DIR" \
  --train.num_episodes 2 --train.max_epochs 1 \
  --ckpt.save_steps -1 --ckpt.save_each_episode "$@"
