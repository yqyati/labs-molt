#!/usr/bin/env bash
# Reuse the mixed-data recipe, starting from ExoMind for two dataset passes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
SCI_RESEARCH_ROOT="${SCI_RESEARCH_ROOT:-$GPFS2_ROOT/scientific_reasoning_and_research}"

export MODEL_PATH="${MODEL_PATH:-$SCI_RESEARCH_ROOT/science_model/tool_models/hf_models/p1_rollout1_kimi2.6_subset_kimi_prompt_sft_qwen3.5_35b-0511-201941}"
export DATASET="${DATASET:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/vendor212_math20_science288_deepdive100_turing180_mixed800_20261203/train800.jsonl}"
export RJOB_NAME="${RJOB_NAME:-science-mixed800-exomind35b-84k-48conc-8gpu-2epochs}"
export RUN_NAME="${RUN_NAME:-science_mixed800_science288_deepdive100_turing180_exomind35b_84k_48conc_8gpu_2epochs_$(date +%Y%m%d_%H%M%S)}"

exec bash "$SCRIPT_DIR/rjob_entry_science_mixed800_turing180_qwen35b_84k_48conc_8gpu.sh" \
  --train.num_episodes 2 --train.max_epochs 1 --ckpt.save_steps 100 \
  "$@"
