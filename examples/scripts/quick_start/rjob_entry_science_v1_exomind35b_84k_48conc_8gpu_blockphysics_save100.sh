#!/usr/bin/env bash
# Reuse the Science-v1 recipe with ExoMind and training-only site blocking.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
SCI_RESEARCH_ROOT="${SCI_RESEARCH_ROOT:-$GPFS2_ROOT/scientific_reasoning_and_research}"
export MODEL_PATH="${MODEL_PATH:-$SCI_RESEARCH_ROOT/science_model/tool_models/hf_models/p1_rollout1_kimi2.6_subset_kimi_prompt_sft_qwen3.5_35b-0511-201941}"
export DATASET="${DATASET:-$SCI_RESEARCH_ROOT/yangqingyu/rft/molt_science_legacy/train.jsonl}"
export MAX_SAMPLES="${MAX_SAMPLES:-3000}" DATA_LABEL_KEY=science_item
export SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST=1
export RJOB_NAME="${RJOB_NAME:-science-v1-exomind35b-8gpu-blockphysics-save100}"
export RUN_NAME="${RUN_NAME:-science_v1_exomind35b_84k_48conc_8gpu_blockphysics_save100_$(date +%Y%m%d_%H%M%S)}"
GPFS1_USER_ROOT="${GPFS1_USER_ROOT:-/mnt/shared-storage-user/ai4sgi-gpfs1/yangqingyu}"
RUN_ROOT="${RUN_ROOT:-$GPFS1_USER_ROOT/workspace/labs-molt/runs/$RUN_NAME}"
SAVE_ROOT="${SAVE_ROOT:-$RUN_ROOT/checkpoint}"
export ROLLOUT_DUMP_DIR="${ROLLOUT_DUMP_DIR:-$SAVE_ROOT/rollout_dump}"

exec bash "$SCRIPT_DIR/rjob_entry_science_v1_hf549_geo_no_tis_no_sc_84k_batch8x8_48conc_visual_h200_8gpu_4plus4.sh" \
  --train.num_episodes 1 --train.max_epochs 1 \
  --ckpt.save_steps 100 --train.rollout_dump_dir "$ROLLOUT_DUMP_DIR" "$@"
