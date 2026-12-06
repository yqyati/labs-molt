#!/usr/bin/env bash
# ExoMind 35B, latest mixed800; same 8-GPU recipe with training-only site blocking.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST=1
export RJOB_NAME="${RJOB_NAME:-science-mixed800-exomind35b-8gpu-blockphysics}"
export RUN_NAME="${RUN_NAME:-science_mixed800_exomind35b_84k_48conc_8gpu_2epochs_blockphysics_$(date +%Y%m%d_%H%M%S)}"
GPFS1_USER_ROOT="${GPFS1_USER_ROOT:-/mnt/shared-storage-user/ai4sgi-gpfs1/yangqingyu}"
RUN_ROOT="${RUN_ROOT:-$GPFS1_USER_ROOT/workspace/labs-molt/runs/$RUN_NAME}"
SAVE_ROOT="${SAVE_ROOT:-$RUN_ROOT/checkpoint}"
export ROLLOUT_DUMP_DIR="${ROLLOUT_DUMP_DIR:-$SAVE_ROOT/rollout_dump}"
exec bash "$SCRIPT_DIR/rjob_entry_science_mixed800_turing180_exomind35b_84k_48conc_8gpu_2epochs.sh" \
  --train.rollout_dump_dir "$ROLLOUT_DUMP_DIR" "$@"
