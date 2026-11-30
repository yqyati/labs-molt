#!/usr/bin/env bash
# Reuse the Qwen 27B 16-GPU recipe with the mixed research dataset.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
export DATASET="${DATASET:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/vendor212_math200_science88_deepdive300_mixed800_20261129/train800.jsonl}"
export MAX_SAMPLES="${MAX_SAMPLES:-800}"
export RJOB_NAME="${RJOB_NAME:-science-mixed800-deepdive300-qwen38-27b-128k-64conc-16gpu}"
export RUN_NAME="${RUN_NAME:-science_mixed800_deepdive300_qwen38_27b_128k_64conc_16gpu_$(date +%Y%m%d_%H%M%S)}"

exec bash "$SCRIPT_DIR/rjob_entry_science_v1_qwen38_27b_chunked_logprobs_128k_tp1_cp8_16gpu.sh" "$@"
