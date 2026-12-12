#!/usr/bin/env bash
# Science v1 RL: 800 prompts / 8 groups per update = 100 updates, with 48 live trajectories.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MOLT_PATH="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
SCI_RESEARCH_ROOT="$GPFS2_ROOT/scientific_reasoning_and_research"
export MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-user/yangqingyu/molt_checkpoints/qwen4-35b-p1-tools-sft-20261208-090537/hf/epoch1}"
export DATASET="${DATASET:-$SCI_RESEARCH_ROOT/yangqingyu/rft/molt_science_legacy/train.jsonl}"
export DATA_LABEL_KEY=science_item MAX_SAMPLES=800
export RUN_NAME="${RUN_NAME:-qwen4_35b_ep1_science_v1_64k_48conc_100steps_$(date +%Y%m%d_%H%M%S)}"
GPFS1_USER_ROOT="${GPFS1_USER_ROOT:-/mnt/shared-storage-user/ai4sgi-gpfs1/yangqingyu}"
export RUN_ROOT="${RUN_ROOT:-$GPFS1_USER_ROOT/workspace/labs-molt-qwen4-dev/runs/$RUN_NAME}"
export SAVE_ROOT="${SAVE_ROOT:-$RUN_ROOT/checkpoint}" LOG_ROOT="${LOG_ROOT:-$RUN_ROOT/logs}"
export ROLLOUT_DUMP_DIR="$SAVE_ROOT/rollout_dump"
export RAY_TEMP_DIR="$(mktemp -d /tmp/rl.XXXXXX)"
export ACTOR_GPUS_PER_NODE=4 VLLM_TP_SIZE=4 FSDP_EP_SIZE=4 FSDP_CP_SIZE=4 FSDP_TP_SIZE=1
export ROLLOUT_BATCH_SIZE=8 N_SAMPLES_PER_PROMPT=8 TRAIN_BATCH_SIZE=64
export ROLLOUT_VLLM_GENERATE_BATCH_SIZE=6 TRAIN_MAX_TOKENS_PER_GPU=65536
export MAX_LEN=65536 MAX_NEW_TOKENS=65536
export MOLT_LINEAR_BACKEND=te MOLT_MOE_EXPERTS=te MOLT_EXPERIMENTAL_LINEAR_LOGPROBS=1 MOLT_DEFER_GRAD_SYNC=0
export DYNAMIC_FILTERING_ENABLE=0 GROUP_LENGTH_PENALTY_ENABLE=0 PARTIAL_ROLLOUT_ENABLE=1
export MAX_IMAGES_PER_PROMPT=0 AGENT_EVAL_ENABLE_MODEL_IMAGE_INPUTS=0
export AGENT_CONTEXT_COMPACTION=0 AGENT_EVAL_FORCE_FINALIZE=0 AGENT_CONTEXT_COMPACT_THRESHOLD_TOKENS=65536
export SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST=0
export SCIENCE_AGENT_ROOT="${SCIENCE_AGENT_ROOT:-$GPFS2_ROOT/yangqingyu/workspace/harness/science-agent-sandbox}"
export SCIENCE_AGENT_SANDBOX_RESOURCE="${SCIENCE_AGENT_SANDBOX_RESOURCE:-10.12.111.143/ailab-ai4sgi}"
export SCIENCE_AGENT_JUDGE_CONFIG="${SCIENCE_AGENT_JUDGE_CONFIG:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/qwen4-sft-epoch2-science-four-evals_20261209_124746/judge_services.json}"
export AGENT_PATH="$MOLT_PATH/examples/python/agents/science_legacy_react_sandbox.py"
export TRAIN_SCRIPT="$SCRIPT_DIR/rl_science_vendor6000_sandbox_batch8x8_length_penalty_h200_8gpu_4plus4.sh"
export FLASHINFER_CUBIN_DIR="$MOLT_PATH/third_party/flashinfer_cubin" FLASHINFER_NO_DOWNLOAD=1
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/qwen4-sft-epoch1-science-four-evals_20261208_123546/results/smoke/cache/flashinfer}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$RUN_ROOT/cache/huggingface" TRITON_CACHE_DIR="$RUN_ROOT/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_ROOT/cache/inductor" OMP_NUM_THREADS=4 MAX_JOBS=4

python3 - "$MODEL_PATH" "$DATASET" <<'CHECK'
import json
import sys
from pathlib import Path
model, dataset = map(Path, sys.argv[1:])
assert json.loads((model / 'config.json').read_text())['model_type'] == 'qwen4_moe', 'Expected Qwen4 checkpoint'
index = json.loads((model / 'model.safetensors.index.json').read_text())
assert all((model / name).is_file() for name in set(index['weight_map'].values())), 'Missing checkpoint shard'
with dataset.open() as stream:
    assert sum(bool(line.strip()) for line in stream) >= 800, '100 updates require at least 800 prompts'
CHECK
mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/setup.log") 2>&1
python3 -m pip install --no-index --only-binary=:all: --no-deps "$MOLT_PATH/third_party/wheels/flash_attn_4-4.0.0b42-py3-none-any.whl"

exec bash "$SCRIPT_DIR/rjob_entry_science_legacy_react_h200_8gpu_4plus4.sh" \
  --fsdp.attn_implementation fa4 --vllm.tool_call_parser qwen4 \
  --actor.freeze_visual_encoder --actor.freeze_ngram_embedding \
  --actor.adam.lr 1e-6 --actor.aux_loss_coef 0.001 \
  --train.check_weight_update_equal \
  --algo.advantage.is_correction_gating ratio \
  --algo.advantage.is_correction_mode mask --algo.advantage.is_correction_threshold 0.5 5.0 \
  --algo.advantage.score_centering_top_k 0 \
  --vllm.disable_custom_all_reduce --vllm.max_num_batched_tokens 2048 \
  --train.rollout_dump_dir "$ROLLOUT_DUMP_DIR" \
  --ckpt.save_steps 50 --ckpt.save_hf \
  --train.num_episodes 1 --train.max_epochs 1 "$@"
