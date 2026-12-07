#!/usr/bin/env bash
# Run inside the pinned Molt Qwen4 image on a dedicated 8-GPU training node.
# Reference: P1 subset SFT recipe (64K, batch 16, cosine LR, optimizer offload).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-user/yangqingyu/Qwen4-35B-A3B}"
SFT_DATASET="${SFT_DATASET:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2/scientific_reasoning_and_research/sft_data/p1_tool_rollout1_subset_kimi2.6.jsonl}"
RUN_NAME="${RUN_NAME:-qwen4-35b-p1-tools-sft-$(date +%Y%m%d-%H%M%S)}"
SAVE_ROOT="${SAVE_ROOT:-$REPO_ROOT/outputs/$RUN_NAME}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
TP_SIZE="${TP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-8}"
CP_SIZE="${CP_SIZE:-4}"
MAX_LEN="${MAX_LEN:-65536}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"

# Require a complete local snapshot; never fetch model weights during training.
python3 - "$MODEL_PATH" "$SFT_DATASET" <<'PY'
import json
import sys
from pathlib import Path
model, data = map(Path, sys.argv[1:])
cfg = json.loads((model / "config.json").read_text())
if cfg.get("model_type") != "qwen4_moe":
    raise SystemExit("MODEL_PATH must point to a Qwen4 MoE checkpoint")
index = json.loads((model / "model.safetensors.index.json").read_text())
missing = [name for name in set(index["weight_map"].values()) if not (model / name).is_file()]
if missing:
    raise SystemExit(f"Incomplete model download: {missing}")
with data.open() as stream:
    row = json.loads(next(stream))
if not isinstance(row.get("messages"), list) or not isinstance(row.get("tools"), list):
    raise SystemExit("SFT data requires messages and tools lists")
print(f"Model: {model}\nDataset: {data}")
PY

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

cd "$REPO_ROOT"
exec torchrun --standalone --nproc_per_node="$GPUS_PER_NODE" -m molt.cli.train_sft \
  --model.model_name_or_path "$MODEL_PATH" \
  --model.freeze_ngram_embedding \
  --model.freeze_visual_encoder \
  --model.gradient_checkpoint full \
  --model.aux_loss_coef "${MOE_AUX_LOSS_COEF:-0.001}" \
  --data.dataset "$SFT_DATASET" \
  --data.input_key messages --data.tool_key tools \
  --data.max_len "$MAX_LEN" --data.max_samples "${MAX_SAMPLES:-1000000}" \
  --data.dataloader_num_workers "${DATALOADER_WORKERS:-0}" \
  --train.batch_size "$TRAIN_BATCH_SIZE" --train.micro_batch_size "$MICRO_BATCH_SIZE" \
  --train.max_epochs "${MAX_EPOCHS:-1}" --train.seed "${SEED:-42}" \
  --fsdp.param_dtype bf16 --fsdp.attn_implementation "${ATTN_IMPLEMENTATION:-te}" \
  --fsdp.tp_size "$TP_SIZE" --fsdp.ep_size "$EP_SIZE" --fsdp.cp_size "$CP_SIZE" \
  --fsdp.offload optimizer \
  --optim adam --adam.lr "${LR:-1e-5}" --adam.betas 0.9 0.95 --adam.weight_decay 0.1 \
  --lr_scheduler cosine_with_min_lr --lr_warmup_ratio 0.1 --min_lr_ratio 0.1 --max_norm 1.0 \
  --ckpt.output_dir "$SAVE_ROOT/hf" --ckpt.path "$SAVE_ROOT/state" \
  --ckpt.save_steps "${SAVE_STEPS:-100}" --ckpt.max_num "${MAX_CHECKPOINTS:-2}" \
  --ckpt.dcp_max_num "${MAX_DCP_CHECKPOINTS:-1}" \
  --logger.logging_steps 1 --logger.wandb.project "${WANDB_PROJECT:-molt_qwen4_sft}" \
  --logger.wandb.run_name "$RUN_NAME" "$@"
