#!/usr/bin/env bash
# Run inside the pinned Molt Qwen4 image on a dedicated 8-GPU training node.
# Reference: P1 subset SFT recipe (64K, batch 16, cosine LR, optimizer offload).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
MODEL_PATH="${MODEL_PATH:-/mnt/shared-storage-user/yangqingyu/Qwen4-35B-A3B}"
SFT_DATASET="${SFT_DATASET:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2/scientific_reasoning_and_research/sft_data/p1_tool_rollout1_subset_kimi2.6.jsonl}"
RUN_NAME="${RUN_NAME:-qwen4-35b-p1-tools-sft-$(date +%Y%m%d-%H%M%S)}"
SAVE_ROOT="${SAVE_ROOT:-/mnt/shared-storage-user/yangqingyu/molt_checkpoints/$RUN_NAME}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
TP_SIZE="${TP_SIZE:-1}"
EP_SIZE="${EP_SIZE:-8}"
CP_SIZE="${CP_SIZE:-4}"
MAX_LEN="${MAX_LEN:-65536}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-fa4}"
if [[ "$ATTN_IMPLEMENTATION" != fa4 && "$ATTN_IMPLEMENTATION" != flex ]]; then
  echo "Qwen4 QSA requires fa4 or flex attention in this Molt recipe; got $ATTN_IMPLEMENTATION" >&2
  exit 1
fi
# QSA uses the selected sparse backend; retain TE for linear layers and expert GEMMs.
export MOLT_LINEAR_BACKEND="${MOLT_LINEAR_BACKEND:-te}"
export MOLT_MOE_EXPERTS="${MOLT_MOE_EXPERTS:-te}"

mkdir -p "$SAVE_ROOT"/{logs,tensorboard,wandb,cache,tmp,data}
# Multiprocess sockets need a short path; their files still live in the run directory.
IPC_TMP_ROOT="$(mktemp -d /tmp/molt-sft.XXXXXX)"
ln -s "$(cd "$SAVE_ROOT/tmp" && pwd)" "$IPC_TMP_ROOT/tmp"
export TMPDIR="$IPC_TMP_ROOT/tmp"
export HF_HOME="$SAVE_ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$SAVE_ROOT/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$SAVE_ROOT/cache/torchinductor"
export TRITON_CACHE_DIR="$SAVE_ROOT/cache/triton"
export WANDB_DIR="$SAVE_ROOT/wandb"
export WANDB_CACHE_DIR="$SAVE_ROOT/cache/wandb"
export PYTHONUNBUFFERED=1
exec > >(tee -a "$SAVE_ROOT/logs/train.log") 2>&1
cp "${BASH_SOURCE[0]}" "$SAVE_ROOT/train_script.sh"
echo "Run directory: $SAVE_ROOT"

# Require a complete local snapshot; never fetch model weights during training.
python3 - "$MODEL_PATH" "$SFT_DATASET" "$SAVE_ROOT/data/train.jsonl" <<'PY'
import json
import sys
from pathlib import Path
from multiprocess import Manager

# Check the same IPC mechanism used by datasets before loading GPU weights.
with Manager() as manager:
    queue = manager.Queue()
    queue.put("ok")
    assert queue.get() == "ok"
model, data, prepared = map(Path, sys.argv[1:])
cfg = json.loads((model / "config.json").read_text())
if cfg.get("model_type") != "qwen4_moe":
    raise SystemExit("MODEL_PATH must point to a Qwen4 MoE checkpoint")
index = json.loads((model / "model.safetensors.index.json").read_text())
missing = [name for name in set(index["weight_map"].values()) if not (model / name).is_file()]
if missing:
    raise SystemExit(f"Incomplete model download: {missing}")
count = 0
with data.open() as stream, prepared.open("w") as output:
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("messages"), list) or not isinstance(row.get("tools"), list):
            raise SystemExit(f"Row {line_number}: SFT data requires messages and tools lists")
        # JSON strings preserve heterogeneous tool arguments without Arrow schema inference.
        output.write(json.dumps({key: json.dumps(row[key], ensure_ascii=False)
                                 for key in ("messages", "tools")}, ensure_ascii=False) + "\n")
        count += 1
if not count:
    raise SystemExit("SFT dataset is empty")
print(f"Model: {model}\nSource dataset: {data}\nPrepared dataset: {prepared}\nSamples: {count}")
PY
SFT_DATASET="$SAVE_ROOT/data/train.jsonl"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

cd "$REPO_ROOT"
if [[ "$ATTN_IMPLEMENTATION" == fa4 ]]; then
  # The image's FA2 checkout includes an older CuTe package incompatible with its DSL.
  python3 -m pip install --no-index --only-binary=:all: --no-deps \
    "$REPO_ROOT/third_party/wheels/flash_attn_4-4.0.0b42-py3-none-any.whl"
  python3 - <<'PY'
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.fa4_qsa import _load_fa4
from nemo_automodel.components.models.qwen3_8_flash_next.qsa import select_qsa_cuda_kernel

BackendConfig(attn="fa4")
assert select_qsa_cuda_kernel("fa4") is not None
_load_fa4()
print("FA4 QSA imports and backend selection passed; CUDA kernels compile on the training node.")
PY
fi
echo "Qwen4 QSA attention backend: $ATTN_IMPLEMENTATION"
exec torchrun --standalone --nproc_per_node="$GPUS_PER_NODE" \
  --log-dir "$SAVE_ROOT/logs/torchrun" --tee 3 -m molt.cli.train_sft \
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
  --train.max_epochs "${MAX_EPOCHS:-3}" --train.seed "${SEED:-42}" \
  --fsdp.param_dtype bf16 --fsdp.attn_implementation "$ATTN_IMPLEMENTATION" \
  --fsdp.tp_size "$TP_SIZE" --fsdp.ep_size "$EP_SIZE" --fsdp.cp_size "$CP_SIZE" \
  --fsdp.offload optimizer \
  --optim adam --adam.lr "${LR:-1e-5}" --adam.betas 0.9 0.95 --adam.weight_decay 0.1 \
  --lr_scheduler cosine_with_min_lr --lr_warmup_ratio 0.1 --min_lr_ratio 0.1 --max_norm 1.0 \
  --ckpt.output_dir "$SAVE_ROOT/hf" --ckpt.save_every_epoch --ckpt.save_hf \
  --ckpt.save_steps -1 --ckpt.max_num "${MAX_CHECKPOINTS:-0}" \
  --logger.tensorboard_dir "$SAVE_ROOT/tensorboard" \
  --logger.logging_steps 1 --logger.wandb.project "${WANDB_PROJECT:-molt_qwen4_sft}" \
  --logger.wandb.run_name "$RUN_NAME" "$@"
