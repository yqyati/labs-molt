#!/usr/bin/env bash
# Two passes over data v4: block answer sites in the first pass only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MOLT_PATH="${MOLT_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
GPFS2_ROOT="${GPFS2_ROOT:-/mnt/shared-storage-gpfs2/ai4sgi-gpfs2}"
SCI_RESEARCH_ROOT="$GPFS2_ROOT/scientific_reasoning_and_research"
GPFS1_USER_ROOT="${GPFS1_USER_ROOT:-/mnt/shared-storage-user/ai4sgi-gpfs1/yangqingyu}"
export MODEL_PATH="${MODEL_PATH:-$SCI_RESEARCH_ROOT/science_model/tool_models/hf_models/p1_rollout1_kimi2.6_subset_kimi_prompt_sft_qwen3.5_35b-0511-201941}"
export DATASET="${DATASET:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/mixed800_v4_typed_judge_20261208/train800.jsonl}"
export DATA_LABEL_KEY=science_item MAX_SAMPLES=800
# Share a fresh run ID across nodes; reused host IPs must not reuse checkpoints.
if [[ -z "${RUN_NAME:-}" ]]; then
  export RUN_NAME="$(python3 - "$GPFS1_USER_ROOT/workspace/labs-molt-qwen4-dev/runs" <<'RUN_ID'
import os, sys, time, uuid
from pathlib import Path
root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
marker = root / ('.datav4-run-' + os.environ.get('MASTER_ADDR', 'local'))
started = time.time()
if os.environ.get('NODE_RANK', '0') == '0':
    name = 'datav4_exomind35b_156k_64conc_16gpu_' + uuid.uuid4().hex[:12]
    temporary = marker.with_name(marker.name + '.' + uuid.uuid4().hex)
    temporary.write_text(name); temporary.replace(marker)
else:
    while not marker.exists() or marker.stat().st_mtime < started - 120:
        if time.time() - started > 300:
            raise SystemExit('Timed out waiting for rank-0 run ID')
        time.sleep(1)
    name = marker.read_text().strip()
print(name)
RUN_ID
)"
fi
export RUN_ROOT="${RUN_ROOT:-$GPFS1_USER_ROOT/workspace/labs-molt-qwen4-dev/runs/$RUN_NAME}"
export SAVE_ROOT="${SAVE_ROOT:-$RUN_ROOT/checkpoint}" LOG_ROOT="${LOG_ROOT:-$RUN_ROOT/logs}"
export ROLLOUT_DUMP_DIR="${ROLLOUT_DUMP_DIR:-$SAVE_ROOT/rollout_dump}"
export RAY_TEMP_DIR="$(mktemp -d /tmp/rl.XXXXXX)"
export ACTOR_GPUS_PER_NODE=8 VLLM_TP_SIZE=8 FSDP_EP_SIZE=8 FSDP_CP_SIZE=8 FSDP_TP_SIZE=1
export N_SAMPLES_PER_PROMPT=8 ROLLOUT_BATCH_SIZE=8 TRAIN_BATCH_SIZE=64
export ROLLOUT_VLLM_GENERATE_BATCH_SIZE=8 TRAIN_MAX_TOKENS_PER_GPU=25000
export MAX_LEN=159744 MAX_NEW_TOKENS=159744
export DYNAMIC_FILTERING_ENABLE=0 GROUP_LENGTH_PENALTY_ENABLE=0 PARTIAL_ROLLOUT_ENABLE=1
export MOLT_LINEAR_BACKEND=te MOLT_MOE_EXPERTS=te MOLT_EXPERIMENTAL_LINEAR_LOGPROBS=0 MOLT_DEFER_GRAD_SYNC=0
export MAX_IMAGES_PER_PROMPT=1 AGENT_EVAL_ENABLE_MODEL_IMAGE_INPUTS=1
export AGENT_CONTEXT_COMPACTION=0 AGENT_EVAL_FORCE_FINALIZE=0 AGENT_CONTEXT_COMPACT_THRESHOLD_TOKENS=159744
export SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST=0 SCIENCE_AGENT_TRAIN_SITE_BLOCKLIST_EPISODES=1
export SCIENCE_AGENT_SANDBOX_UPLOAD_WORKER=1
export SCIENCE_AGENT_ROOT="${SCIENCE_AGENT_ROOT:-$GPFS2_ROOT/yangqingyu/workspace/harness/science-agent-sandbox}"
export SCIENCE_AGENT_SANDBOX_RESOURCE="${SCIENCE_AGENT_SANDBOX_RESOURCE:-10.12.111.143/ailab-ai4sgi}"
export SCIENCE_AGENT_JUDGE_CONFIG="${SCIENCE_AGENT_JUDGE_CONFIG:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/qwen4-sft-epoch2-science-four-evals_20261209_124746/judge_services.json}"
export AGENT_PATH="$MOLT_PATH/examples/python/agents/science_legacy_react_sandbox.py"
export TRAIN_SCRIPT="$SCRIPT_DIR/rl_science_vendor6000_sandbox_batch8x8_length_penalty_h200_8gpu_4plus4.sh"
export FLASHINFER_CUBIN_DIR="$MOLT_PATH/third_party/flashinfer_cubin" FLASHINFER_NO_DOWNLOAD=1
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$GPFS2_ROOT/yangqingyu/workspace/science_training_reports/qwen4-sft-epoch1-science-four-evals_20261208_123546/results/smoke/cache/flashinfer}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$RUN_ROOT/cache/huggingface"
# Rebuildable kernel caches belong on each node's local disk.
export TRITON_CACHE_DIR="/tmp/molt-cache/$RUN_NAME/triton"
export TORCHINDUCTOR_CACHE_DIR="/tmp/molt-cache/$RUN_NAME/inductor" OMP_NUM_THREADS=4 MAX_JOBS=4

python3 - "$MODEL_PATH" "$DATASET" <<'CHECK'
import json
import sys
from pathlib import Path
model, dataset = map(Path, sys.argv[1:])
assert json.loads((model / 'config.json').read_text())['model_type'] == 'qwen3_5_moe', 'Expected Exomind Qwen3.5 MoE'
index = json.loads((model / 'model.safetensors.index.json').read_text())
assert all((model / name).is_file() for name in set(index['weight_map'].values())), 'Missing checkpoint shard'
with dataset.open() as stream:
    assert sum(bool(line.strip()) for line in stream) == 800, 'Expected the complete 800-row data v4 dataset'
CHECK

exec bash "$SCRIPT_DIR/rjob_entry_science_legacy_react_h200_8gpu_4plus4.sh" \
  --actor.freeze_moe_router --actor.freeze_visual_encoder --actor.log_entropy \
  --actor.adam.lr 1e-6 --fsdp.attn_implementation te \
  --train.check_weight_update_equal \
  --algo.advantage.is_correction_level token --algo.advantage.is_correction_gating ratio \
  --algo.advantage.is_correction_mode trunc --algo.advantage.is_correction_threshold 2.0 \
  --algo.advantage.score_centering_top_k 32 \
  --vllm.tool_call_parser qwen3_coder --vllm.disable_custom_all_reduce \
  --train.rollout_dump_dir "$ROLLOUT_DUMP_DIR" \
  --train.num_episodes 2 --train.max_epochs 1 \
  --ckpt.save_steps -1 --ckpt.save_each_episode --ckpt.save_hf "$@"
