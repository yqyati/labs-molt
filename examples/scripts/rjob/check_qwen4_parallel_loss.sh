#!/usr/bin/env bash
set -euo pipefail
REPO=/mnt/shared-storage-gpfs2/ai4sgi-gpfs2/yangqingyu/workspace/labs-molt-qwen4-dev
OUT="${CHECK_OUTPUT:-/mnt/shared-storage-user/yangqingyu/molt_diagnostics/qwen4-parity-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/check.log") 2>&1
export PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$OUT/cache" TRITON_CACHE_DIR="$OUT/triton" TORCHINDUCTOR_CACHE_DIR="$OUT/inductor"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export MOLT_LINEAR_BACKEND=te MOLT_MOE_EXPERTS=te
python3 -m pip install --no-index --only-binary=:all: --no-deps "$REPO/third_party/wheels/flash_attn_4-4.0.0b42-py3-none-any.whl"
cd "$REPO"
for CONFIG in '1 2' '2 2'; do
  read -r CP EP <<< "$CONFIG"
  timeout --signal=TERM --kill-after=60s 2400s torchrun --standalone --nproc_per_node=2 \
    examples/python/check_qwen4_parallel_loss.py --cp "$CP" --ep "$EP" --output "$OUT" \
    --model /mnt/shared-storage-user/yangqingyu/Qwen4-35B-A3B \
    --data /mnt/shared-storage-gpfs2/ai4sgi-gpfs2/scientific_reasoning_and_research/sft_data/p1_tool_rollout1_subset_kimi2.6.jsonl
done
python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
import torch
root = Path(sys.argv[1])
results = []
for row in range(3):
    base = torch.load(root/f'cp1_ep2_row{row}.pt', weights_only=True)
    for cp, ep in ((2, 2),):
        other = torch.load(root/f'cp{cp}_ep{ep}_row{row}.pt', weights_only=True)
        assert torch.equal(base['ids'], other['ids']) and torch.equal(base['mask'], other['mask'])
        mask = base['mask'].bool()
        delta = (base['logps'] - other['logps']).abs()[mask]
        loss_delta = abs(base['logps'][mask].mean().item() - other['logps'][mask].mean().item())
        result = dict(row=row, comparison=f'cp1_ep2 vs cp{cp}_ep{ep}', mean_abs_token_error=delta.mean().item(), max_abs_token_error=delta.max().item(), loss_delta=loss_delta)
        results.append(result)
        print('PARITY ' + json.dumps(result))
(root/'comparison.json').write_text(json.dumps(results, indent=2))
assert all(r['loss_delta'] < .01 for r in results), 'Parallel loss discrepancy exceeds 0.01; investigate comparison.json'
print('REAL_CHECKPOINT_GPU_PARITY_PASSED')
PY
