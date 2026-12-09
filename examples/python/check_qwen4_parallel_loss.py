"""Forward-only checkpoint parity check; never constructs an optimizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_MODULES_CACHE"] = os.path.join(os.environ.get("HF_HOME", "/tmp/qwen4-check"), "modules", os.environ.get("RANK", "0"))

import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Dataset
from molt.datasets import SFTDataset
from molt.models import Actor
from molt.models.loss import SFTLoss
from molt.trainer.fsdp.packing import unshard_dtensor
from molt.trainer.fsdp.strategy import FsdpStrategy
from molt.utils.utils import get_tokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--data", required=True)
p.add_argument("--output", required=True)
p.add_argument("--cp", type=int, required=True)
p.add_argument("--ep", type=int, required=True)
p.add_argument("--length", type=int, default=8192)
a = p.parse_args()
root = Path(a.output)
root.mkdir(parents=True, exist_ok=True)
args = SimpleNamespace(local_rank=-1, fsdp=SimpleNamespace(cp_size=a.cp, ep_size=a.ep, tp_size=1, pp_size=1, param_dtype="bf16", offload="none", sequence_parallel=False), model=SimpleNamespace(gradient_checkpoint=False), data=SimpleNamespace(input_key="messages", output_key=None, tool_key="tools", tokenizer_chat_template=None))
s = FsdpStrategy(args=args, train_batch_size=2)
s.setup_distributed()
assert dist.get_world_size() == 2
print(f"CONFIG cp={a.cp} ep={a.ep} GPU={torch.cuda.get_device_name()} totalGiB={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}", flush=True)
assert torch.cuda.get_device_properties(0).total_memory > 130 * 2**30, "This full-checkpoint test requires H200-class memory"

tokenizer = get_tokenizer(a.model, None, "right")
rows = []
with open(a.data) as f:
    for line in f:
        row = json.loads(line)
        rows.append({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row[k], list) else row[k] for k in ("messages", "tools")})
        if len(rows) == 3:
            break
ds = SFTDataset(Dataset.from_list(rows), tokenizer, a.length, s, num_processors=1)
tok = ds.text_tokenizer
probe = [{"role":"user", "content":"first question"}, {"role":"assistant", "reasoning_content":"FIRST_REASONING_928", "content":"first answer"}, {"role":"user", "content":"second question"}, {"role":"assistant", "reasoning_content":"SECOND_REASONING_374", "content":"second answer"}]
rendered = tok.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
assert "FIRST_REASONING_928" in rendered and "SECOND_REASONING_374" in rendered
probe_ids = tok(rendered, add_special_tokens=False)["input_ids"]
probe_mask = ds._loss_mask(probe_ids)
for marker in ("FIRST_REASONING_928", "SECOND_REASONING_374"):
    marker_ids = tok(marker, add_special_tokens=False)["input_ids"]
    matches = [i for i in range(len(probe_ids)) if probe_ids[i:i+len(marker_ids)] == marker_ids]
    assert matches and all(all(probe_mask[i-1:i+len(marker_ids)-1]) for i in matches)
print("MULTI_USER_HISTORICAL_THINKING_RENDER_AND_MASK_OK", flush=True)

assert a.ep > 1, "Qwen4 PLE owner sharding requires EP > 1"
model = Actor(a.model, attn_implementation="fa4", param_dtype="bf16", device_mesh=s.device_mesh, moe_mesh=s.moe_mesh, distributed_config=s.distributed_config, moe_config=s.moe_config, use_fp32_master_weights=False, freeze_visual_encoder=True, freeze_ngram_embedding=True)
model.eval()
summary = []
with torch.no_grad():
    for i in range(len(ds)):
        ids, attention, mask, mm = ds[i]
        ids, attention, mask = ids.cuda(), attention.cuda(), mask.cuda()
        assert not mm
        torch.cuda.reset_peak_memory_stats()
        out = model(ids, attention_mask=attention)
        logps = out["log_probs"]
        scores = unshard_dtensor(out["logits"])
        targets = ids.roll(-1, dims=1)
        if a.cp > 1:
            targets = model._cp_sharder.shard_token_tensor(targets, fill=0)
        reference = torch.cat([-F.cross_entropy(x.float(), y, reduction="none") for x,y in zip(scores.reshape(-1, scores.shape[-1]).split(128), targets.reshape(-1).split(128))]).reshape(targets.shape)
        if a.cp > 1:
            reference = model._cp_sharder.gather_token_tensor(reference, seq_dim=1, trim=True, fill=0.0)
        reference = reference[:, :ids.shape[1]-1]
        torch.testing.assert_close(logps, reference, atol=2e-5, rtol=2e-5)
        supervised = mask[:, :-1]
        count = s.global_token_count(supervised.sum())
        reported = SFTLoss()(logps, supervised, dp_size=s.dp_size, batch_num_tokens=count)
        expected = -(reference * supervised).sum() / supervised.sum()
        torch.testing.assert_close(reported, expected, atol=2e-5, rtol=2e-5)
        result = dict(row=i, cp=a.cp, ep=a.ep, tokens=ids.numel(), supervised=int(supervised.sum()), loss=reported.item(), direct_ce=expected.item(), ce_max_error=(logps-reference).abs().max().item(), input_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()+mask.cpu().numpy().tobytes()).hexdigest(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
        result.update(nll_sum=float(-(reference * supervised).sum()), global_supervised_tokens=float(count), dp_size=s.dp_size)
        # Align segment membership with the predicted token, rather than its input position.
        token_list = ids[0].tolist()
        think_open = tok('<think>', add_special_tokens=False)['input_ids']
        think_close = tok('</think>', add_special_tokens=False)['input_ids']
        assert len(think_open) == len(think_close) == 1
        in_think = False
        thinking = []
        for token in token_list:
            if token == think_close[0]:
                in_think = False
            thinking.append(in_think)
            if token == think_open[0]:
                in_think = True
        thinking = torch.tensor([thinking[1:]], device=ids.device) & supervised.bool()
        result['segments'] = {}
        for name, selected in (("thinking", thinking), ("other_assistant_tokens", supervised.bool() & ~thinking)):
            result['segments'][name] = dict(tokens=int(selected.sum()), loss=float(-reference[selected].mean()) if selected.any() else None)
        supervised_positions = supervised[0].bool().nonzero().flatten()[:12]
        result['token_examples'] = [dict(position=int(t), input_token=tok.decode([int(ids[0,t])]), target_token=tok.decode([int(ids[0,t+1])]), nll=float(-reference[0,t])) for t in supervised_positions]
        if dist.get_rank() == 0:
            torch.save(dict(logps=logps.cpu(), mask=supervised.cpu(), ids=ids.cpu()), root/f"cp{a.cp}_ep{a.ep}_row{i}.pt")
            summary.append(result)
            (root/f"cp{a.cp}_ep{a.ep}.json").write_text(json.dumps(summary, indent=2))
            print("RESULT " + json.dumps(result), flush=True)
        baseline = logps.clone() if i == 0 else None
        del out, scores, logps, reference
        torch.cuda.empty_cache()
        if i == 0:
            # Exercise all production layers, including linear attention and the n-gram table.
            boundary = ids.shape[1] // 2
            changed = ids.clone()
            changed[:, boundary:] = ids[:, boundary:].flip(-1)
            later = model(changed, attention_mask=attention)
            prefix_delta = (baseline[:, :boundary-1] - later['log_probs'][:, :boundary-1]).abs()
            causal = dict(cp=a.cp, ep=a.ep, boundary=boundary, max_prefix_logprob_error=float(prefix_delta.max()), mean_prefix_logprob_error=float(prefix_delta.mean()))
            if dist.get_rank() == 0:
                (root/f'causality_cp{a.cp}_ep{a.ep}.json').write_text(json.dumps(causal, indent=2))
                print('CAUSALITY ' + json.dumps(causal), flush=True)
            assert causal['max_prefix_logprob_error'] < .02, 'Future input changed prefix predictions; inspect causality output'
            del baseline, later
            torch.cuda.empty_cache()
dist.barrier()
dist.destroy_process_group()
