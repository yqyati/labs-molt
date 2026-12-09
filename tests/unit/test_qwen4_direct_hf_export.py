"""Verify final-only HF writes with real two-rank DTensor reconstruction."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor


def export_worker(rank, rendezvous, output, fail):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2)
    try:
        path = Path(__file__).resolve().parents[2] / "molt/trainer/fsdp/checkpoint.py"
        spec = importlib.util.spec_from_file_location("direct_checkpoint", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        mesh = init_device_mesh("cpu", (2,))
        dense = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        state = {
            "dense.weight": distribute_tensor(dense, mesh, [Shard(0)]),
            f"ngram.shard_{rank}.weight": torch.full((3, 4), rank + .125),
            "linear_attn.A_log": torch.tensor([1.125]),
            "integer_buffer": torch.tensor([2, 3], dtype=torch.int64),
        }
        adapter = SimpleNamespace(forced_hf_dtype_mapping=lambda sd: {"linear_attn.A_log": "F32"})
        model = SimpleNamespace(config=SimpleNamespace(save_pretrained=lambda directory: None), state_dict_adapter=adapter)
        manager = module.CheckpointManager(SimpleNamespace(param_dtype="bf16", moe_mesh=None))
        manager._checkpoint_source = lambda model: (None, None)
        with patch("nemo_automodel.components.checkpoint.stateful_wrappers.ModelState") as model_state, patch("nemo_automodel.components.checkpoint.checkpointing._maybe_adapt_state_dict_to_hf", side_effect=lambda model, state, **kw: state):
            model_state.return_value.state_dict.return_value = state
            if fail:
                with patch("safetensors.torch.save_file", side_effect=OSError(122, "Disk quota exceeded")):
                    try:
                        manager._save_qwen4_hf(model, None, output)
                    except OSError as error:
                        assert error.errno == 28
                    else:
                        raise AssertionError("Save failure must reach every rank")
            else:
                manager._save_qwen4_hf(model, None, output)
        if rank == 0:
            root = Path(output)
            assert not (root / "model").exists()
            if fail:
                assert not (root / "model.safetensors.index.json").exists()
            else:
                index = json.loads((root / "model.safetensors.index.json").read_text())
                files = set(index["weight_map"].values())
                saved = {key: tensor for name in files for key, tensor in load_file(root / name).items()}
                assert set(saved) == {"dense.weight", "ngram.shard_0.weight", "ngram.shard_1.weight", "linear_attn.A_log", "integer_buffer"}
                torch.testing.assert_close(saved["dense.weight"], dense.bfloat16())
                for owner in (0, 1):
                    torch.testing.assert_close(saved[f"ngram.shard_{owner}.weight"], torch.full((3, 4), owner + .125, dtype=torch.bfloat16))
                assert saved["linear_attn.A_log"].dtype == torch.float32
                assert saved["integer_buffer"].dtype == torch.int64
                assert index["metadata"]["total_size"] == sum(t.numel() * t.element_size() for t in saved.values())
                assert set(p.name for p in root.iterdir()) == files | {"model.safetensors.index.json"}
                for name in files:
                    with safe_open(root / name, framework="pt") as reader:
                        assert reader.metadata() == {"format": "pt"}
    finally:
        dist.destroy_process_group()


def test_direct_export_reconstructs_shards_without_disk_staging(tmp_path):
    mp.spawn(export_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path / "hf"), False), nprocs=2, join=True)


def test_direct_export_failure_does_not_publish_index(tmp_path):
    mp.spawn(export_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path / "hf"), True), nprocs=2, join=True)
