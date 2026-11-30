"""Exercise real checkpoint save/retry paths without Ray, GPUs or AutoModel."""

import ast
import errno
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("checkpoint_io", ROOT / "molt/trainer/fsdp/checkpoint.py")
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)
io_spec = importlib.util.spec_from_file_location("storage_io", ROOT / "molt/utils/io.py")
storage_io = importlib.util.module_from_spec(io_spec)
io_spec.loader.exec_module(storage_io)
tree = ast.parse((ROOT / "molt/trainer/workers/policy_actor.py").read_text())
actor = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PolicyModelActor")
methods = [n for n in actor.body if isinstance(n, ast.FunctionDef) and n.name in {
    "_save_with_storage_fallback", "save_checkpoint", "export_hf_model", "fit",
}]
namespace = {
    "errno": errno,
    "os": os,
    "torch": torch,
    "is_storage_full": storage_io.is_storage_full,
    "retry_on_storage_full": storage_io.retry_on_storage_full,
    "storage_destinations": storage_io.storage_destinations,
    "torch_dist_barrier_and_cuda_sync": lambda: None,
}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(
    name="Actor", bases=[], keywords=[], body=methods, decorator_list=[],
)], type_ignores=[])), "policy_actor.py", "exec"), namespace)


patch_spec = importlib.util.spec_from_file_location("metadata_patch", ROOT / "examples/python/patch_nemo_checkpoint.py")
metadata_patch = importlib.util.module_from_spec(patch_spec)
patch_spec.loader.exec_module(metadata_patch)


def metadata_writer(rank, rendezvous, directory):
    import contextlib
    from datetime import timedelta
    import re
    import torch

    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        scope = dict(contextlib=contextlib, errno=errno, re=re, torch=torch)
        exec(metadata_patch.METADATA_WRITE, scope)
        actor = namespace["Actor"]()
        actor.strategy = SimpleNamespace(print=lambda *a: None)
        manager = checkpoint.CheckpointManager(SimpleNamespace())
        calls = []

        def save(output_dir):
            calls.append(output_dir)
            with manager._checkpoint_write():
                with scope["_molt_metadata_write"](None):
                    if rank == 0 and len(calls) <= 3:
                        raise OSError(errno.EDQUOT, "injected metadata quota failure")
                    if rank == 0:
                        Path(output_dir).mkdir(parents=True, exist_ok=True)
                        Path(output_dir, "metadata.json").write_text("{}")

        roots = os.pathsep.join((directory + "/fallback1", directory + "/fallback2"))
        with patch.dict(os.environ, {"MOLT_CKPT_FALLBACK_ROOT": roots}), patch.object(storage_io.time, "sleep"):
            saved = actor._save_with_storage_fallback(save, "output_dir", directory + "/primary")
        assert Path(saved, "metadata.json").is_file()
        Path(directory, f"metadata-rank{rank}.json").write_text(json.dumps({"calls": calls, "saved": saved}))
        with scope["_molt_metadata_write"](None):
            pass
        try:
            with scope["_molt_metadata_write"](None):
                if rank == 0:
                    raise OSError(errno.EACCES, "permission denied")
        except RuntimeError as exc:
            assert "permission denied" in str(exc)
        else:
            raise AssertionError("Non-storage errors must propagate on every rank")
    finally:
        dist.destroy_process_group()


def distributed_writer(rank, rendezvous, directory):
    from datetime import timedelta

    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        manager = checkpoint.CheckpointManager(SimpleNamespace())
        actor = namespace["Actor"]()
        actor.strategy = SimpleNamespace(print=lambda *a: None)
        calls = []

        def save(output_dir):
            calls.append(output_dir)
            with manager._checkpoint_write():
                if rank == 1 and output_dir == "/primary/checkpoint":
                    raise OSError(errno.EDQUOT, "injected rank-local quota failure")

        with patch.dict(os.environ, {"MOLT_CKPT_FALLBACK_ROOT": directory + "/fallback"}):
            saved = actor._save_with_storage_fallback(save, "output_dir", "/primary/checkpoint")
        Path(directory, f"rank{rank}.json").write_text(json.dumps({"calls": calls, "saved": saved}))
    finally:
        dist.destroy_process_group()


class CheckpointStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fallback = self.root / "fallback"
        env = patch.dict(os.environ, {"MOLT_CKPT_FALLBACK_ROOT": str(self.fallback)})
        env.start()
        self.addCleanup(env.stop)
        self.actor = namespace["Actor"]()
        self.actor.strategy = SimpleNamespace(print=Mock())

    def test_quota_and_space_retry_then_future_saves_stay_on_fallback(self):
        for number in (errno.EDQUOT, errno.ENOSPC):
            with self.subTest(errno=number):
                self.actor._checkpoint_storage_index = 0
                save = Mock(side_effect=[OSError(number, "full"), None, None])
                first = self.actor._save_with_storage_fallback(save, "output_dir", "/primary/hf")
                second = self.actor._save_with_storage_fallback(save, "output_dir", "/primary/hf-next")
                self.assertEqual(first, str(self.fallback / "primary/hf"))
                self.assertEqual(second, str(self.fallback / "primary/hf-next"))
                self.assertEqual([c.kwargs["output_dir"] for c in save.call_args_list],
                                 ["/primary/hf", first, second])

    def test_all_roots_are_tried_before_retry_and_next_save_keeps_selected_root(self):
        second = self.root / "second"
        roots = os.pathsep.join((str(self.fallback), str(second)))
        save = Mock(side_effect=[OSError(errno.EDQUOT, "full"),
                                 OSError(errno.ENOSPC, "full"), None, None])
        with patch.dict(os.environ, {"MOLT_CKPT_FALLBACK_ROOT": roots}):
            saved = self.actor._save_with_storage_fallback(save, "output_dir", "/primary/hf")
            following = self.actor._save_with_storage_fallback(save, "output_dir", "/primary/next")
        self.assertEqual([c.kwargs["output_dir"] for c in save.call_args_list],
                         ["/primary/hf", str(self.fallback / "primary/hf"),
                          str(second / "primary/hf"), str(second / "primary/next")])
        self.assertEqual(saved, str(second / "primary/hf"))
        self.assertEqual(following, str(second / "primary/next"))

    def test_success_and_unrelated_errors_do_not_use_fallback(self):
        save = Mock()
        self.assertEqual(self.actor._save_with_storage_fallback(save, "output_dir", "/primary"), "/primary")
        save.assert_called_once_with(output_dir="/primary")
        for error in (OSError(errno.EACCES, "denied"), RuntimeError("bad model")):
            save = Mock(side_effect=error)
            with self.assertRaises(type(error)):
                self.actor._save_with_storage_fallback(save, "output_dir", "/primary")
            self.assertEqual(save.call_count, 1)

    def test_fallback_failure_and_disabled_fallback_propagate(self):
        save = Mock(side_effect=OSError(errno.ENOSPC, "full"))
        retry = Mock()
        with patch.dict(namespace, retry_on_storage_full=retry):
            self.actor._save_with_storage_fallback(save, "output_dir", "/primary")
        self.assertEqual(retry.call_args.args[1], str(self.fallback / "primary"))
        self.assertEqual(save.call_count, 2)
        save.reset_mock()
        retry.reset_mock()
        with patch.dict(namespace, retry_on_storage_full=retry), patch.dict(
            os.environ, {"MOLT_CKPT_FALLBACK_ROOT": ""}
        ):
            self.actor._save_with_storage_fallback(save, "output_dir", "/primary")
        self.assertEqual(retry.call_args.args[1], "/primary")
        self.assertEqual(save.call_count, 1)

    def test_real_dcp_save_retries_after_sidecar_quota_without_advancing_original_latest(self):
        manager = checkpoint.CheckpointManager(SimpleNamespace(_unwrap_model=lambda m: m))
        manager._build_checkpointer = Mock(return_value=SimpleNamespace(save_model=Mock()))
        original_write = manager._atomic_write_torch
        primary = self.root / "primary/state/_actor"
        primary.mkdir(parents=True)
        (primary / "latest").write_text("global_step40")

        def write(path, payload):
            if str(path).startswith(str(primary)):
                raise OSError(errno.EDQUOT, "sidecar quota")
            original_write(path, payload)

        manager._atomic_write_torch = write
        saved = self.actor._save_with_storage_fallback(
            manager.save_ckpt, "ckpt_path", str(primary), model=object(), tag="global_step50",
            client_states={"global_step": 50}, max_num=0,
        )
        self.assertEqual((primary / "latest").read_text(), "global_step40")
        self.assertEqual((Path(saved) / "latest").read_text(), "global_step50")
        self.assertTrue((Path(saved) / "global_step50/extra_state.pt").is_file())

    def test_dcp_wrapped_baseexception_is_recognized(self):
        from torch.distributed.checkpoint.api import CheckpointException

        manager = checkpoint.CheckpointManager(SimpleNamespace())
        try:
            raise OSError(errno.EDQUOT, "quota")
        except OSError as error:
            wrapped = CheckpointException("write", {0: (error, [])})
        with self.assertRaises(OSError) as caught:
            with manager._checkpoint_write():
                raise wrapped
        self.assertEqual(caught.exception.errno, errno.ENOSPC)

    def test_actor_rolling_hf_and_final_export_use_selected_storage(self):
        args = SimpleNamespace(ckpt=SimpleNamespace(
            path="/primary/state", output_dir="/primary/hf", dcp_max_num=3, max_mem=0,
            max_num=2, save_optimizer=False,
        ))
        strategy = self.actor.strategy
        strategy.args = args
        strategy.save_ckpt = Mock(side_effect=AssertionError("HF-only mode must not write DCP"))
        strategy.save_model = Mock(side_effect=[OSError(errno.EDQUOT, "full"), None, None])
        strategy.prune_checkpoints = Mock()
        self.actor.actor = SimpleNamespace(model=object())
        self.actor.tokenizer = object()
        self.actor.save_hf_ckpt = True
        self.actor.save_checkpoint("global_step50", {"global_step": 50})
        self.actor.export_hf_model()
        self.assertEqual(strategy.save_model.call_args_list[0].kwargs["output_dir"],
                         "/primary/hf/global_step50")
        self.assertEqual(strategy.save_model.call_args_list[1].kwargs["output_dir"],
                         str(self.fallback / "primary/hf/global_step50"))
        self.assertEqual(strategy.save_model.call_args_list[2].kwargs["output_dir"],
                         str(self.fallback / "primary/hf"))
        strategy.prune_checkpoints.assert_called_once_with(
            str(self.fallback / "primary/hf"), "global_step50", 2, 0,
        )

    def test_final_export_reuses_complete_snapshot_on_fallback_without_copying(self):
        strategy = self.actor.strategy
        strategy.args = SimpleNamespace(ckpt=SimpleNamespace(
            output_dir=str(self.root / "primary/hf"), max_num=0, max_mem=0,
        ))
        strategy.checkpoint = checkpoint.CheckpointManager(SimpleNamespace())
        calls = []

        def save(model, tokenizer, output_dir):
            calls.append(output_dir)
            if len(calls) == 1:
                raise OSError(errno.EDQUOT, "quota")
            Path(output_dir).mkdir(parents=True)
            Path(output_dir, "config.json").write_text('{"model_type":"qwen"}')
            Path(output_dir, "model.safetensors").write_bytes(b"saved weights")

        strategy.save_model = Mock(side_effect=save)
        strategy.prune_checkpoints = Mock()
        self.actor.actor = object()
        self.actor.tokenizer = object()
        self.actor.save_hf_ckpt = True
        self.actor.save_checkpoint("global_step100", {"global_step": 100})
        snapshot = Path(self.actor._last_hf_snapshot)
        self.actor.export_hf_model()
        self.assertEqual(strategy.save_model.call_count, 2)
        for name in ("config.json", "model.safetensors"):
            final = snapshot.parent / name
            self.assertTrue(final.is_symlink())
            self.assertEqual(final.read_bytes(), (snapshot / name).read_bytes())
            self.assertTrue(os.path.samefile(final, snapshot / name))

    def test_training_after_checkpoint_requires_fresh_final_export(self):
        strategy = self.actor.strategy
        strategy.args = SimpleNamespace(ckpt=SimpleNamespace(output_dir=str(self.root / "final")))
        strategy.save_model = Mock()
        self.actor.actor = Mock()
        self.actor.tokenizer = object()
        self.actor.trainer = SimpleNamespace(policy_train=Mock(return_value={}), replay_buffer=Mock())
        self.actor._last_hf_snapshot = str(self.root)
        with patch.object(torch.cuda, "empty_cache"), patch.object(torch.cuda, "synchronize"):
            self.actor.fit()
        self.assertIsNone(self.actor._last_hf_snapshot)
        self.actor.export_hf_model()
        strategy.save_model.assert_called_once()
        self.assertEqual(strategy.save_model.call_args.kwargs["output_dir"], str(self.root / "final"))

    def test_retry_on_storage_full_waits_then_succeeds(self):
        write = Mock(side_effect=[OSError(errno.ENOSPC, "full"), OSError(errno.EDQUOT, "quota"), None])
        with patch.object(storage_io.time, "sleep") as sleep:
            storage_io.retry_on_storage_full(write, "/save/path", retry_interval=0)
        self.assertEqual(write.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_mixed_dcp_errors_do_not_trigger_storage_retry(self):
        from torch.distributed.checkpoint.api import CheckpointException

        manager = checkpoint.CheckpointManager(SimpleNamespace())
        wrapped = CheckpointException("write", {
            0: (OSError(errno.EDQUOT, "quota"), []),
            1: (OSError(errno.EACCES, "denied"), []),
        })
        with self.assertRaises(CheckpointException):
            with manager._checkpoint_write():
                raise wrapped

    def test_metadata_failure_switches_roots_and_recovers_without_barrier_timeout(self):
        with patch.dict(os.environ, {"GLOO_SOCKET_IFNAME": "lo"}):
            mp.spawn(metadata_writer, args=(str(self.root / "metadata-init"), str(self.root)),
                     nprocs=2, join=True)
        records = [json.loads((self.root / f"metadata-rank{rank}.json").read_text()) for rank in range(2)]
        self.assertEqual(records[0], records[1])
        self.assertEqual(len(records[0]["calls"]), 4)
        self.assertEqual(records[0]["calls"][-1], records[0]["calls"][-2])

    def test_metadata_source_patch_is_idempotent_and_rejects_unknown_layout(self):
        hook = "    def {method}(self, **kwargs):\n        if _is_group_rank_0(process_group):\n            write_metadata()\n        _group_barrier(process_group)\n"
        source = ("class ConsolidatedHFAddon:\n" + hook.format(method="pre_save")
                  + hook.format(method="post_save") + "class PeftAddon:\n" + hook.format(method="pre_save"))
        patched = metadata_patch.patch_source(source)
        self.assertEqual(patched.count("with _molt_metadata_write(process_group):"), 3)
        self.assertEqual(metadata_patch.patch_source(patched), patched)
        with self.assertRaisesRegex(RuntimeError, "Unsupported NeMo"):
            metadata_patch.patch_source("class ConsolidatedHFAddon: pass")

    def test_two_ranks_switch_together_when_only_one_rank_hits_quota(self):
        with patch.dict(os.environ, {"GLOO_SOCKET_IFNAME": "lo"}):
            mp.spawn(distributed_writer, args=(str(self.root / "rendezvous"), str(self.root)),
                     nprocs=2, join=True)
        records = [json.loads((self.root / f"rank{rank}.json").read_text()) for rank in range(2)]
        self.assertEqual(records[0], records[1])
        self.assertEqual(len(records[0]["calls"]), 2)
        self.assertEqual(records[0]["saved"], str(self.fallback / "primary/checkpoint"))


if __name__ == "__main__":
    unittest.main()
