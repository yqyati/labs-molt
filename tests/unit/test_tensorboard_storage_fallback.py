"""Exercise quota failures without importing PyTorch or starting a writer thread."""

import ast
import errno
import importlib.util
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("storage_io", ROOT / "molt/utils/io.py")
storage_io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(storage_io)
tree = ast.parse((ROOT / "molt/utils/logging_utils.py").read_text())
node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TensorboardLogger")
scope = dict(os=os, Dict=dict, Any=object, is_storage_full=storage_io.is_storage_full, storage_destinations=storage_io.storage_destinations,
             _root_logger=logging.getLogger("tensorboard-storage-test"))
exec(compile(ast.Module(body=[node], type_ignores=[]), "logging_utils.py", "exec"), scope)


class TensorboardStorageTests(unittest.TestCase):
    def setUp(self):
        self.factory = Mock()
        modules = {"torch.utils.tensorboard": SimpleNamespace(SummaryWriter=self.factory)}
        patcher = patch.dict("sys.modules", modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.dict(os.environ, {"MOLT_CKPT_FALLBACK_ROOT": "/second:/personal"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.args = SimpleNamespace(logger=SimpleNamespace(
            tensorboard_dir="/primary/tb", wandb=SimpleNamespace(run_name="run")))

    def make_logger(self):
        return scope["TensorboardLogger"](self.args)

    def test_constructor_tries_all_roots_and_stays_on_selected_root(self):
        writer = Mock()
        self.factory.side_effect = [OSError(errno.EDQUOT, "quota"),
                                    OSError(errno.ENOSPC, "full"), writer]
        logger = self.make_logger()
        logger.log_train(65, {"reward": 1, "generated_samples": ("answer", 1)})
        logger.log_eval(65, {"score": 1, "missing": None})
        self.assertEqual([c.kwargs["log_dir"] for c in self.factory.call_args_list],
                         ["/primary/tb/run", "/second/primary/tb/run", "/personal/primary/tb/run"])
        writer.add_scalar.assert_any_call("train/reward", 1, 65)
        writer.add_scalar.assert_any_call("eval/score", 1, 65)
        writer.add_text.assert_called_once()
        self.assertEqual(writer.flush.call_count, 3)

    def test_async_flush_failure_retries_current_batch_on_next_disk(self):
        first, second = Mock(), Mock()
        self.factory.side_effect = [first, second]
        logger = self.make_logger()
        first.flush.side_effect = OSError(errno.EDQUOT, "async quota")
        first.close.side_effect = OSError(errno.EDQUOT, "worker failed")
        logger.log_train(65, {"reward": 1})
        second.add_scalar.assert_called_once_with("train/reward", 1, 65)
        self.assertEqual(logger.storage_index, 1)
        logger.close()
        second.close.assert_called_once()

    def test_exhaustion_disables_logging_without_interrupting_training(self):
        self.factory.side_effect = OSError(errno.EDQUOT, "quota")
        logger = self.make_logger()
        logger.log_train(65, {"reward": 1})
        logger.log_eval(65, {"score": 1})
        logger.close()
        self.assertEqual(self.factory.call_count, 3)
        self.assertIsNone(logger.writer)

    def test_non_storage_errors_propagate(self):
        logger = self.make_logger()
        logger.writer.add_scalar.side_effect = ValueError("bad metric")
        with self.assertRaisesRegex(ValueError, "bad metric"):
            logger.log_train(65, {"reward": 1})
        self.assertEqual(self.factory.call_count, 1)


if __name__ == "__main__":
    unittest.main()
