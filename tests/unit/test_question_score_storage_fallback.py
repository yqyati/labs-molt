"""Inject storage errors into the actual score-writing branch, without model imports."""
import ast
import errno
import importlib.util
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('score_storage_io', ROOT / 'molt/utils/io.py')
io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)
tree = ast.parse((ROOT / 'molt/trainer/rollout/samples_generator.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SamplesGenerator')
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_filter_group')
branch = next(n for n in method.body if isinstance(n, ast.If) and 'record_dir' in ast.unparse(n.test))
start = next(i for i, n in enumerate(branch.body) if isinstance(n, ast.Assign) and
             any(isinstance(t, ast.Name) and t.id == 'path' for t in n.targets))
function = ast.parse('def write_record(self, record_dir, record): pass').body[0]
function.body = branch.body[start:]
scope = dict(os=os, json=json, time=io.time, logger=logging.getLogger('score-storage-test'),
             storage_destinations=io.storage_destinations, write_file=io.write_file)
exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
             'samples_generator.py', 'exec'), scope)


class QuestionScoreStorageTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.primary = self.root / 'primary'
        roots = str(self.root / 'second') + os.pathsep + str(self.root / 'personal')
        env = patch.dict(os.environ, {'MOLT_CKPT_FALLBACK_ROOT': roots})
        env.start()
        self.addCleanup(env.stop)
        self.paths = list(map(Path, io.storage_destinations(self.primary / 'question_scores.jsonl')))
        self.actor = SimpleNamespace()

    def write(self, row):
        scope['write_record'](self.actor, str(self.primary), row)

    def test_two_full_disks_retry_on_personal_disk_and_keep_following_records_there(self):
        calls = []
        def sync(fd):
            calls.append(fd)
            if len(calls) <= 2:
                raise OSError(errno.EDQUOT if len(calls) == 1 else errno.ENOSPC, 'full')
        with patch.object(os, 'fsync', side_effect=sync):
            self.write({'id': 1})
            self.write({'id': 2})
        self.assertEqual(len(calls), 4)
        self.assertEqual(self.actor._question_score_storage_index, 2)
        self.assertEqual([json.loads(l) for l in self.paths[2].read_text().splitlines()],
                         [{'id': 1}, {'id': 2}])
        self.assertEqual([p.stat().st_size for p in self.paths[:2]], [0, 0])

    def test_all_disks_full_retain_record_and_retry_after_space_returns(self):
        calls = []
        def sync(fd):
            calls.append(fd)
            if len(calls) <= 3:
                raise OSError(errno.EDQUOT, 'full')
        with patch.object(os, 'fsync', side_effect=sync), patch.object(io.time, 'sleep') as sleep:
            self.write({'id': 'retained'})
        sleep.assert_called_once_with(30)
        self.assertEqual(json.loads(self.paths[0].read_text()), {'id': 'retained'})

    def test_partial_write_is_rolled_back_before_switching_disk(self):
        real_open = open
        class PartialWrite:
            def __init__(self, stream): self.stream, self.calls = stream, 0
            def __enter__(self): return self
            def __exit__(self, *args): self.stream.close()
            def tell(self): return self.stream.tell()
            def truncate(self, size): return self.stream.truncate(size)
            def fileno(self): return self.stream.fileno()
            def write(self, data):
                self.calls += 1
                if self.calls == 1: return self.stream.write(data[:5])
                raise OSError(errno.EDQUOT, 'partial write quota')
        def injected_open(path, *args, **kwargs):
            stream = real_open(path, *args, **kwargs)
            return PartialWrite(stream) if Path(path) == self.paths[0] else stream
        with patch('builtins.open', side_effect=injected_open):
            self.write({'id': 'complete'})
        self.assertEqual(self.paths[0].stat().st_size, 0)
        self.assertEqual(json.loads(self.paths[1].read_text()), {'id': 'complete'})

    def test_permission_error_is_not_misclassified_as_full_disk(self):
        with patch.object(os, 'fsync', side_effect=PermissionError(errno.EACCES, 'denied')):
            with self.assertRaises(PermissionError): self.write({'id': 1})
        self.assertFalse(self.paths[1].exists())


if __name__ == '__main__':
    unittest.main()
