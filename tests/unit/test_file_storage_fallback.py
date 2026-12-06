"""Verify shared persistence without importing training dependencies."""
import errno
import ast
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / 'molt/utils/io.py'
spec = importlib.util.spec_from_file_location('file_storage_io', SOURCE)
io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(io)


class FileStorageTests(unittest.TestCase):
    def test_three_destinations_are_available_without_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            paths = io.storage_destinations('/primary/run/checkpoint')
        self.assertEqual(paths, [
            '/primary/run/checkpoint',
            '/mnt/shared-storage-gpfs2/ai4sgi-gpfs2/scientific_reasoning_and_research/yangqingyu/molt_checkpoints/primary/run/checkpoint',
            '/mnt/shared-storage-user/yangqingyu/molt_checkpoints/primary/run/checkpoint',
        ])

    def test_standalone_rl_cli_forwards_storage_configuration_to_workers(self):
        source = SOURCE.parents[1] / 'cli/train_rl_ray.py'
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_ray_runtime_env_vars')
        scope = {'os': os}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
        configured = {'MOLT_CKPT_FALLBACK_ROOT': '/second:/third',
                      'MOLT_RUN_ORIGINAL_ROOT': '/primary/run',
                      'MOLT_RUN_ACTIVE_ROOT': '/second/primary/run'}
        with patch.dict(os.environ, configured):
            forwarded = scope['_ray_runtime_env_vars']()
        self.assertEqual({key: forwarded[key] for key in configured}, configured)

    def test_selected_run_root_still_maps_to_original_three_destinations(self):
        with patch.dict(os.environ, {'MOLT_RUN_ORIGINAL_ROOT': '/primary/run',
                                     'MOLT_RUN_ACTIVE_ROOT': '/second/primary/run',
                                     'MOLT_CKPT_FALLBACK_ROOT': '/second:/third'}):
            self.assertEqual(io.storage_destinations('/second/primary/run/state/scores'),
                             ['/primary/run/state/scores', '/second/primary/run/state/scores',
                              '/third/primary/run/state/scores'])

    def test_failed_serializer_preserves_original_and_retries_complete_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'original'
            path.write_bytes(b'old checkpoint')
            calls = 0
            def save(data, stream):
                nonlocal calls
                calls += 1
                stream.write(data[:3] if calls == 1 else data)
                if calls == 1:
                    raise OSError(errno.EDQUOT, 'partial serializer')
            with patch.dict(os.environ, {'MOLT_CKPT_FALLBACK_ROOT': directory + '/second'}):
                saved = io.write_file(path, b'complete checkpoint', serializer=save)
            self.assertEqual(path.read_bytes(), b'old checkpoint')
            self.assertEqual(Path(saved).read_bytes(), b'complete checkpoint')
            self.assertEqual(list(Path(directory).rglob('*.tmp')), [])

    def test_tee_preserves_stdout_and_appends_log(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.log'
            path.write_bytes(b'earlier\n')
            result = subprocess.run([sys.executable, str(SOURCE), '--tee', str(path)],
                                    input=b'next line\n', capture_output=True, check=True)
            self.assertEqual(result.stdout, b'next line\n')
            self.assertEqual(path.read_bytes(), b'earlier\nnext line\n')

    def test_masked_quota_errors_switch_through_all_three_disks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'primary/rollout.pt'
            calls = []
            def save(data, stream):
                calls.append(stream.name)
                stream.write(data)
                if len(calls) < 3:
                    try:
                        raise OSError(errno.EDQUOT, 'Disk quota exceeded')
                    finally:
                        raise RuntimeError('unexpected pos 64 vs 0')
            with patch.dict(os.environ, {'MOLT_CKPT_FALLBACK_ROOT': directory + '/second:' + directory + '/third'}):
                saved = io.write_file(path, b'complete rollout', serializer=save)
            self.assertEqual(len(calls), 3)
            self.assertTrue(saved.startswith(directory + '/third/'))
            self.assertEqual(Path(saved).read_bytes(), b'complete rollout')
            self.assertEqual(list(Path(directory).rglob('*.tmp')), [])

    def test_unrelated_zip_error_is_not_treated_as_full_disk(self):
        self.assertFalse(io.is_storage_full(RuntimeError('unexpected pos 64 vs 0')))

    def test_masked_quota_follows_explicit_cause_and_implicit_context(self):
        for explicit in (False, True):
            try:
                try:
                    raise OSError(errno.ENOSPC, 'full')
                except OSError as cause:
                    if explicit:
                        raise RuntimeError('ZIP finalizer failed') from cause
                    raise RuntimeError('ZIP finalizer failed')
            except RuntimeError as exc:
                self.assertTrue(io.is_storage_full(exc))


if __name__ == '__main__':
    unittest.main()
