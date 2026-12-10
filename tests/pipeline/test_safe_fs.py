import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from src.pipeline.safe_fs import (atomic_write_bytes, atomic_write_json, make_staging_dir,
                                    open_lock_file, rewrite_absolute_path_prefixes)


class SafeFsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='safe-fs-test-'))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.root = self.tmp / 'root'
        self.root.mkdir()

    def test_atomic_write_roundtrip(self):
        target = self.root / 'state.json'
        atomic_write_json(target, {'a': 1}, within=self.root)
        self.assertEqual(json.loads(target.read_text()), {'a': 1})
        self.assertFalse(list(self.root.glob('*.tmp')))
        atomic_write_json(target, {'a': 2}, within=self.root)
        self.assertEqual(json.loads(target.read_text()), {'a': 2})

    def test_atomic_write_refuses_symlink_target(self):
        outside = self.tmp / 'outside.json'
        outside.write_text('sentinel')
        target = self.root / 'state.json'
        target.symlink_to(outside)
        with self.assertRaises(ValueError):
            atomic_write_json(target, {'a': 1}, within=self.root)
        self.assertEqual(outside.read_text(), 'sentinel')
        self.assertTrue(target.is_symlink())

    def test_atomic_write_refuses_dangling_symlink_target(self):
        target = self.root / 'state.json'
        target.symlink_to(self.root / 'nowhere.json')
        with self.assertRaises(ValueError):
            atomic_write_json(target, {'a': 1}, within=self.root)

    def test_atomic_write_refuses_parent_escape(self):
        nested = self.root / 'sub' / 'state.json'
        with self.assertRaises(ValueError):
            atomic_write_json(self.tmp / 'state.json', {'a': 1}, within=nested.parent)
        (self.root / 'sub').mkdir()
        atomic_write_json(nested, {'a': 1}, within=self.root)
        self.assertTrue(nested.is_file())

    def test_preplanted_temp_name_is_never_followed(self):
        target = self.root / 'state.json'
        planted = self.root / '.state.json.1.tmp'
        outside = self.tmp / 'outside.json'
        outside.write_text('sentinel')
        planted.symlink_to(outside)
        atomic_write_json(target, {'a': 1}, within=self.root)
        self.assertEqual(json.loads(target.read_text()), {'a': 1})
        self.assertEqual(outside.read_text(), 'sentinel')

    def test_make_staging_dir_unique_and_confined(self):
        first = make_staging_dir(self.root, prefix='.staging-', within=self.root)
        second = make_staging_dir(self.root, prefix='.staging-', within=self.root)
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_dir() and second.is_dir())
        with self.assertRaises(ValueError):
            make_staging_dir(self.tmp, prefix='.staging-', within=self.root / 'sub')

    def test_open_lock_file_refuses_symlink(self):
        outside = self.tmp / 'outside-lock'
        outside.write_text('')
        lock = self.root / '.lock'
        lock.symlink_to(outside)
        with self.assertRaises(ValueError):
            with open_lock_file(lock, within=self.root):
                pass

    def test_open_lock_file_serializes_threads(self):
        lock = self.root / '.lock'
        order = []
        barrier = threading.Barrier(4)

        def worker(index):
            barrier.wait()
            with open_lock_file(lock, within=self.root):
                order.append(('start', index))
                import time
                time.sleep(0.01)
                order.append(('end', index))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        active = 0
        for kind, _ in order:
            if kind == 'start':
                active += 1
                self.assertEqual(active, 1, order)
            else:
                active -= 1
        self.assertEqual(len(order), 8)


    def test_publish_path_rewrite_preserves_everything_except_exact_prefix(self):
        staging = self.root / '.preview-staging-abc123'
        nested = staging / 'rig-spec'
        nested.mkdir(parents=True)
        target = nested / 'rig-spec.json'
        original = ('{"partsDir":"%s/contour-backing/material",\n'
                    ' "visibleMasks":["%s/contour-backing/rig-spec/a.png"],\n'
                    ' "note":"do not touch relative .preview-staging-abc123 text"}\n') % (staging, staging)
        target.write_text(original)
        (staging / 'unrelated.bin').write_bytes(b'\x00binary')
        final = self.root / 'production'
        staging.rename(final)
        report = rewrite_absolute_path_prefixes(final, staging, final, within=self.root)
        self.assertEqual(report['rewritten'], 1)
        self.assertEqual(report['remaining'], 0)
        rewritten = (final / 'rig-spec' / 'rig-spec.json').read_text()
        self.assertNotIn(str(staging), rewritten)
        self.assertIn(str(final / 'contour-backing' / 'material'), rewritten)
        # The exact byte-level guarantee: replacing the old prefix with the
        # new prefix in the original bytes yields the final file byte-for-byte.
        expected = original.replace(str(staging), str(final))
        self.assertEqual(rewritten, expected)
        self.assertEqual((final / 'unrelated.bin').read_bytes(), b'\x00binary')

    def test_publish_path_rewrite_refuses_symlink_json(self):
        final = self.root / 'production'
        final.mkdir()
        outside = self.tmp / 'outside.json'
        outside.write_text('{}')
        (final / 'parts.json').symlink_to(outside)
        with self.assertRaises(ValueError):
            rewrite_absolute_path_prefixes(final, self.root / '.preview-staging-x', final, within=self.root)

    def test_atomic_write_bytes_content(self):
        target = self.root / 'blob.bin'
        atomic_write_bytes(target, b'\x00\x01payload', within=self.root)
        self.assertEqual(target.read_bytes(), b'\x00\x01payload')


if __name__ == '__main__':
    unittest.main()
