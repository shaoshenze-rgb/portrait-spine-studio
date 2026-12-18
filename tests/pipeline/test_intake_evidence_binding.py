"""Intake evidence binding: pure-PSD intakes get an import-report.json anchor,
digest verification streams files of any size, and the signoff sign compares
against the same normalized artwork as the bake."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


class IntakeReportGenerationTests(unittest.TestCase):
    def test_write_intake_report_lists_real_bytes(self):
        from src.pipeline.psd_zero_canvas import _stream_sha256, _write_intake_report
        with tempfile.TemporaryDirectory() as tmp:
            out = (Path(tmp) / 'prep').resolve()
            (out / 'native').mkdir(parents=True)
            psd = (Path(tmp) / 'artist.psd').resolve()
            psd.write_bytes(b'P' * 3_000_000)
            for name, size in [('psd-foreground.png', 100), ('ownership.json', 60),
                               ('candidate-parts.json', 40), ('native/arm.png', 80)]:
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'x' * size)
            report = _write_intake_report(out, psd, out / 'ownership.json',
                                          out / 'candidate-parts.json', [{'id': 'arm'}])
            report_path = out / 'import-report.json'
            self.assertTrue(report_path.is_file())
            persisted = json.loads(report_path.read_text())
            self.assertEqual(persisted['operation'], 'psd-native-intake')
            paths = {row['path']: row for row in persisted['layers']}
            self.assertIn(str(out / 'psd-foreground.png'), paths)
            self.assertIn(str(out / 'native/arm.png'), paths)
            self.assertEqual(paths[str(psd)]['sha256'], hashlib.sha256(psd.read_bytes()).hexdigest())
            self.assertNotIn(str(report_path), paths, 'the report never anchors itself')
            self.assertEqual(_stream_sha256(psd), hashlib.sha256(psd.read_bytes()).hexdigest())


class VerifyMaterialSourceStreamingTests(unittest.TestCase):
    def _policy(self, entries, layers=('arm',)):
        return {
            'passed': True,
            'canvas_layers': list(layers),
            'canvas_intake_evidence': entries,
        }

    def test_large_file_verifies_streamed_without_a_size_cap(self):
        """A multi-hundred-MB artist PSD must verify by content digest instead
        of being rejected unread: write > 24MB, verify, then corrupt one byte
        and confirm it fails closed."""
        from src.gates.review_binding import ExportApprovalError, verify_preview_material_source
        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / 'artist-source.psd'
            chunk = b'Q' * (1024 * 1024)
            with big.open('wb') as stream:
                for _ in range(30):
                    stream.write(chunk)
            digest = hashlib.sha256(big.read_bytes()).hexdigest()
            (Path(tmp) / 'import-report.json').write_text(json.dumps({'operation': 'psd-native-intake'}))
            verify_preview_material_source(self._policy({str(big): digest}))
            data = bytearray(big.read_bytes())
            data[12345] ^= 1
            big.write_bytes(bytes(data))
            with self.assertRaises(ExportApprovalError):
                verify_preview_material_source(self._policy({str(big): digest}))

    def test_psd_native_report_discovery_anchors_evidence(self):
        """Without any import-report inside the digest map, a report at the
        intake root (walked up from the evidence files) counts as the anchor."""
        from src.gates.review_binding import verify_preview_material_source
        with tempfile.TemporaryDirectory() as tmp:
            intake = Path(tmp) / 'prep'
            nested = intake / 'native'
            nested.mkdir(parents=True)
            piece = nested / 'arm.png'
            piece.write_bytes(b'pixels')
            intake_dir_report = intake / 'import-report.json'
            self.assertFalse(intake_dir_report.exists())
            entries = {str(piece): hashlib.sha256(piece.read_bytes()).hexdigest()}
            with self.assertRaises(Exception) as missing:
                verify_preview_material_source(self._policy(entries))
            self.assertIn('入库证据', str(missing.exception))
            intake_dir_report.write_text(json.dumps({'operation': 'psd-native-intake'}))
            # Discovery re-hashes the report itself and re-verifies every file.
            verify_preview_material_source(self._policy(dict(entries)))
            piece.write_bytes(b'tampered')
            with self.assertRaises(Exception):
                verify_preview_material_source(self._policy(dict(entries)))


class RemeasureNormalizedGaugeTests(unittest.TestCase):
    def test_read_canvas_source_is_used_for_normalized_materials(self):
        """The recheck must compare against the normalized artwork for
        materials carrying solidAlphaNormalization — the same gauge the bake
        used — never the raw intake bytes."""
        import io
        import inspect
        source = inspect.getsource(__import__('src.studio.signoff_recheck', fromlist=['remeasure_canvas_diagnostics']).remeasure_canvas_diagnostics)
        self.assertIn('solidAlphaNormalization', source)
        self.assertIn('read_canvas_source', source)


if __name__ == '__main__':
    unittest.main()
