"""Refresh-only preview diagnostics contract."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from scripts import portrait_task
from src.studio.signoff_recheck import (apply_gate_contract, final_material_parts_dir,
                                        refresh_preview_diagnostics, refresh_rest_gate_evidence)


def _artwork(size=40):
    arr = np.zeros((size, size, 4), np.uint8)
    arr[5:30, 5:30] = [120, 80, 40, 255]
    arr[20:35, 20:35] = [200, 150, 60, 90]
    return arr


def _write_png(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


class PreviewRefreshFixture:
    def __init__(self, root, *, mixed=True):
        self.root = Path(root)
        self.out = self.root / 'production'
        self.parts_dir = self.out / 'contour-backing' / 'material'
        self.art = _artwork()
        self.reference = self.art.copy()
        self.frame = self.art.copy()
        raw_path = self.root / 'intake' / 'psd-foreground.png'
        normalized_path = self.root / 'intake' / 'normalized-source.png'
        _write_png(raw_path, self.art)
        import hashlib
        raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        from src.pipeline.solid_alpha import normalize_solid_interior_alpha, write_normalization
        normalization = write_normalization(
            self.art, normalize_solid_interior_alpha(self.art), raw_sha, normalized_path)
        setup_path = self.parts_dir / 'setup_composite.png'
        _write_png(setup_path, self.reference)
        operation = 'canvas-source-attribution' if mixed else 'psd-native-layer'
        glow = np.zeros_like(self.art)
        glow[20:35, 20:35] = self.art[20:35, 20:35]
        glow[20:35, 20:35, 3] = 90
        _write_png(self.parts_dir / 'parts' / 'fx_glow.png', glow)
        body = np.zeros_like(self.art)
        body[5:20, 5:35] = self.art[5:20, 5:35]
        body[20:30, 5:20] = self.art[20:30, 5:20]
        _write_png(self.parts_dir / 'parts' / 'body.png', body)
        def _sha(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        body_sha = _sha(self.parts_dir / 'parts' / 'body.png')
        glow_sha = _sha(self.parts_dir / 'parts' / 'fx_glow.png')
        setup_sha = _sha(setup_path)
        self.material = {
            'canvas': [40, 40],
            'materialMode': 'canvas_layers',
            'originalSource': str(raw_path),
            'originalSourceSHA256': raw_sha,
            'source': str(self.out / '.preview-staging-old' / 'contour-backing' / 'material' / 'setup_composite.png'),
            'sourceSHA256': setup_sha,
            'solidAlphaNormalization': normalization,
            'parts': [
                {'name': 'body', 'kind': 'hard', 'drawOrder': 0, 'enabled': True,
                 'image': 'parts/body.png', 'imageSHA256': body_sha,
                 'canvasLayer': {'image': 'parts/body.png', 'sha256': body_sha,
                                  'provenance': {'operation': operation}}},
                {'name': 'fx_glow', 'kind': 'effect', 'drawOrder': 1, 'enabled': True,
                 'image': 'parts/fx_glow.png', 'imageSHA256': glow_sha,
                 'canvasLayer': {'image': 'parts/fx_glow.png', 'sha256': glow_sha,
                                  'provenance': {'operation': 'psd-native-layer'}}},
            ],
        }
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        (self.parts_dir / 'parts.json').write_text(json.dumps(self.material), encoding='utf-8')
        for rel in ('rig-spec/rig-spec.json', 'rig/rig-build-report.json'):
            path = self.out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                'character': '29',
                'moduleContract': {'generalRig': True, 'modules': [{'id': 'body'}],
                                    'originalSourceSHA256': raw_sha},
                'spineFile': '29.spine.json',
                'support': str(self.out / '.preview-staging-old' / rel),
            }), encoding='utf-8')
        (self.out / 'rig' / '29.spine.json').write_text('{}', encoding='utf-8')
        (self.out / 'motion-plan.json').write_text('{}', encoding='utf-8')
        (self.out / 'preview-diagnostics.json').write_text(json.dumps({
            'character': '29',
            'duration': 8,
            'review_policy': 'p4-pending-review',
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0.0},
            'cleanup': {'warnings': []},
            'motion_evidence_sha256': {},
        }), encoding='utf-8')

    def renderer(self, image):
        renderer = mock.Mock()
        renderer.frame.return_value = image.copy()
        return renderer


class RefreshPreviewDiagnosticsTest(unittest.TestCase):
    def _fixture(self, tmp, *, mixed=True):
        return PreviewRefreshFixture(Path(tmp), mixed=mixed)

    def _refresh(self, fixture):
        with mock.patch('src.render.renderer.SpineRenderer', return_value=fixture.renderer(fixture.frame)):
            return refresh_preview_diagnostics(fixture.out, write=True)

    def test_canvas_mixed_relaxed_gate_passes_and_cleans_staging_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._fixture(tmp)
            fixture.frame[22:33, 22:33, 3] = np.clip(
                fixture.frame[22:33, 22:33, 3].astype(int) - 30, 0, 255).astype(np.uint8)
            result = self._refresh(fixture)
            diagnostics = result['diagnostics']
            self.assertTrue(diagnostics['canvas_intake_material'])
            self.assertEqual(diagnostics['original_rest_gate'], 'canvas_intake_relaxed')
            self.assertTrue(diagnostics['review_gates']['original_rest'])
            coverage = diagnostics['original_rest_coverage']['original_rest_composite_diff']
            self.assertEqual(coverage['missingContentPx'], 0)
            self.assertEqual(coverage['extraContentPx'], 0)
            self.assertEqual(coverage['rgbOnlyDeviationPx'], 0)
            rewritten = json.loads((fixture.parts_dir / 'parts.json').read_text())
            self.assertNotIn('.preview-staging-', json.dumps(rewritten))
            self.assertEqual(final_material_parts_dir(fixture.out), fixture.parts_dir.resolve())

    def test_solid_core_rgb_only_deviation_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._fixture(tmp)
            fixture.frame[8:12, 8:12, 0] = np.clip(
                fixture.frame[8:12, 8:12, 0].astype(int) + 40, 0, 255).astype(np.uint8)
            result = self._refresh(fixture)
            diagnostics = result['diagnostics']
            coverage = diagnostics['original_rest_coverage']['original_rest_composite_diff']
            self.assertGreater(coverage['rgbOnlyDeviationPx'], 0)
            self.assertFalse(diagnostics['review_gates']['original_rest'])

    def test_missing_content_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._fixture(tmp)
            fixture.frame[8:12, 8:12, 3] = 0
            result = self._refresh(fixture)
            diagnostics = result['diagnostics']
            coverage = diagnostics['original_rest_coverage']['original_rest_composite_diff']
            self.assertGreater(coverage['missingContentPx'], 0)
            self.assertFalse(diagnostics['review_gates']['original_rest'])

    def test_pure_psd_material_keeps_strict_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._fixture(tmp, mixed=False)
            fixture.frame[22:33, 22:33, 3] = np.clip(
                fixture.frame[22:33, 22:33, 3].astype(int) - 30, 0, 255).astype(np.uint8)
            result = self._refresh(fixture)
            diagnostics = result['diagnostics']
            self.assertFalse(diagnostics['canvas_intake_material'])
            self.assertEqual(diagnostics['original_rest_gate'], 'strict')
            self.assertFalse(diagnostics['review_gates']['original_rest'])

    def test_refresh_recursively_rewrites_intermediate_json_and_ignores_unrelated_missing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._fixture(tmp)
            support = fixture.out / 'calibration' / 'round-1' / 'rig-spec' / 'body-support.png'
            _write_png(support, fixture.art)
            intermediate = fixture.out / 'calibration' / 'round-1' / 'rig-spec' / 'rig-spec.json'
            intermediate.parent.mkdir(parents=True, exist_ok=True)
            intermediate.write_text(json.dumps({
                'support': str(fixture.out / '.preview-staging-old' / 'calibration' / 'round-1' / 'rig-spec' / 'body-support.png'),
                'unrelatedMissing': '/definitely/missing/external-evidence.png',
            }), encoding='utf-8')
            result = self._refresh(fixture)
            self.assertTrue(result['diagnostics']['review_gates']['original_rest'])
            rewritten = json.loads(intermediate.read_text())
            self.assertNotIn('.preview-staging-', json.dumps(rewritten))
            self.assertEqual(rewritten['unrelatedMissing'], '/definitely/missing/external-evidence.png')
            for file in fixture.out.rglob('*.json'):
                if file.is_symlink():
                    continue
                self.assertNotIn('.preview-staging-', file.read_text())

    def test_cli_refresh_creates_no_new_output_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = self._fixture(tmp)
            before = sorted(path.name for path in fixture.out.iterdir())
            args = mock.Mock(job=[], production=[fixture.out], work_dir=fixture.root / '.studio-work', check=False)
            with mock.patch('src.render.renderer.SpineRenderer', return_value=fixture.renderer(fixture.frame)):
                code = portrait_task.refresh_diagnostics_command(args)
            after = sorted(path.name for path in fixture.out.iterdir())
            self.assertEqual(code, 0)
            self.assertEqual(before, after)


class RemeasureSharedRestGateTest(unittest.TestCase):
    def test_apply_gate_contract_uses_relaxed_canvas_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = PreviewRefreshFixture(Path(tmp))
            fixture.frame[22:33, 22:33, 3] = np.clip(
                fixture.frame[22:33, 22:33, 3].astype(int) - 30, 0, 255).astype(np.uint8)
            base = json.loads((fixture.out / 'preview-diagnostics.json').read_text())
            refreshed = refresh_rest_gate_evidence(
                base, out=fixture.out, parts_dir=fixture.parts_dir,
                material={**json.loads((fixture.parts_dir / 'parts.json').read_text()),
                          'source': str(fixture.parts_dir / 'setup_composite.png')},
                frame_zero=fixture.frame,
                evidence_root=Path(tmp))
            report = json.loads((fixture.out / 'rig' / 'rig-build-report.json').read_text())
            apply_gate_contract(report, refreshed)
            self.assertTrue(refreshed['general_rig_gates']['original_rest'])
            self.assertNotIn('review_gates', refreshed)


if __name__ == '__main__':
    unittest.main()
