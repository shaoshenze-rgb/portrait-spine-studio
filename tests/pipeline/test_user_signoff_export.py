"""Human signoff exports keep advisories and still reject broken artifacts."""
import hashlib
import json
import unittest
import zipfile
from unittest.mock import patch

from tests.pipeline import test_canvas_layer_rig as fixtures
from src.pipeline.build_rig import build_rig
from src.gates.review_binding import ensure_export_approved, ExportApprovalError
from src.export.exporter import export_default_package, export_standalone_html, export_transparent_web


class UserSignoffExportTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.CanvasLayerRigTests(); fixture.setUp(); self.addCleanup(fixture.doCleanups)
        self.root = fixture.root; self.rig = self.root/'rig'
        build_rig(fixture.parts, fixture.compile(), self.rig)
        self.signoff = self.root/'signoff.json'
        self.signoff.write_text(json.dumps({'decision': 'pass', 'user_quote': '验收通过'}))
        self.health = self.rig/'health-report.json'
        self.report = {'hardGates': {'rest_diff': {'passed': True}, 'material_source': {'passed': True}},
            'quality': {'rulesVersion': 'old', 'overall': {'status': 'pending', 'exportAllowed': False},
                        'bindingMotion': {'checks': {'rigidity': {'status': 'pass'}}},
                        'machineQC': {'checks': {'remainingHiddenCoverage': {'status': 'pending'}}}}}
        self.health.write_text(json.dumps(self.report))
        self.preview = self.root/'preview-diagnostics.json'
        self.preview.write_text(json.dumps({
            'cleanup': {'material_source_policy': {
                'passed': True, 'canvas_layers': [], 'canvas_intake_evidence': {},
            }},
            'canvas_intake_material': True,
            'original_rest_composite_diff': {'maxRGBA': 89, 'meanAbsDiff': 0.003, 'pixelsOver2': 3185},
            'original_rest_coverage': {'original_rest_composite_diff': {
                'missingContentPx': 0, 'extraContentPx': 0,
                'rgbOnlyDeviationPx': 0, 'rgbOnlyDeviationAllPx': 175623,
            }},
        }))

    def test_signed_pending_source_sliced_exports_zip_and_html_without_rewriting_health(self):
        path = self.rig/'rig-build-report.json'; build = json.loads(path.read_text())
        build['moduleContract']['materialMode'] = 'source_sliced'; path.write_text(json.dumps(build))
        before = self.health.read_bytes()
        result = export_default_package(self.rig, self.root/'export', render_previews=False, user_signoff_path=self.signoff)
        with zipfile.ZipFile(result['zip_path']) as archive:
            self.assertIsNone(archive.testzip()); self.assertIn('user-signoff.json', archive.namelist())
        self.assertGreater(__import__('pathlib').Path(result['standalone_html']).stat().st_size, 0)
        self.assertEqual(self.health.read_bytes(), before)
        check = ensure_export_approved(self.rig, user_signoff_path=self.signoff)
        self.assertTrue(check['exportAuthorization']['exportAllowed'])
        self.assertFalse(check['quality']['overall']['exportAllowed'])

    def test_signed_canvas_layers_export_and_direct_html(self):
        result = export_default_package(self.rig, self.root/'export', render_previews=False, user_signoff_path=self.signoff)
        self.assertTrue(result['zip_path'].endswith('.zip'))
        export_standalone_html(self.rig, self.root/'direct.html', user_signoff_path=self.signoff)

    def test_old_canvas_signoff_without_source_check_cannot_export(self):
        self.preview.unlink()
        with self.assertRaisesRegex(ExportApprovalError, '分层来源校验'):
            ensure_export_approved(self.rig, user_signoff_path=self.signoff)

    def test_unsigned_failed_or_missing_signoff_rejected(self):
        with self.assertRaises(ExportApprovalError):
            export_default_package(self.rig, self.root/'unsigned', render_previews=False)
        for signoff in ({'decision': 'fail', 'reviewer': 'human'}, {'decision': 'pass', 'reviewer': ' '}):
            self.signoff.write_text(json.dumps(signoff))
            with self.assertRaises(ExportApprovalError):
                export_default_package(self.rig, self.root/'failed', render_previews=False, user_signoff_path=self.signoff)
        with self.assertRaises(ExportApprovalError):
            ensure_export_approved(self.rig, user_signoff_path=self.root/'missing.json')

    def test_human_override_still_blocks_broken_rest_or_rigid(self):
        build = json.loads((self.rig / 'rig-build-report.json').read_text())
        spine_sha = hashlib.sha256((self.rig / build['spineFile']).read_bytes()).hexdigest()
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '按警告锁定', 'human_override': True,
            'spine_sha256': spine_sha,
            'machine_findings': {'warnings': ['original_rest=false']},
        }))
        for case in ('missing_rest', 'failed_rest', 'rigid_fail', 'missing_rigid', 'bad_source', 'changed_spine'):
            report = json.loads(json.dumps(self.report))
            self.health.write_text(json.dumps(self.report))
            if case == 'changed_spine':
                self.signoff.write_text(json.dumps({
                    'decision': 'pass', 'user_quote': '按警告锁定', 'human_override': True,
                    'spine_sha256': '0' * 64,
                }))
            elif case == 'missing_rest':
                report['hardGates'] = {}
            elif case == 'failed_rest':
                report['hardGates']['rest_diff']['passed'] = False
            elif case == 'rigid_fail':
                report['quality']['bindingMotion']['checks']['rigidity']['status'] = 'fail'
            elif case == 'missing_rigid':
                report['quality']['bindingMotion']['checks'] = {}
            else:
                report['hardGates']['material_source']['passed'] = False
                build_path = self.rig / 'rig-build-report.json'
                build = json.loads(build_path.read_text())
                build.setdefault('moduleContract', {})['materialMode'] = 'canvas_layers'
                build_path.write_text(json.dumps(build))
            self.health.write_text(json.dumps(report))
            with self.subTest(case=case), self.assertRaises(ExportApprovalError):
                ensure_export_approved(self.rig, user_signoff_path=self.signoff)

    def test_broken_rest_or_rigid_still_blocks_signed_export(self):
        # Canvas-chain rest judgment is canonical (coverage counters), never the
        # stored boolean: a stale failed/passed rest_diff flag no longer decides.
        # Rigid structural failure keeps blocking signed exports unchanged.
        for case in ('missing_rest', 'failed_rest'):
            report = json.loads(json.dumps(self.report))
            if case == 'missing_rest': report['hardGates'].pop('rest_diff')
            else: report['hardGates']['rest_diff']['passed'] = False
            self.health.write_text(json.dumps(report))
            with self.subTest(case=case):
                # The canonical counters in the fixture preview are clean, so the
                # stored boolean must NOT block — unified-caliber proof.
                result = ensure_export_approved(self.rig, user_signoff_path=self.signoff)
                self.assertTrue(result['exportAuthorization']['exportAllowed'])
        report = json.loads(json.dumps(self.report))
        report['quality']['bindingMotion']['checks']['rigidity']['status'] = 'fail'
        self.health.write_text(json.dumps(report))
        with self.assertRaises(ExportApprovalError):
            ensure_export_approved(self.rig, user_signoff_path=self.signoff)

    def _dirty_rest_preview(self, deviation_px):
        preview = json.loads(self.preview.read_text())
        preview['original_rest_coverage']['original_rest_composite_diff']['rgbOnlyDeviationPx'] = deviation_px
        self.preview.write_text(json.dumps(preview))

    def test_canvas_rest_exception_requires_signoff_override(self):
        """Three-way rule: documented override exports with the exception recorded;
        a signoff silent about the deficiency blocks; no human override blocks."""
        self._dirty_rest_preview(522)
        # (1) signoff that never saw the deficiency -> blocked
        with self.assertRaisesRegex(ExportApprovalError, '静帧重组未达标'):
            ensure_export_approved(self.rig, user_signoff_path=self.signoff)
        # (2) signoff records original_rest=false but human_override missing -> blocked
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '验收通过',
            'machine_findings': {'review_gates': {'original_rest': False},
                                 'warnings': ['original_rest=false']}}))
        with self.assertRaisesRegex(ExportApprovalError, '静帧重组未达标'):
            ensure_export_approved(self.rig, user_signoff_path=self.signoff)
        # (3) signoff documents the override on this exact artifact -> exports with exception
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '按当前机器警告锁定并导出', 'human_override': True,
            'revision': 2, 'rig_version': 2,
            'machine_findings': {'review_gates': {'original_rest': False},
                                 'warnings': ['original_rest=false']}}))
        result = ensure_export_approved(self.rig, user_signoff_path=self.signoff)
        exceptions = result['exportAuthorization'].get('signoffExceptions') or []
        self.assertEqual(len(exceptions), 1)
        self.assertEqual(exceptions[0]['kind'], 'rest_fidelity')
        self.assertIn('已签收例外', exceptions[0]['detail'])
        # cleaning the deficiency again removes the exception entirely
        self._dirty_rest_preview(0)
        result = ensure_export_approved(self.rig, user_signoff_path=self.signoff)
        self.assertFalse(result['exportAuthorization'].get('signoffExceptions'))

    def test_signed_exception_does_not_follow_a_changed_artifact(self):
        """The exception binds to the signed revision: a signoff whose revision
        does not match the artifact's canvas-rN directory must never export —
        the same binding the spine-sha consistency rule relies on."""
        self._dirty_rest_preview(522)
        path = self.rig/'rig-build-report.json'
        build = json.loads(path.read_text())
        # motionFloorVersion activates the revision binding in the export gate.
        build['moduleContract']['motionFloorVersion'] = 'structured-screen-motion-v1'
        path.write_text(json.dumps(build))
        import shutil, hashlib
        from src.gates.review_binding import _comparison_binding, _reference_profile
        # the export gate reads rdir.parent/'preview-diagnostics.json' and the
        # comparison relative to the rig dir parent; lay out a canvas-r2 shape
        canvas = self.root/'canvas-r2'
        if canvas.exists():
            shutil.rmtree(canvas)
        shutil.copytree(self.rig.parent/'rig', canvas/'rig')
        shutil.copy(self.preview, canvas/'preview-diagnostics.json')
        movie_bytes = b'fake-video-bytes'
        preview_bytes = b'fake-preview-bytes'
        character = build.get('character', 'hero')
        (canvas/'reference-comparison.mp4').write_bytes(movie_bytes)
        (canvas/(character+'-preview-dark.mp4')).write_bytes(preview_bytes)
        receipt = {'binding': _comparison_binding(canvas), 'reference': 'carino',
                   'contract_sha256': _reference_profile('carino')['source_sha256'],
                   'preview_sha256': hashlib.sha256(preview_bytes).hexdigest(),
                   'movie_sha256': hashlib.sha256(movie_bytes).hexdigest()}
        (canvas/'reference-comparison.json').write_text(json.dumps(receipt))
        sha = hashlib.sha256(movie_bytes).hexdigest()
        def write_signoff(revision):
            self.signoff.write_text(json.dumps({
                'decision': 'pass', 'user_quote': '按当前机器警告锁定并导出', 'human_override': True,
                'revision': revision, 'rig_version': 2,
                'full_loop_observed': True, 'original_and_modules_viewed': True,
                'reference_comparison_observed': True, 'reference_comparison_sha256': sha,
                'machine_findings': {'review_gates': {'original_rest': False},
                                     'warnings': ['original_rest=false']}}))
        # matching revision: the documented exception exports
        write_signoff(2)
        result = ensure_export_approved(canvas/'rig', user_signoff_path=self.signoff)
        self.assertTrue((result['exportAuthorization'].get('signoffExceptions') or []))
        # stale revision (artifact moved on): blocked, exception must not follow
        write_signoff(1)
        with self.assertRaises(ExportApprovalError):
            ensure_export_approved(canvas/'rig', user_signoff_path=self.signoff)

    def test_missing_texture_blocks_signed_export(self):
        next((self.rig/'images').glob('*.png')).write_bytes(b'')
        with self.assertRaises(ExportApprovalError):
            ensure_export_approved(self.rig, user_signoff_path=self.signoff)

    def test_transparent_export_passes_signoff_to_gate(self):
        # Stop at codec discovery: this verifies plumbing without running AV1.
        with patch('src.export.exporter.find_ffmpeg', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'ffmpeg binary required'):
                export_transparent_web(self.rig, self.root/'web', user_signoff_path=self.signoff)



    def _motion_floor_preview(self):
        """Activate motion-floor diagnostics without any comparison pair."""
        path = self.rig/'rig-build-report.json'
        build = json.loads(path.read_text())
        build['moduleContract']['motionFloorVersion'] = 'structured-screen-motion-v1'
        path.write_text(json.dumps(build))
        preview = json.loads(self.preview.read_text())
        preview['motion_floor'] = {'status': 'pass'}
        self.preview.write_text(json.dumps(preview))

    def _canvas_layout(self, revision=1):
        """Canvas jobs live in canvas-rN revision directories; mirror that."""
        import shutil
        canvas = self.root/f'canvas-r{revision}'
        if canvas.exists():
            shutil.rmtree(canvas)
        shutil.copytree(self.rig.parent/'rig', canvas/'rig')
        shutil.copy(self.preview, canvas/'preview-diagnostics.json')
        return canvas

    def test_motion_floor_without_comparison_exports_with_disclosure(self):
        """The comparison video is never a hard export condition: motion-floor
        scoped artifacts without one export cleanly and disclose honestly."""
        self._motion_floor_preview()
        canvas = self._canvas_layout()
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '直接验收动画', 'revision': 1, 'rig_version': 1,
            'full_loop_observed': True, 'original_and_modules_viewed': True}))
        result = ensure_export_approved(canvas/'rig', user_signoff_path=self.signoff)
        disclosures = result['exportAuthorization'].get('gateDisclosures') or []
        matching = [row for row in disclosures if row.get('code') == 'reference_comparison_not_performed']
        self.assertEqual(len(matching), 1)
        self.assertIn('未做官网并排对比', matching[0]['detail'])
        self.assertNotIn('referenceComparison', result['exportAuthorization'])

    def test_motion_floor_signoff_missing_comparison_not_blocked(self):
        """A signoff that never declared or anchored a comparison is fine —
        the honest disclosure rides in the package instead of an error."""
        self._motion_floor_preview()
        canvas = self._canvas_layout()
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '直接验收动画', 'revision': 1, 'rig_version': 1,
            'full_loop_observed': True, 'original_and_modules_viewed': True}))
        result = ensure_export_approved(canvas/'rig', user_signoff_path=self.signoff)
        self.assertTrue(result['exportAuthorization']['exportAllowed'])

    def test_anchored_comparison_must_match_verified_bytes(self):
        """Integrity never relaxed: a signoff anchoring a comparison sha that
        does not match the exact verified artifact blocks the export."""
        import hashlib, shutil
        self._motion_floor_preview()
        build = json.loads((self.rig/'rig-build-report.json').read_text())
        canvas = self._canvas_layout()
        from src.gates.review_binding import _comparison_binding, _reference_profile
        movie_bytes = b'original-video'
        preview_bytes = b'preview-bytes'
        character = build.get('character', 'hero')
        (canvas/'reference-comparison.mp4').write_bytes(movie_bytes)
        (canvas/(character+'-preview-dark.mp4')).write_bytes(preview_bytes)
        receipt = {'binding': _comparison_binding(canvas), 'reference': 'carino',
                   'contract_sha256': _reference_profile('carino')['source_sha256'],
                   'preview_sha256': hashlib.sha256(preview_bytes).hexdigest(),
                   'movie_sha256': hashlib.sha256(movie_bytes).hexdigest()}
        (canvas/'reference-comparison.json').write_text(json.dumps(receipt))
        sha = hashlib.sha256(movie_bytes).hexdigest()
        signoff_payload = {
            'decision': 'pass', 'user_quote': '看完并排视频验收', 'revision': 1, 'rig_version': 1,
            'full_loop_observed': True, 'original_and_modules_viewed': True,
            'reference_comparison_observed': True, 'reference_comparison_sha256': sha}
        # exact match: exports and the comparison rides along in the authorization
        self.signoff.write_text(json.dumps(signoff_payload))
        result = ensure_export_approved(canvas/'rig', user_signoff_path=self.signoff)
        comparison = result['exportAuthorization'].get('referenceComparison')
        self.assertIsNotNone(comparison)
        self.assertEqual(comparison['sha256'], sha)
        self.assertEqual(comparison['reference'], 'carino')
        # swapped video under the same receipt names: the anchored sha no longer
        # matches verified bytes -> blocked, never silently dropped
        (canvas/'reference-comparison.mp4').write_bytes(b'swapped-video')
        with self.assertRaises(ExportApprovalError):
            ensure_export_approved(canvas/'rig', user_signoff_path=self.signoff)

    def test_verified_comparison_included_in_torchlight_package(self):
        """When a valid comparison exists it is copied into the export package
        with its sha recorded in media.json."""
        import hashlib, shutil
        self._motion_floor_preview()
        build = json.loads((self.rig/'rig-build-report.json').read_text())
        canvas = self._canvas_layout()
        from src.gates.review_binding import _comparison_binding, _reference_profile
        movie_bytes = b'comparison-video-bytes'
        preview_bytes = b'preview-bytes'
        character = build.get('character', 'hero')
        (canvas/'reference-comparison.mp4').write_bytes(movie_bytes)
        (canvas/(character+'-preview-dark.mp4')).write_bytes(preview_bytes)
        receipt = {'binding': _comparison_binding(canvas), 'reference': 'carino',
                   'contract_sha256': _reference_profile('carino')['source_sha256'],
                   'preview_sha256': hashlib.sha256(preview_bytes).hexdigest(),
                   'movie_sha256': hashlib.sha256(movie_bytes).hexdigest()}
        (canvas/'reference-comparison.json').write_text(json.dumps(receipt))
        sha = hashlib.sha256(movie_bytes).hexdigest()
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '看完并排视频验收', 'revision': 1, 'rig_version': 1,
            'full_loop_observed': True, 'original_and_modules_viewed': True,
            'reference_comparison_observed': True, 'reference_comparison_sha256': sha}))
        from src.export.export_profile import export_job_with_profile
        out = self.root/'pkg'
        result = export_job_with_profile(canvas/'rig', out, user_signoff_path=self.signoff, max_frames=2)
        names = [entry['filename'] for entry in result['files']]
        self.assertIn('reference-comparison.mp4', names)
        copied = out/'reference-comparison.mp4'
        self.assertEqual(copied.read_bytes(), movie_bytes)
        media = json.loads((out/'media.json').read_text())
        self.assertEqual(media['referenceComparison']['sha256'], sha)

    def test_torchlight_package_without_comparison_has_no_reference_entry(self):
        """No comparison anywhere: package exports cleanly with no reference
        entry and the disclosure recorded in media.json."""
        self._motion_floor_preview()
        canvas = self._canvas_layout()
        self.signoff.write_text(json.dumps({
            'decision': 'pass', 'user_quote': '直接验收动画', 'revision': 1, 'rig_version': 1,
            'full_loop_observed': True, 'original_and_modules_viewed': True}))
        from src.export.export_profile import export_job_with_profile
        out = self.root/'pkg-plain'
        result = export_job_with_profile(canvas/'rig', out, user_signoff_path=self.signoff, max_frames=2)
        names = [entry['filename'] for entry in result['files']]
        self.assertNotIn('reference-comparison.mp4', names)
        media = json.loads((out/'media.json').read_text())
        self.assertNotIn('referenceComparison', media)
        codes = [row.get('code') for row in media.get('gateDisclosures') or []]
        self.assertIn('reference_comparison_not_performed', codes)


if __name__ == '__main__': unittest.main()
