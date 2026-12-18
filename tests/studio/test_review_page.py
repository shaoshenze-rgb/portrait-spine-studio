import hashlib
import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.canvas_to_spine import run_preview
from src.studio.character_motion_defaults import merge_saved_motion_tweaks
from src.studio.review_job import register_review_production
from src.studio.server import StudioJobManager
from src.studio.signoff_recheck import format_hard_check_failure, hard_check_failures
from tests.studio import test_canvas_studio_flow as flow
from tests.studio.test_fast_motion_tweak import wait_state


def wait_signoff(manager, job_id, timeout=30):
    """Poll the asynchronous signoff worker to its terminal state."""
    return wait_state(manager, job_id, 'signoff_state', timeout)


def wait_tweak(manager, job_id, timeout=30):
    """Poll the asynchronous tweak worker to its terminal state."""
    return wait_state(manager, job_id, 'tweak_state', timeout)


class HardCheckFailureTests(unittest.TestCase):
    def test_ready_label_requires_a_local_studio_page(self):
        from src.gates.human_preview import READY_LABEL, review_ready_label
        self.assertEqual(review_ready_label('http://127.0.0.1:8765/?job=3bb1224249c1'), READY_LABEL)
        self.assertEqual(review_ready_label('http://127.0.0.1/?batch=b_20261207_demo'), READY_LABEL)
        for blocked in (None, '', '待用户审核', 'http://127.0.0.1:8765/',
                        'http://10.0.0.8:8765/?job=abc', 'http://127.0.0.1:8765/?job=abc&x=1',
                        '/?job=abc', 'http://127.0.0.1:8765/jobs/abc'):
            self.assertIsNone(review_ready_label(blocked), blocked)

    def test_failure_text_names_the_gate_and_place(self):
        # Canonical hard failures are the H1-H5 reds. A rigid deformation is
        # the H4 motion-integrity gate, carrying the measured part/time/bbox.
        failures = hard_check_failures({
            'dynamic_checks': {'new_gap': {'area_px': 12, 'time': 4.0, 'bbox': [1, 2, 3, 4]},
                               'rigid_max_singular_deviation': 0.5,
                               'rigid_max_singular_where': {'part': 'blade', 'time': 0.5, 'bbox': [6, 4, 18, 10]}},
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'loop_seam_max_diff': 0,
            'original_rest_composite_diff': {'maxRGBA': 0, 'pixelsOver2': 0},
            'files': {'rig/hero.spine.json': {}},
            'cleanup': {'warnings': []},
        })
        self.assertEqual([item['gate'] for item in failures], ['H4_motion_integrity'])
        text = format_hard_check_failure(failures)
        self.assertIn('机器检查未通过，本次不能通过验收。', text)
        self.assertIn('运动成立', text)
        self.assertIn('t=0.5s', text)
        self.assertIn('[6, 4, 18, 10]', text)


class ReviewPageTests(unittest.TestCase):
    def setUp(self):
        self.host = flow.CanvasStudioFlowTests()
        self.host.setUp()
        self.addCleanup(self.host.doCleanups)

    def _record_evidence_digests(self, destination):
        """Bind diagnostics digests to the current on-disk evidence files,
        mirroring what a real production publish records."""
        from src.studio.signoff_recheck import _motion_evidence_files, _sha256_file
        diagnostics_path = destination / 'preview-diagnostics.json'
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        parts_dir = Path(diagnostics['parts_dir'])
        evidence = {}
        for name, file in _motion_evidence_files(destination, parts_dir, character='sample').items():
            if file.is_file() and not file.is_symlink():
                evidence[name] = _sha256_file(file)
        diagnostics['motion_evidence_sha256'] = evidence
        diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        return evidence

    def test_remeasure_refreshes_derived_digests_when_all_hard_gates_pass(self):
        """Cross-version registration: the recorded seam/stress digests belong
        to bytes a newer render no longer reproduces exactly. A recheck whose
        hard gates pass must republish the re-derived sheets atomically and
        refresh their digests instead of locking the chain forever."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        recorded = self._record_evidence_digests(destination)
        # Simulate cross-version drift: the recorded digests no longer match
        # the files a fresh render produces.
        diagnostics_path = destination / 'preview-diagnostics.json'
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        diagnostics['motion_evidence_sha256']['seam'] = '0' * 64
        diagnostics['motion_evidence_sha256']['stress_150'] = '0' * 64
        diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        result = remeasure_canvas_diagnostics(destination)
        evidence = result.get('motion_evidence_sha256') or {}
        for name, filename in (('seam', 'seam-worst-crops.jpg'), ('stress_150', 'stress-150-frame.jpg')):
            current = hashlib.sha256((destination / filename).read_bytes()).hexdigest()
            self.assertEqual(evidence.get(name), current, name)
        self.assertEqual(evidence.get('spec'), recorded.get('spec'))
        self.assertEqual(evidence.get('build'), recorded.get('build'))
        self.assertFalse(list(destination.glob('.remeasure-staging-*')))

    def test_failed_remeasure_never_pollutes_registered_evidence_files(self):
        """A recheck with failing hard gates must leave the original evidence
        bytes untouched and must not refresh the derived digests."""
        from src.studio import signoff_recheck
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        recorded = self._record_evidence_digests(destination)
        seam_before = (destination / 'seam-worst-crops.jpg').read_bytes()
        stress_before = (destination / 'stress-150-frame.jpg').read_bytes()

        def failing_floor(*args, **kwargs):
            return {'status': 'fail', 'issues': [{'code': 'category_below_floor'}],
                    'categories': {}, 'structure_checked': True}

        diagnostics_path = destination / 'preview-diagnostics.json'
        base_diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        base_diagnostics['motion_floor'] = {'status': 'pass'}
        diagnostics_path.write_text(json.dumps(base_diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        with patch('src.gates.motion_floor.inspect_motion_floor', side_effect=failing_floor):
            result = signoff_recheck.remeasure_canvas_diagnostics(destination)
        self.assertEqual((result.get('motion_floor') or {}).get('status'), 'fail')
        self.assertEqual((destination / 'seam-worst-crops.jpg').read_bytes(), seam_before)
        self.assertEqual((destination / 'stress-150-frame.jpg').read_bytes(), stress_before)
        evidence = result.get('motion_evidence_sha256') or {}
        self.assertEqual(evidence.get('seam'), recorded.get('seam'))
        self.assertEqual(evidence.get('stress_150'), recorded.get('stress_150'))
        self.assertFalse(list(destination.glob('.remeasure-staging-*')))

    def test_tampered_spine_json_fails_closed_even_when_visually_identical(self):
        """The spine json is what the renderer loads. A whitespace-only byte
        edit produces identical renders, so without a digest anchor the
        tampering would slip through the recheck entirely. The recorded spine
        digest must fail closed before anything is re-derived or re-signed."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        recorded = self._record_evidence_digests(destination)
        self.assertIn('spine', recorded, '首次发布必须锚定骨骼文件摘要')
        seam_before = (destination / 'seam-worst-crops.jpg').read_bytes()
        build = json.loads((destination / 'rig' / 'rig-build-report.json').read_text(encoding='utf-8'))
        spine_path = destination / 'rig' / build['spineFile']
        spine = json.loads(spine_path.read_text(encoding='utf-8'))
        spine_path.write_text(json.dumps(spine, indent=2) + '\n', encoding='utf-8')
        with self.assertRaises(ValueError) as raised:
            remeasure_canvas_diagnostics(destination)
        self.assertIn('spine', str(raised.exception))
        self.assertEqual((destination / 'seam-worst-crops.jpg').read_bytes(), seam_before)
        self.assertFalse(list(destination.glob('.remeasure-staging-*')))

    def test_missing_spine_digest_fails_closed(self):
        """A diagnostics file whose evidence chain never recorded the spine
        digest must fail closed: the anchor cannot be presumed or silently
        filled at recheck time."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        self._record_evidence_digests(destination)
        diagnostics_path = destination / 'preview-diagnostics.json'
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        diagnostics['motion_evidence_sha256'].pop('spine', None)
        diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        with self.assertRaises(ValueError) as raised:
            remeasure_canvas_diagnostics(destination)
        self.assertIn('spine', str(raised.exception))

    def test_remeasure_never_resigns_stale_stress_frame_without_fresh_render(self):
        """stress-150-frame.jpg only exists when this round produced a worst
        frame. When it does not, the old file must never earn a fresh digest:
        its digest entry is dropped so the strict verifier keeps failing
        closed on stale or tampered bytes instead of re-blessing them."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        recorded = self._record_evidence_digests(destination)
        stress_path = destination / 'stress-150-frame.jpg'
        if stress_path.is_file():
            stress_path.write_bytes(stress_path.read_bytes() + b'tampered')
        with patch('src.gates.preview_diagnostics.inspect_dynamic', side_effect=self._dynamic_without_stress_frame()):
            result = remeasure_canvas_diagnostics(destination)
        evidence = result.get('motion_evidence_sha256') or {}
        if stress_path.is_file():
            current = hashlib.sha256(stress_path.read_bytes()).hexdigest()
            self.assertNotEqual(evidence.get('stress_150'), current,
                                '本轮未生成的旧 stress 图绝不能获得新摘要')
        self.assertNotIn('stress_150', evidence)
        self.assertEqual(evidence.get('spine'), recorded.get('spine'))

    def _dynamic_without_stress_frame(self):
        """inspect_dynamic variant that reproduces the seam sheet but writes
        no stress-150-frame.jpg, mimicking a round without any worst frame."""
        from src.gates import preview_diagnostics
        real = preview_diagnostics.inspect_dynamic

        def wrapper(renderer, frames, original, out, **kwargs):
            report = real(renderer, frames, original, out, **kwargs)
            stress = Path(out) / 'stress-150-frame.jpg'
            if stress.is_file():
                stress.unlink()
            return report
        return wrapper

    def test_failed_publish_rolls_back_every_replaced_evidence_file(self):
        """Derived artifacts and diagnostics publish as one rollback-capable
        unit: if any replacement fails mid-publish, the original bytes are
        restored and the recorded digests stay untouched."""
        import os as publish_os
        from src.studio import signoff_recheck
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        recorded = self._record_evidence_digests(destination)
        seam_before = (destination / 'seam-worst-crops.jpg').read_bytes()
        layers_before = (destination / 'all-layers-sheet.jpg').read_bytes()
        diagnostics_before = (destination / 'preview-diagnostics.json').read_bytes()
        original_replace = publish_os.replace
        calls = []

        def failing_replace(source, target, *args, **kwargs):
            calls.append(Path(target).name)
            if len(calls) == 3:
                raise OSError('simulated disk failure')
            return original_replace(source, target, *args, **kwargs)

        with patch.object(signoff_recheck.os, 'replace', side_effect=failing_replace), \
                self.assertRaises(OSError):
            signoff_recheck.remeasure_canvas_diagnostics(destination)
        self.assertEqual((destination / 'seam-worst-crops.jpg').read_bytes(), seam_before,
                         '已替换的 seam 图必须回滚到原字节')
        self.assertEqual((destination / 'all-layers-sheet.jpg').read_bytes(), layers_before)
        self.assertEqual((destination / 'preview-diagnostics.json').read_bytes(), diagnostics_before,
                         '诊断文件必须保持发布前内容')
        evidence = json.loads((destination / 'preview-diagnostics.json').read_text())['motion_evidence_sha256']
        self.assertEqual(evidence.get('seam'), recorded.get('seam'))
        self.assertFalse(list(destination.glob('.remeasure-staging-*')))

    def test_missing_immutable_digests_fail_closed_even_when_file_is_tampered(self):
        """Removing an immutable digest entry must never open a hole: the
        recheck requires the complete chain (plan/parts/spec/build/spine),
        so a registration missing any of these anchors fails closed before
        the tampered bytes could be judged as if they were the originals."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        recorded = self._record_evidence_digests(destination)
        self.assertIn('plan', recorded)
        self.assertIn('parts', recorded)
        diagnostics_path = destination / 'preview-diagnostics.json'
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        diagnostics['motion_evidence_sha256'].pop('plan', None)
        diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        (destination / 'motion-plan.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(ValueError) as raised:
            remeasure_canvas_diagnostics(destination)
        self.assertIn('plan', str(raised.exception))
        # parts 锚点同样不可缺：摘要在而文件被改写 → 摘要不匹配 fail。
        self._record_evidence_digests(destination)
        parts_dir = Path(json.loads(diagnostics_path.read_text(encoding='utf-8'))['parts_dir'])
        (parts_dir / 'parts.json').write_bytes((parts_dir / 'parts.json').read_bytes() + b' ')
        with self.assertRaises(ValueError) as raised:
            remeasure_canvas_diagnostics(destination)
        self.assertIn('parts', str(raised.exception))

    def test_rebind_drops_receipt_when_destination_content_differs(self):
        """Rebinding may only re-anchor the exact bytes the reviewer watched.
        A destination copy whose movie/preview/rig content differs from the
        source receipt must lose both comparison files instead of gaining a
        valid receipt over content nobody reviewed."""
        import shutil
        from src.gates.review_binding import rebind_reference_comparison, verify_reference_comparison
        _, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        source = Path(internal['canvas_output'])
        self._write_valid_reference_comparison(source)
        verify_reference_comparison(source)
        destination = self.host.root / 'rebind-dest'
        shutil.copytree(source, destination)
        # 目标副本的视频在拷贝后被改动：重绑必须丢弃 receipt 而不是为新内容发证。
        (destination / 'reference-comparison.mp4').write_bytes(b'different-bytes')
        self.assertFalse(rebind_reference_comparison(source, destination))
        self.assertFalse((destination / 'reference-comparison.json').exists())
        self.assertFalse((destination / 'reference-comparison.mp4').exists())

    def test_symlinked_evidence_target_never_overwrites_external_file_on_publish(self):
        """A symlinked derived-evidence target is refused before any publish
        step, so neither replacement nor rollback can follow the link and
        overwrite the external file it points at."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        self._record_evidence_digests(destination)
        sentinel = self.host.root / 'external-sentinel.bin'
        sentinel.write_bytes(b'external-original')
        seam = destination / 'seam-worst-crops.jpg'
        seam.unlink()
        seam.symlink_to(sentinel)
        with self.assertRaises(ValueError) as raised:
            remeasure_canvas_diagnostics(destination)
        self.assertIn('符号链接', str(raised.exception))
        self.assertEqual(sentinel.read_bytes(), b'external-original')

    def test_registration_anchors_parts_digest_to_contour_backed_material(self):
        """The parts digest must anchor the manifest the recheck actually
        reads: contour-backing material wins over prepared/parts. Registering
        a contour-backed production whose source diagnostics lack the parts
        digest must anchor the backed manifest, and the first recheck must
        pass the digest gate instead of failing closed on the wrong file."""
        import shutil
        from src.studio.signoff_recheck import final_material_parts_dir, remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        origin = Path(internal['canvas_output'])
        production = self.host.root / 'contour-backed-production'
        shutil.copytree(origin, production)
        prepared = production / 'prepared' / 'parts'
        if not (prepared / 'parts.json').is_file():
            prepared = production / 'parts'
        backed = production / 'contour-backing' / 'material'
        backed.mkdir(parents=True)
        # The contour-backed manifest differs in bytes from the prepared one:
        # anchoring the wrong file must be detectable. Manifest entries that
        # already live elsewhere are rewritten to self-contained copies so the
        # backed directory behaves like a real final material directory.
        material = json.loads((prepared / 'parts.json').read_text(encoding='utf-8'))
        material['contour_backed'] = True
        for item in material.get('parts', []):
            source_image = (prepared / item['image']).resolve()
            target_image = backed / Path(item['image']).name
            item['image'] = target_image.name
            if source_image.is_file() and source_image != target_image.resolve() and not target_image.exists():
                shutil.copy2(source_image, target_image)
        (backed / 'parts.json').write_text(json.dumps(material, ensure_ascii=False, indent=2), encoding='utf-8')
        # Legacy diagnostics without the parts anchor.
        diagnostics_path = production / 'preview-diagnostics.json'
        diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        (diagnostics.get('motion_evidence_sha256') or {}).pop('parts', None)
        diagnostics['motion_evidence_sha256'] = {
            key: value for key, value in (diagnostics.get('motion_evidence_sha256') or {}).items() if key != 'parts'}
        diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
        other = self.host.root / 'review-studio-backed'
        registered = register_review_production(StudioJobManager(other), production,
                                                character=internal['character'])
        copied = other / registered['job_id'] / 'canvas-r1'
        self.assertEqual(final_material_parts_dir(copied), copied / 'contour-backing' / 'material')
        evidence = json.loads((copied / 'preview-diagnostics.json').read_text())['motion_evidence_sha256']
        expected = hashlib.sha256((copied / 'contour-backing' / 'material' / 'parts.json').read_bytes()).hexdigest()
        self.assertEqual(evidence.get('parts'), expected, 'parts 摘要必须锚定轮廓补底材质清单')
        self.assertNotEqual(evidence.get('parts'),
                            hashlib.sha256((copied / 'prepared' / 'parts' / 'parts.json').read_bytes()).hexdigest()
                            if (copied / 'prepared' / 'parts' / 'parts.json').is_file() else '',
                            '绝不能锚定 prepared 清单')
        # 证据链完整时首次重测不应因 parts 摘要 fail-closed（其他门可能不过，
        # 但绝不能是「parts 摘要不一致」）。
        try:
            remeasure_canvas_diagnostics(copied)
        except ValueError as exc:
            self.assertNotIn('parts', str(exc), str(exc))

    def test_registration_anchors_spinefile_not_character_named_spine(self):
        """The spine digest anchors the file named by the immutable build
        report, never one derived from the character name. A production whose
        spineFile differs from '<character>.spine.json' must register cleanly
        and anchor the digest to the report's file."""
        import shutil
        from src.studio.signoff_recheck import _spine_evidence_file
        _, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        origin = Path(internal['canvas_output'])
        character = internal['character']
        production = self.host.root / 'renamed-spine-production'
        shutil.copytree(origin, production)
        build_path = production / 'rig' / 'rig-build-report.json'
        build = json.loads(build_path.read_text(encoding='utf-8'))
        old_name = build['spineFile']
        new_name = 'renamed-rig.spine.json'
        self.assertNotEqual(new_name, old_name)
        (production / 'rig' / old_name).rename(production / 'rig' / new_name)
        build['spineFile'] = new_name
        build_path.write_text(json.dumps(build), encoding='utf-8')
        other = self.host.root / 'review-studio-renamed'
        registered = register_review_production(StudioJobManager(other), production, character=character)
        copied = other / registered['job_id'] / 'canvas-r1'
        evidence = json.loads((copied / 'preview-diagnostics.json').read_text())['motion_evidence_sha256']
        expected = hashlib.sha256((copied / 'rig' / new_name).read_bytes()).hexdigest()
        self.assertEqual(evidence.get('spine'), expected)
        self.assertEqual(_spine_evidence_file(copied), copied / 'rig' / new_name)

    def test_tampered_rig_inputs_fail_closed_without_overwriting_evidence(self):
        """Tampering with immutable rig inputs (spec/build/plan/parts) must
        keep failing closed — the derived-evidence relaxation never applies
        to inputs — and must not rewrite the evidence sheets."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        _path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        self._record_evidence_digests(destination)
        seam_before = (destination / 'seam-worst-crops.jpg').read_bytes()
        spec_path = destination / 'rig-spec' / 'rig-spec.json'
        spec = json.loads(spec_path.read_text(encoding='utf-8'))
        spec['duration'] = float(spec.get('duration') or 8) + 0.5
        spec_path.write_text(json.dumps(spec), encoding='utf-8')
        with self.assertRaises(ValueError) as raised:
            remeasure_canvas_diagnostics(destination)
        self.assertIn('证据摘要', str(raised.exception))
        self.assertEqual((destination / 'seam-worst-crops.jpg').read_bytes(), seam_before)
        self.assertFalse(list(destination.glob('.remeasure-staging-*')))

    def _write_valid_reference_comparison(self, revision):
        """Write a comparison pair whose receipt actually verifies at `revision`."""
        from src.gates.review_binding import _comparison_binding, _reference_profile
        movie = revision / 'reference-comparison.mp4'
        movie.write_bytes(b'cmp')
        build = json.loads((revision / 'rig' / 'rig-build-report.json').read_text())
        preview = revision / (build['character'] + '-preview-dark.mp4')
        receipt = {'binding': _comparison_binding(revision), 'reference': 'carino',
                   'contract_sha256': _reference_profile('carino')['source_sha256'],
                   'preview_sha256': hashlib.sha256(preview.read_bytes()).hexdigest(),
                   'movie_sha256': hashlib.sha256(movie.read_bytes()).hexdigest()}
        (revision / 'reference-comparison.json').write_text(json.dumps(receipt), encoding='utf-8')

    def test_register_review_production_copies_preview_videos_and_reference_comparison(self):
        """Registered productions must carry every evidence file the recorded
        digests reference: the dark/light preview videos and the bound
        reference-comparison pair when present. The receipt is identity-bound,
        so registration must rebind it to the new job/revision: a valid source
        receipt must keep verifying at the destination, and a stale one must
        be dropped rather than carried as evidence that can never validate."""
        from src.gates.review_binding import verify_reference_comparison
        _, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        source = Path(internal['canvas_output'])
        character = internal['character']
        self.assertTrue((source / f'{character}-preview-dark.mp4').is_file())
        self.assertTrue((source / f'{character}-preview-light.mp4').is_file())
        # A production that went through the reference comparison carries the pair.
        self._write_valid_reference_comparison(source)
        verify_reference_comparison(source)
        other = self.host.root / 'review-studio-videos'
        registered = register_review_production(StudioJobManager(other), source, character=character)
        copied = other / registered['job_id'] / 'canvas-r1'
        self.assertEqual((copied / f'{character}-preview-dark.mp4').read_bytes(),
                         (source / f'{character}-preview-dark.mp4').read_bytes())
        self.assertEqual((copied / f'{character}-preview-light.mp4').read_bytes(),
                         (source / f'{character}-preview-light.mp4').read_bytes())
        self.assertTrue((copied / 'reference-comparison.json').is_file())
        self.assertEqual((copied / 'reference-comparison.mp4').read_bytes(), b'cmp')
        # The rebound receipt must actually validate against the copy's own identity.
        verify_reference_comparison(copied)

    def test_register_review_production_drops_stale_reference_comparison_receipt(self):
        """A source receipt that no longer verifies (rig changed after the
        comparison was recorded) is dropped at registration, never carried as
        evidence that can never validate: the reviewer must regenerate it."""
        from src.gates.review_binding import ExportApprovalError, verify_reference_comparison
        _, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        source = Path(internal['canvas_output'])
        character = internal['character']
        self._write_valid_reference_comparison(source)
        # Stale receipt: mutate a texture after the comparison was bound.
        texture = next((source / 'rig' / 'images').glob('*.png'))
        texture.write_bytes(texture.read_bytes() + b'tampered')
        with self.assertRaises(ExportApprovalError):
            verify_reference_comparison(source)
        other = self.host.root / 'review-studio-stale'
        registered = register_review_production(StudioJobManager(other), source, character=character)
        copied = other / registered['job_id'] / 'canvas-r1'
        self.assertFalse((copied / 'reference-comparison.json').is_file())
        self.assertFalse((copied / 'reference-comparison.mp4').is_file())

    def test_signoff_reruns_hard_checks_and_refuses_without_a_record(self):
        path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])

        def fail_remeasure(canvas_output, base=None):
            diagnostics = json.loads(json.dumps(base)) if isinstance(base, dict) else json.loads(
                (Path(canvas_output) / 'preview-diagnostics.json').read_text())
            # Canonical red trigger: a high-confidence foreground-order
            # inversion is the H2 ownership hard gate. Ownership evidence is
            # intake evidence and survives remeasurement, unlike legacy gates
            # which no longer adjudicate under the merged stage-1 contract.
            diagnostics['ownership'] = {'foreground_order_inversions': [
                {'confidence': 'high', 'lower': 'body', 'higher': 'head', 'lower_wins': 400}]}
            diagnostics.setdefault('cleanup', {'warnings': []})
            return diagnostics

        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', fail_remeasure):
            status, body = self.host.post(path + '/user-signoff', {
                'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        # The pixel remeasure runs in the background: submission succeeds and
        # the machine verdict arrives asynchronously in signoff_state.
        self.assertEqual(status, 200, body)
        state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'failed')
        self.assertIn('机器检查未通过，本次不能通过验收。', state['error'])
        self.assertIn('归属纯度', state['error'], state['error'])
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertFalse(self.host.manager._jobs[job['job_id']].get('canvas_signoff'))
        # The canonical verdict names exactly the H2 ownership gate for this
        # red — the worker's plain-language copy must describe the same verdict.
        measured = fail_remeasure(destination)
        self.assertEqual(hard_check_failures(measured)[0]['gate'], 'H2_ownership_purity')

    def test_register_review_job_keeps_the_source_spine_and_exposes_live_layers(self):
        _, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        source = Path(internal['canvas_output'])
        spine = source / 'rig' / f"{internal['character']}.spine.json"
        before = hashlib.sha256(spine.read_bytes()).hexdigest()
        other = self.host.root / 'review-studio'
        registered = register_review_production(StudioJobManager(other), source, character=internal['character'])
        self.assertEqual(hashlib.sha256(spine.read_bytes()).hexdigest(), before)
        self.assertTrue(registered['canvas_mode'])
        self.assertTrue(registered['canvas_live_rig_url'])
        self.assertTrue(any(row.get('motion_adjustable') for row in registered['canvas_layers']))
        copied = other / registered['job_id'] / 'canvas-r1' / 'rig' / spine.name
        self.assertEqual(hashlib.sha256(copied.read_bytes()).hexdigest(), before)
        self.assertFalse((other / registered['job_id'] / 'canvas-r1' / 'user-signoff.json').exists())
        self.assertFalse(registered['canvas_signed'])

    def test_adjusted_amplitude_is_reused_on_the_next_preview(self):
        path, _, job = self.host.preview_fixture()
        status, job = self.host.post(path + '/layer-tweaks', {
            'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'],
            'modules': {'head': {'motion_ratio': 0.8}}, 'global_motion_scale': 1})
        self.assertEqual(status, 200, job)
        state = wait_tweak(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'done', state.get('error'))
        out = self.host.root / 'rework-preview'
        character = self.host.manager._jobs[job['job_id']]['character']
        run_preview(self.host.parts, self.host.planpath, out, evidence_root=self.host.root, character=character,
                    cleanup=True, motion_defaults_dir=self.host.manager.work_dir)
        spec = json.loads((out / 'rig-spec' / 'rig-spec.json').read_text())
        self.assertEqual(spec['canvas_motion_ratios']['head'], 0.8)
        self.assertEqual(spec['canvas_motion_requests']['head'], 0.8)
        other = self.host.root / 'other-work'
        untouched = merge_saved_motion_tweaks(self.host.parts, json.loads(self.host.planpath.read_text()), None,
                                              other, character=character)
        self.assertIsNone(untouched)
        overridden = merge_saved_motion_tweaks(
            self.host.parts, json.loads(self.host.planpath.read_text()),
            {'modules': {'head': {'motion_ratio': 1.2}}}, self.host.manager.work_dir, character=character)
        self.assertEqual(overridden['modules']['head']['motion_ratio'], 1.2)
        foreign = merge_saved_motion_tweaks(self.host.parts, json.loads(self.host.planpath.read_text()), None,
                                            self.host.manager.work_dir, character='someone-else')
        self.assertIsNone(foreign)

    def test_lock_and_batch_lock_rerun_hard_checks_before_signoff(self):
        path, _, job = self.host.preview_fixture()
        external, batch_id, item_id = self.host.make_external_batch(job)
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])

        def fail_remeasure(canvas_output, base=None):
            diagnostics = json.loads(json.dumps(base)) if isinstance(base, dict) else {}
            diagnostics['ownership'] = {'foreground_order_inversions': [
                {'confidence': 'high', 'lower': 'body', 'higher': 'head', 'lower_wins': 400}]}
            diagnostics.setdefault('cleanup', {'warnings': []})
            return diagnostics

        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', fail_remeasure):
            status, body = self.host.post(path + '/lock', {
                'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
            self.assertEqual(status, 409, body)
            self.assertEqual(body['errorCode'], 'HARD_CHECK_FAILED')
            batch_status, batch_body = self.host.post(
                f'/api/batches/{batch_id}/items/{item_id}/lock',
                {'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(batch_status, 409, batch_body)
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertFalse(self.host.manager._jobs[job['job_id']].get('locked'))
        self.assertFalse(external.get_item(batch_id, item_id).get('locked'))

    def test_low_motion_signoff_is_rejected(self):
        path, _, job = self.host.preview_fixture()
        modules = {row['driver_module']: {'motion_ratio': 0}
                   for row in job['canvas_layers'] if row.get('motion_adjustable')}
        status, job = self.host.post(path + '/layer-tweaks', {
            'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'],
            'modules': modules, 'global_motion_scale': 0})
        self.assertEqual(status, 200, job)
        tweak = wait_tweak(self.host.manager, job['job_id'])
        self.assertEqual(tweak['status'], 'done', tweak.get('error'))
        job = self.host.manager._public_view(self.host.manager._jobs[job['job_id']])
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        status, body = self.host.post(path + '/user-signoff', {
            'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        # A zero-motion preview cannot pass the machine recheck: the verdict
        # arrives asynchronously as a failed signoff_state.
        self.assertEqual(status, 200, body)
        state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'failed', state.get('error'))
        self.assertIn('机器检查未通过', state['error'])
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertFalse(self.host.manager._jobs[job['job_id']].get('canvas_signoff'))

    def test_advisory_backing_limit_is_disclosed_not_blocking(self):
        # Merged stage-1 contract: backing width overruns are L2 yellow
        # disclosures. They must never block sign-off, lock or export — the
        # user's review of the worst frames and the disclosure inside the
        # export package carry the finding.
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        diagnostics = internal['canvas_diagnostics']
        diagnostics['advisory'] = True
        diagnostics.setdefault('cleanup', {})['contour_backing'] = {
            'needs_review': [{'rear': 'body', 'front': 'head', 'required_width_px': 80}],
            'backing_todo': [{'rear': 'body', 'front': 'head', 'required_width_px': 80}],
            'advisory': True,
        }
        destination = Path(internal['canvas_output'])
        approval = {'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}
        status, body = self.host.post(path + '/user-signoff', approval)
        self.assertEqual(status, 200, body)
        state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'done', state.get('error'))
        self.assertTrue((destination / 'user-signoff.json').exists())
        # A backing overrun must surface as a disclosure, never silently drop.
        from src.studio.signoff_recheck import export_disclosures
        disclosures = export_disclosures(diagnostics)
        self.assertTrue(any('backing' in str(row.get('code')) for row in disclosures), disclosures)

    def test_p4_policy_cannot_fall_back_to_basic_checks(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        diagnostics = internal['canvas_diagnostics']
        diagnostics['review_policy'] = 'p4-pending-review'
        diagnostics.pop('general_rig_gates', None)
        destination = Path(internal['canvas_output'])
        status, body = self.host.post(path + '/user-signoff', {
            'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(status, 409, body)
        # A P4 pending-review diagnosis can never be signed off directly; the
        # fail-closed evidence validator names exactly that. HARD_CHECK_FAILED
        # remains acceptable when a canonical red fires first.
        self.assertIn(body.get('errorCode'),
                      ('SIGNOFF_GATE_EVIDENCE_REQUIRED', 'HARD_CHECK_FAILED', 'CONTOUR_BACKING_LIMIT'))
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertFalse(internal.get('canvas_signoff'))

    def test_recheck_failure_revokes_signoff_lock_and_export(self):
        import urllib.error
        import urllib.request
        path, _, job = self.host.preview_fixture()
        approval = {'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}
        status, signed = self.host.post(path + '/user-signoff', approval)
        self.assertEqual(status, 200, signed)
        state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'done', state.get('error'))
        status, locked = self.host.post(path + '/lock', approval)
        self.assertEqual(status, 200, locked)
        internal = self.host.manager._jobs[job['job_id']]
        export_dir = Path(internal['canvas_output']) / 'exports'
        export_dir.mkdir()
        artifact = export_dir / 'package.zip'
        artifact.write_bytes(b'package')
        rel = f"{job['job_id']}/{Path(internal['canvas_output']).name}/exports/package.zip"
        internal['exports'] = {'spine_package': {'files': [
            {'filename': 'package.zip', 'url': '/jobs/' + rel}]}}
        self.host.manager._persist_job_meta(internal)
        with urllib.request.urlopen(self.host.url + '/jobs/' + rel) as response:
            self.assertEqual(response.status, 200)
        diagnostics = internal['canvas_diagnostics']
        # Canonical red trigger: high-confidence ownership inversion (H2).
        # Legacy contour/backing mutations no longer revoke — backing width
        # overruns are L2 disclosures under the merged stage-1 contract.
        diagnostics['ownership'] = {'foreground_order_inversions': [
            {'confidence': 'high', 'lower': 'body', 'higher': 'head', 'lower_wins': 400}]}
        status, body = self.host.post(path + '/user-signoff', approval)
        # The submission is accepted; the canonical red verdict arrives in the
        # background worker and revokes the whole authorization chain.
        self.assertEqual(status, 200, body)
        state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'failed')
        self.assertIn('机器检查未通过，本次不能通过验收。', state['error'])
        self.assertIn('归属纯度', state['error'], state['error'])
        self.assertFalse((Path(internal['canvas_output']) / 'user-signoff.json').exists())
        self.assertFalse(internal.get('canvas_signoff'))
        self.assertFalse(internal.get('locked'))
        self.assertFalse(internal.get('exports'))
        self.assertFalse(artifact.exists())
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(self.host.url + '/jobs/' + rel)
        self.assertIn(raised.exception.code, (403, 404))

    def _passing_p4_diagnostics(self, base):
        diagnostics = json.loads(json.dumps(base))
        diagnostics['review_policy'] = 'p4-pending-review'
        diagnostics['motion_floor'] = {'status': 'pass', 'structure_checked': True,
                                        'independent_motion_groups': {'status': 'pass', 'review_moving_count': 2}}
        diagnostics['general_rig_gates'] = {
            'original_rest': True, 'independent_motion': True, 'no_gaps': True,
            'no_deformation': True, 'one_object_per_part': True, 'no_visible_effect_cut': None}
        diagnostics.pop('review_gates', None)
        return diagnostics

    def test_selfcheck_names_pending_gates_from_the_real_review(self):
        from src.gates.human_preview import general_rig_review_gates
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        measured = general_rig_review_gates({
            'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0},
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'cleanup': {'warnings': []},
            'original_material_composite_diff': {'maxRGBA': 0, 'pixelsOver2': 0},
            'original_rest_composite_diff': {'maxRGBA': 0, 'pixelsOver2': 0},
        }, grip_failures=[])
        self.assertIsNone(measured['no_gaps'])
        self.assertIsNone(measured['one_object_per_part'])
        self.assertIsNone(measured['no_visible_effect_cut'])
        internal['canvas_diagnostics']['general_rig_gates'] = measured
        status, body = self.host.post(path + '/general-rig-selfcheck', {
            'expected_rig_version': job['rig_version'], 'role': 'executor', 'reviewer': 'Ana',
            'frames': list(range(8)), 'full_loop_observed': True, 'seams_at_100_percent': True,
            'gates': {'no_visible_effect_cut': True}})
        self.assertEqual(status, 400, body)
        self.assertIn('no_gaps', body['message'])
        self.assertIn('one_object_per_part', body['message'])

    def test_unmeasured_p4_preview_shows_two_real_gates(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        diagnostics = internal['canvas_diagnostics']
        diagnostics['review_policy'] = 'p4-pending-review'
        diagnostics.pop('general_rig_gates', None)
        view = self.host.manager._human_preview_result(internal)
        self.assertIs(view['gates']['original_rest'], True)
        self.assertIn(view['gates']['independent_motion'], (True, False))
        for key in ('no_gaps', 'no_deformation', 'one_object_per_part', 'no_visible_effect_cut'):
            self.assertIsNone(view['gates'][key], key)
        self.assertEqual(view['unmeasured_gates'], ['no_gaps', 'no_deformation', 'one_object_per_part'])
        self.assertNotIn('no_visible_effect_cut', view['unmeasured_gates'])
        self.assertEqual(view['label'], '两项已测；三项签收时复测；一项待人工复核')
        self.assertFalse(view['passed'])

    def test_p4_signoff_remeasures_six_gates_on_the_fixture(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        diagnostics = internal['canvas_diagnostics']
        diagnostics['review_policy'] = 'p4-pending-review'
        diagnostics.pop('general_rig_gates', None)
        self.host.manager._persist_job_meta(internal)
        approval = {'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}
        status, body = self.host.post(path + '/user-signoff', approval)
        # A P4 pending-review diagnosis can never be signed off directly: the
        # fail-closed evidence validator rejects it synchronously, before any
        # pixel remeasure — cheap validation never waits for the background
        # worker, and no signoff worker starts at all.
        self.assertEqual(status, 409, body)
        self.assertIn(body.get('errorCode'), ('SIGNOFF_GATE_EVIDENCE_REQUIRED', 'HARD_CHECK_FAILED'), body)
        self.assertNotIn('缺少', body.get('message', ''))
        self.assertFalse((Path(internal['canvas_output']) / 'user-signoff.json').exists())
        self.assertEqual((internal.get('signoff_state') or {}).get('status'), None)
        # The strict remeasure — the same measurement the background worker
        # runs for a submission that passes cheap validation — always
        # recomputes the full six-gate evidence for a P4-policy preview, even
        # for this refused shape. The worker remeasures the job's stored
        # diagnostics as its base, so drive the identical measurement here.
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        remeasured = remeasure_canvas_diagnostics(Path(internal['canvas_output']),
                                                  base=json.loads(json.dumps(diagnostics)))
        gates = remeasured.get('general_rig_gates') or {}
        self.assertEqual(set(gates), {
            'original_rest', 'independent_motion', 'no_gaps', 'no_deformation',
            'one_object_per_part', 'no_visible_effect_cut'})
        failing = json.loads(json.dumps(remeasured))
        failing['original_rest_composite_diff'] = {'maxRGBA': 20, 'pixelsOver2': 4}
        failing.pop('general_rig_gates', None)
        from src.studio.signoff_recheck import apply_gate_contract
        report = json.loads((Path(internal['canvas_output']) / 'rig' / 'rig-build-report.json').read_text())
        report.setdefault('moduleContract', {})['generalRig'] = True
        apply_gate_contract(report, failing)
        self.assertIs(failing['general_rig_gates']['original_rest'], False)

    def test_p4_preview_records_both_reviews_before_signoff(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        diagnostics = internal['canvas_diagnostics']
        diagnostics['review_policy'] = 'p4-pending-review'
        diagnostics.pop('general_rig_gates', None)
        self.host.mark_contract_general_rig(internal)
        self.host.manager._persist_job_meta(internal)
        version = internal['rig_build_count']

        def passing(canvas_output, base=None):
            measured = self._passing_p4_diagnostics(base or {})
            measured['frame_count'] = (base or {}).get('frame_count') or 240
            return measured

        def record(role, name):
            return self.host.post(path + '/general-rig-selfcheck', {
                'expected_rig_version': version, 'role': role, 'reviewer': name,
                'frames': [0, 30, 60, 90, 120, 150, 180, 210],
                'full_loop_observed': True, 'seams_at_100_percent': True,
                'gates': {'no_visible_effect_cut': True}})

        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=passing):
            status, one = record('executor', 'Ana')
            self.assertEqual(status, 200, one)
            self.assertEqual(one.get('agent_review_status'), 'awaiting_lead')
            self.assertEqual(internal['general_rig_selfcheck']['reviews']['executor']['reviewer'], 'Ana')
            approval = {key: value for key, value in flow.HUMAN_APPROVAL.items() if key != 'reviewer'}
            approval.update(decision='pass', expected_rig_version=version)
            status, signed = self.host.post(path + '/user-signoff', approval)
            self.assertEqual(status, 200, signed)
            state = wait_signoff(self.host.manager, job['job_id'])
            self.assertEqual(state['status'], 'done', state.get('error'))
            evidence = json.loads((Path(internal['canvas_output']) / 'user-signoff.json').read_text())
            self.assertEqual((evidence.get('reviewer'), evidence.get('source')), ('user', 'studio_user_signoff'))

    def test_two_different_reviewers_complete_the_human_gate(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        version = internal['rig_build_count']
        approval = {'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}

        def measured(canvas_output, base=None):
            return self._passing_p4_diagnostics(base or {})

        def review(role, name):
            return {'rig_version': version, 'reviewer': name, 'passed': True,
                    'gates': {'no_visible_effect_cut': True}, 'failed_gates': []}

        self.host.mark_contract_general_rig(internal)
        # Cheap gate-evidence validation runs synchronously at submission
        # time, before the background remeasure: the six-gate key set must
        # already be present for the submission to be accepted at all.
        self.host.passing_general_diagnostics(internal)
        self.host.manager._persist_job_meta(internal)
        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=measured):
            status, body = self.host.post(path + '/user-signoff', approval)
        self.assertEqual(status, 200, body)
        state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'done', state.get('error'))
        self.assertTrue((Path(internal['canvas_output']) / 'user-signoff.json').is_file())
        self.assertFalse(internal.get('general_rig_selfcheck'))
        self.assertFalse(internal.get('authorization_revoked'))

    def test_failed_rereview_revokes_signoff_lock_and_download(self):
        import urllib.error
        import urllib.request
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        version = internal['rig_build_count']
        external, batch_id, item = self.host.make_external_batch(job)
        approval = {'decision': 'pass', 'expected_job_id': job['job_id'],
                    'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}

        def measured(canvas_output, base=None):
            diagnostics = self._passing_p4_diagnostics(base or {})
            diagnostics['frame_count'] = (base or {}).get('frame_count') or 240
            return diagnostics

        def review(name):
            return {'rig_version': version, 'reviewer': name, 'passed': True,
                    'gates': {'no_visible_effect_cut': True}, 'failed_gates': []}

        self.host.mark_contract_general_rig(internal)
        internal['general_rig_selfcheck'] = {'rig_version': version, 'reviews': {
            'executor': review('Ana'), 'lead': review('Bo')}}
        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=measured):
            status, locked = self.host.post(f'/api/batches/{batch_id}/items/{item}/lock', approval)
            self.assertEqual(status, 200, locked)
            export_dir = Path(internal['canvas_output']) / 'exports'
            export_dir.mkdir()
            artifact = export_dir / 'package.zip'
            artifact.write_bytes(b'package')
            rel = f"{job['job_id']}/{Path(internal['canvas_output']).name}/exports/package.zip"
            internal['exports'] = {'spine_package': {'files': [
                {'filename': 'package.zip', 'url': '/jobs/' + rel}]}}
            self.host.manager._persist_job_meta(internal)
            with urllib.request.urlopen(self.host.url + '/jobs/' + rel) as response:
                self.assertEqual(response.status, 200)
            status, changed = self.host.post(path + '/general-rig-selfcheck', {
                'expected_rig_version': version, 'role': 'lead', 'reviewer': 'Bo',
                'frames': list(range(8)), 'full_loop_observed': True, 'seams_at_100_percent': True,
                'gates': {'no_visible_effect_cut': False},
                'fix_note': '部件 flame，帧 8，截图 crop.png，切口仍在'})
            self.assertEqual(status, 200, changed)
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(self.host.url + '/jobs/' + rel)
            self.assertIn(raised.exception.code, (403, 404))
            self.assertFalse(internal.get('locked'))
            self.assertFalse(external.get_item(batch_id, item).get('locked'))
            status, again = self.host.post(f'/api/batches/{batch_id}/items/{item}/lock', approval)
        # The human visual gate is L2 under the merged stage-1 contract: it
        # revoked the standing grant when first declared (proven above), but
        # it does not hard-block a fresh lock after the reviewer re-approves —
        # canonical machine reds (H1-H5) are the only hard blocks.
        self.assertEqual(status, 200, again)
        self.assertTrue(internal.get('locked'))

    def test_recheck_exception_and_persist_failure_keep_authorization_revoked(self):
        import urllib.request
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        destination = Path(internal['canvas_output'])
        signoff = destination / 'user-signoff.json'
        signoff.write_text('{"decision": "pass"}', encoding='utf-8')
        # A re-verification submission must reach the remeasure even on a job
        # whose grant already stands; planting a full lock would make the
        # submission itself a locked-mutation conflict before any recheck.
        internal.update(canvas_signoff=str(signoff), exports={'spine_package': {'files': [
            {'filename': 'package.zip', 'url': '/jobs/' + job['job_id'] + '/canvas-r1/exports/package.zip'}]}})
        export_dir = destination / 'exports'
        export_dir.mkdir()
        (export_dir / 'package.zip').write_bytes(b'package')
        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=RuntimeError('boom')):
            status, body = self.host.post(path + '/user-signoff', {
                'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
            # Submission succeeds; the crashing remeasure fails the background
            # worker and the revocation chain still executes atomically.
            self.assertEqual(status, 200, body)
            state = wait_signoff(self.host.manager, job['job_id'])
        self.assertEqual(state['status'], 'failed')
        self.assertIn('机器检查没能完成', state['error'])
        self.assertIn('boom', state['error'])
        marker = Path(internal['job_dir']) / 'authorization-revoked.json'
        self.assertTrue(marker.is_file())
        self.assertTrue(internal.get('authorization_revoked'))
        self.assertFalse(internal.get('locked'))
        self.assertFalse(internal.get('exports'))
        self.assertFalse(signoff.exists())
        signoff.write_text('{"decision": "pass"}', encoding='utf-8')
        internal['canvas_signoff'] = str(signoff)
        internal.pop('authorization_revoked', None)
        self.assertTrue(self.host.manager._authorization_revoked(internal))
        status, body = self.host.post(path + '/export', {'kind': 'spine_package', 'expected_rig_version': job['rig_version']})
        self.assertNotEqual(status, 200, body)
        self.assertTrue(marker.is_file())

        fresh_path, _, fresh = self.host.preview_fixture()
        fresh_job = self.host.manager._jobs[fresh['job_id']]
        # Canonical red trigger (H2 ownership inversion): contour backing
        # overruns no longer revoke — they are L2 disclosures.
        fresh_job['canvas_diagnostics']['ownership'] = {'foreground_order_inversions': [
            {'confidence': 'high', 'lower': 'body', 'higher': 'head', 'lower_wins': 400}]}
        original = self.host.manager._persist_job_meta

        def fail_after_marker(target):
            if target.get('authorization_revoked'):
                raise OSError('disk full')
            return original(target)

        with patch.object(self.host.manager, '_persist_job_meta', side_effect=fail_after_marker):
            # Submission succeeds; the stored red revokes the standing
            # authorization inside the background remeasure, which fails the
            # worker — the marker must persist even when persisting the job
            # state itself fails.
            status, body = self.host.post(fresh_path + '/user-signoff', {
                'decision': 'pass', 'expected_rig_version': fresh['rig_version'], **flow.HUMAN_APPROVAL})
            self.assertEqual(status, 200, body)
            state = wait_signoff(self.host.manager, fresh['job_id'])
        self.assertEqual(state['status'], 'failed')
        self.assertIn('机器检查未通过', state['error'])
        self.assertIn('机器检查未通过', state['error'])
        fresh_marker = Path(fresh_job['job_dir']) / 'authorization-revoked.json'
        self.assertTrue(fresh_marker.is_file())
        self.assertTrue(fresh_job.get('authorization_revoked'))
        fresh_job.pop('authorization_revoked', None)
        self.assertTrue(self.host.manager._authorization_revoked(fresh_job))
        status, body = self.host.post(fresh_path + '/export', {'kind': 'spine_package'})
        self.assertNotEqual(status, 200, body)
        self.assertTrue(fresh_marker.is_file())

    def test_unbound_canvas_output_is_refused_without_deleting_it(self):
        from src.studio.server import StudioJobManager
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        sibling = Path(internal['job_dir']).parent / 'other-job' / 'canvas-r1'
        sibling.mkdir(parents=True)
        planted = sibling / 'user-signoff.json'
        planted.write_text('{"decision": "pass"}', encoding='utf-8')
        internal['canvas_output'] = str(sibling)
        status, body = self.host.post(path + '/user-signoff', {
            'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(status, 409, body)
        self.assertEqual(planted.read_text(encoding='utf-8'), '{"decision": "pass"}')
        self.assertFalse(list(sibling.glob('exports.revoked*')))
        outside = self.host.root / 'outside-canvas'
        outside.mkdir()
        outside_signoff = outside / 'user-signoff.json'
        outside_signoff.write_text('keep', encoding='utf-8')
        internal['canvas_output'] = str(outside)
        self.host.manager._revoke_signoff_authorization(internal, 'foreign')
        self.assertEqual(outside_signoff.read_text(encoding='utf-8'), 'keep')
        self.assertTrue((Path(internal['job_dir']) / 'authorization-revoked.json').is_file())

        work = self.host.root / 'restored'
        foreign = self.host.root / 'foreign-canvas'
        foreign.mkdir()
        kept = foreign / 'user-signoff.json'
        kept.write_text('kept', encoding='utf-8')
        job_dir = work / 'job1'
        job_dir.mkdir(parents=True)
        (job_dir / 'job-state.json').write_text(json.dumps({
            'job_id': 'job1', 'canvas_mode': True, 'canvas_revision': 1,
            'canvas_output': str(foreign), 'status': 'ready'}))
        restored = StudioJobManager(work)
        self.assertIsNone(restored._jobs['job1'].get('canvas_output'))
        self.assertTrue(restored._jobs['job1'].get('authorization_revoked'))
        self.assertEqual(kept.read_text(encoding='utf-8'), 'kept')

    def test_saved_motion_floor_failure_is_canonical_yellow_not_a_lock_block(self):
        # Merged stage-1 contract: motion_floor amplitude is L2 disclosure only.
        # A stored motion_floor=fail must NOT refuse lock (nor short-circuit the
        # pixel remeasure); only canonical H1-H5 reds block.
        import urllib.request
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        internal['canvas_diagnostics']['motion_floor'] = {'status': 'fail'}
        self.host.mark_contract_general_rig(internal)
        _external, batch_id, item = self.host.make_external_batch(job)

        def measured(_canvas_output, base=None):
            diagnostics = self._passing_p4_diagnostics(base or {})
            diagnostics['frame_count'] = (base or {}).get('frame_count') or 240
            diagnostics['motion_floor'] = {'status': 'fail'}
            return diagnostics

        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=measured) as remeasure:
            with patch.object(self.host.manager, '_motion_floor_required', return_value=True):
                status, body = self.host.post(f'/api/batches/{batch_id}/items/{item}/lock', {
                    'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'],
                    **flow.HUMAN_APPROVAL})
        # Floor failures still run the full pixel remeasure (never short-circuited)
        # and the lock is decided by canonical hard gates alone: this fixture's
        # clean remeasure carries no H1-H5 red, so the lock succeeds and the
        # amplitude miss survives only as an L2 disclosure in the diagnostics.
        self.assertTrue(remeasure.called)
        self.assertNotEqual(body.get('errorCode'), 'HARD_CHECK_FAILED', body)
        self.assertNotIn('动作底线', body.get('message', ''))
        self.assertIn(status, (200, 201), body)
        with urllib.request.urlopen(self.host.url + '/api/health', timeout=2) as response:
            self.assertEqual(response.status, 200)

    def test_lock_remeasure_does_not_hold_the_studio_or_batch_lock(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        internal['canvas_diagnostics']['motion_floor'] = {'status': 'pass'}
        _external, batch_id, item = self.host.make_external_batch(job)
        manager = self.host.manager
        seen = {}

        def measured(_canvas_output, base=None):
            seen['batch_locked'] = bool(manager.batch_manager._transaction_depth)
            seen['state_locked'] = bool(manager._state_lock._is_owned())
            diagnostics = self._passing_p4_diagnostics(base or {})
            diagnostics['frame_count'] = (base or {}).get('frame_count') or 240
            return diagnostics

        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=measured):
            self.host.post(f'/api/batches/{batch_id}/items/{item}/lock', {
                'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'],
                **flow.HUMAN_APPROVAL})
        self.assertEqual(seen.get('batch_locked'), False)
        self.assertEqual(seen.get('state_locked'), False)


class ReviewBoundaryTests(unittest.TestCase):
    def test_visual_gates_never_hard_block_under_canonical_contract(self):
        # Merged stage-1 contract: no_visible_effect_cut and one_object_per_part
        # are human final-review items (L2). They can never produce a hard
        # failure — only canonical H1-H5 machine reds block.
        from src.studio.signoff_recheck import hard_check_failures
        failures = hard_check_failures({
            'general_rig_gates': {'no_visible_effect_cut': False, 'one_object_per_part': False,
                                  'no_gaps': False},
            'dynamic_checks': {'material_seams': [{
                'pair': ['flame', 'body'], 'time': 1.5, 'bbox': [1, 2, 3, 4]}],
                'new_gap': {'area_px': 500, 'time': 1.0, 'bbox': [1, 2, 3, 4]},
                'rigid_max_singular_deviation': 0.0},
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'loop_seam_max_diff': 0,
            'original_rest_composite_diff': {'maxRGBA': 0, 'pixelsOver2': 0},
            'files': {'rig/hero.spine.json': {}},
            'cleanup': {'warnings': []},
        })
        self.assertEqual(failures, [])

    def test_p4_identity_uses_the_manifest_and_matching_contracts(self):
        from src.gates.human_preview import GENERAL_RIG_GATE_KEYS, validate_signoff_gate_evidence
        from src.studio.signoff_recheck import require_p4_batch_identity
        sha = '7bde69a92c85d44b7f0fe07f07fff3513174b18eb7a95fd5082c00948e963a5f'
        modules = [{'id': 'body'}, {'id': 'head'}]
        report = {'character': '10', 'moduleContract': {
            'generalRig': True, 'originalSourceSHA256': sha, 'modules': modules}}
        spec = {'character': '10', 'moduleContract': {
            'generalRig': True, 'originalSourceSHA256': sha, 'modules': list(modules)}}
        self.assertTrue(require_p4_batch_identity(report, spec, {'originalSourceSHA256': sha}))
        self.assertFalse(require_p4_batch_identity(
            {'character': 'hero', 'moduleContract': {'generalRig': False, 'modules': []}},
            {'character': 'hero', 'moduleContract': {'generalRig': False, 'modules': []}}, {}))
        with self.assertRaises(ValueError):
            require_p4_batch_identity(report, spec, {'originalSourceSHA256': '0' * 64})
        with self.assertRaises(ValueError):
            require_p4_batch_identity(
                {**report, 'moduleContract': {**report['moduleContract'], 'generalRig': False}}, spec,
                {'originalSourceSHA256': sha})
        gates = {key: True for key in GENERAL_RIG_GATE_KEYS}
        self.assertIsNone(validate_signoff_gate_evidence(
            {'review_policy': 'p4-pending-review', 'general_rig_gates': gates}, general_rig_contract=True))
        self.assertIsNotNone(validate_signoff_gate_evidence(
            {'review_policy': 'p4-pending-review', 'general_rig_gates': gates}, general_rig_contract=False))
        self.assertIsNotNone(validate_signoff_gate_evidence(
            {'review_policy': 'not-a-known-policy'}, general_rig_contract=True))
        self.assertIsNone(validate_signoff_gate_evidence(
            {'review_policy': 'not-a-known-policy', 'general_rig_gates': gates}, general_rig_contract=True))

    def test_list_pending_on_initial_p4_preview_is_not_empty(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from scripts.portrait_task import main
        from src.gates.module_quality import RULES_VERSION
        job = {'job_id': 'p4preview', 'rig_version': 1,
               'canvas_diagnostics': {'review_policy': 'p4-pending-review'}}
        health = {'vision_provider': 'conversation_handoff', 'analysis_contract_version': 2,
                  'legacy_diagnostic_mode': False, 'module_qc_rules_version': RULES_VERSION}

        class Response(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class Opener:
            def open(self, req, timeout=None):
                payload = health if req.full_url.endswith('/api/health') else job
                return Response(json.dumps(payload).encode())

        with redirect_stdout(io.StringIO()) as captured:
            with patch('scripts.portrait_task.urllib.request.build_opener', return_value=Opener()):
                code = main(['--base-url', 'http://127.0.0.1:9', 'selfcheck', '--job', 'p4preview', '--list-pending'])
        self.assertEqual(code, 0)
        listed = json.loads(captured.getvalue())
        self.assertEqual(listed['status'], 'not_computed')
        self.assertEqual(listed['pending_gates'], ['no_gaps', 'one_object_per_part', 'no_visible_effect_cut'])

    def test_preview_label_counts_each_gate_kind(self):
        from src.studio.server import StudioJobManager
        gates = {'original_rest': True, 'independent_motion': False, 'no_gaps': None,
                 'no_visible_effect_cut': None}
        self.assertEqual(StudioJobManager._preview_progress_label(gates, ['no_gaps']),
                         '两项已测；一项签收时复测；一项待人工复核')
        self.assertEqual(StudioJobManager._preview_progress_label({'original_rest': True}, []),
                         '一项已测')

    def test_duplicate_selfcheck_gate_is_rejected(self):
        from scripts.portrait_task import parse_selfcheck_gates
        with self.assertRaises(ValueError) as raised:
            parse_selfcheck_gates(['no_gaps=pass', 'no_gaps=fail'])
        self.assertIn('no_gaps', str(raised.exception))
        self.assertEqual(parse_selfcheck_gates(['no_gaps=pass', 'no_visible_effect_cut=fail']),
                         {'no_gaps': True, 'no_visible_effect_cut': False})

    def test_advisory_mark_cannot_waive_backing_limit(self):
        from src.gates.human_preview import has_contour_backing_limit
        from src.studio.signoff_recheck import apply_gate_contract
        diagnostics = {
            'advisory': True,
            'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0},
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'cleanup': {'warnings': [], 'contour_backing': {
                'needs_review': [{'rear': 'body', 'front': 'head'}],
                'advisory': True,
            }},
        }
        self.assertTrue(has_contour_backing_limit(diagnostics))
        apply_gate_contract({'moduleContract': {'generalRig': True}, 'gripFailures': []}, diagnostics)
        self.assertIs(diagnostics['general_rig_gates']['no_gaps'], False)

    def test_missing_gate_contract_fails_closed(self):
        from src.studio.signoff_recheck import apply_gate_contract, hard_check_failures
        diagnostics = {'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0},
                       'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
                       'cleanup': {'warnings': []}}
        with self.assertRaises(ValueError):
            apply_gate_contract({}, diagnostics)
        with self.assertRaises(ValueError):
            apply_gate_contract({'moduleContract': {'generalRig': True}}, {'dynamic_checks': {}})
        for report in ({'moduleContract': {}}, {'moduleContract': {'modules': []}}):
            with self.assertRaises(ValueError):
                apply_gate_contract(report, json.loads(json.dumps(diagnostics)))
        pending = json.loads(json.dumps(diagnostics))
        pending['review_policy'] = 'p4-pending-review'
        apply_gate_contract({'moduleContract': {'generalRig': False}, 'gripFailures': []}, pending)
        self.assertEqual(set(pending['general_rig_gates']), {
            'original_rest', 'independent_motion', 'no_gaps', 'no_deformation',
            'one_object_per_part', 'no_visible_effect_cut'})
        self.assertNotIn('review_gates', pending)
        # Hard failures no longer come from gate completeness bookkeeping:
        # they are the canonical H1-H5 verdict over measured values. This
        # fixture carries no rest measurements or spine-file evidence at all,
        # so exactly the data-absence reds (H1 fail-closed, H5) fire — legacy
        # gate shape contributes nothing either way.
        self.assertEqual({row['gate'] for row in hard_check_failures(pending)},
                         {'H1_rest_fidelity', 'H5_export_contract'})

    def test_deformation_records_part_time_and_bbox(self):
        import tempfile
        from types import SimpleNamespace
        import numpy as np
        from src.gates.preview_diagnostics import inspect_dynamic
        from src.studio.signoff_recheck import hard_check_failures

        class Bone:
            def __init__(self, scale):
                self.scale = scale
            def matrix(self):
                return np.array([[self.scale, 0, 0], [0, 1, 0]], dtype=float)

        frame = np.zeros((40, 40, 4), np.uint8)
        frame[..., 3] = 255
        with tempfile.TemporaryDirectory() as tmp:
            mask = Path(tmp) / 'blade.png'
            image = np.zeros((40, 40), np.uint8)
            image[4:10, 6:18] = 255
            from PIL import Image
            Image.fromarray(image, mode='L').save(mask)

            class Renderer:
                def __init__(self):
                    self.build_report = {'moduleContract': {'modules': [
                        {'id': 'blade', 'bone': 'blade', 'shape': 'rigid', 'visibleMasks': [str(mask)]},
                        {'id': 'flame', 'bone': 'flame', 'shape': 'rigid', 'partClass': 'effect'},
                    ]}}
                    self.sk = SimpleNamespace(by_name={'blade': Bone(1), 'flame': Bone(4)})
                def pose(self, time):
                    self.sk.by_name['blade'].scale = 1 if time == 0 else 1.4

            report = inspect_dynamic(Renderer(), {0.: frame, 0.5: frame}, frame, tmp)
        where = report['rigid_max_singular_where']
        self.assertEqual(where['part'], 'blade')
        self.assertEqual(where['time'], 0.5)
        self.assertEqual(where['bbox'], [6, 4, 18, 10])
        self.assertNotEqual(where['bbox'][2] - where['bbox'][0], 1)
        failures = hard_check_failures({
            'dynamic_checks': report,
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'loop_seam_max_diff': 0,
            'original_rest_composite_diff': {'maxRGBA': 0, 'pixelsOver2': 0},
            'files': {'rig/hero.spine.json': {}},
            'cleanup': {'warnings': []},
        })
        self.assertEqual(failures[0]['gate'], 'H4_motion_integrity')
        place = failures[0]['locations'][0]
        self.assertEqual(place['part'], 'blade')
        self.assertEqual((place['time'], place['bbox']), (0.5, [6, 4, 18, 10]))

    def test_register_rejects_symlink_and_escaped_file(self):
        root = Path(unittest.TestCase.id(self))
        # use a real temp dir
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'production'
            (source / 'rig').mkdir(parents=True)
            outside = Path(tmp) / 'secret.txt'
            outside.write_text('nope')
            (source / 'rig' / 'link.json').symlink_to(outside)
            from src.studio.review_job import register_review_production
            with self.assertRaises(ValueError) as raised:
                register_review_production(type('M', (), {'work_dir': Path(tmp) / 'work'})(), source, character='x')
            self.assertIn('符号链接', str(raised.exception))

    def test_attach_rejects_foreign_url_wrong_character_and_locked_job(self):
        import tempfile
        from scripts.batch_portrait import main
        from src.studio.batch_manager import BatchManager
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / 'sources'
            image.mkdir()
            (image / '10.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            work = root / 'studio'
            batch = BatchManager(work).create_or_rescan_batch(image, name='batch')
            job_dir = work / 'job1'
            job_dir.mkdir(parents=True)
            (job_dir / 'job-state.json').write_text(json.dumps({
                'job_id': 'job1', 'character': 'other', 'locked': False, 'status': 'canvas_preview'}))
            locked_dir = work / 'job2'
            locked_dir.mkdir()
            (locked_dir / 'job-state.json').write_text(json.dumps({
                'job_id': 'job2', 'character': '10', 'locked': True, 'status': 'ready'}))
            self.assertEqual(main(['--work-dir', str(work), '--base-url', 'http://example.com',
                                   'attach', '--batch', batch['batch_id'], '--character', '10', '--job', 'job2']), 1)
            self.assertEqual(main(['--work-dir', str(work), '--base-url', 'http://127.0.0.1:8765',
                                   'attach', '--batch', batch['batch_id'], '--character', '10', '--job', 'job1']), 1)
            self.assertEqual(main(['--work-dir', str(work), '--base-url', 'http://127.0.0.1:8765',
                                   'attach', '--batch', batch['batch_id'], '--character', '10', '--job', 'job2']), 1)
            saved = next(row for row in BatchManager(work).get_batch(batch['batch_id'])['items']
                         if row['character'] == '10')
            self.assertIsNone(saved.get('job_id'))

    def test_attach_rejects_job_held_by_another_batch(self):
        import tempfile
        from scripts.batch_portrait import main
        from src.studio.batch_manager import BatchManager
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first_src, second_src = root / 'a', root / 'b'
            first_src.mkdir()
            second_src.mkdir()
            (first_src / '10.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            (second_src / '10.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            work = root / 'studio'
            batches = BatchManager(work)
            first = batches.create_or_rescan_batch(first_src, name='first')
            second = batches.create_or_rescan_batch(second_src, name='second')
            folder = work / 'job1'
            folder.mkdir()
            (folder / 'job-state.json').write_text(json.dumps({
                'job_id': 'job1', 'character': '10', 'locked': False, 'status': 'canvas_preview'}))
            held = next(row for row in first['items'] if row['character'] == '10')
            batches.update_item(first['batch_id'], held['item_id'], {'job_id': 'job1', 'status': 'preview_ready'})
            self.assertEqual(main(['--work-dir', str(work), '--base-url', 'http://127.0.0.1:8765',
                                   'attach', '--batch', second['batch_id'], '--character', '10', '--job', 'job1']), 1)
            saved = next(row for row in BatchManager(work).get_batch(second['batch_id'])['items']
                         if row['character'] == '10')
            self.assertIsNone(saved.get('job_id'))

    def test_attach_production_validates_the_item_before_registering(self):
        import tempfile
        from unittest.mock import patch
        from scripts.batch_portrait import main
        from src.studio.batch_manager import BatchManager
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'sources'
            source.mkdir()
            (source / '10.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            work = root / 'studio'
            batches = BatchManager(work)
            batch = batches.create_or_rescan_batch(source, name='batch')
            item = next(row for row in batch['items'] if row['character'] == '10')
            batches.lock_item(batch['batch_id'], item['item_id'])
            production = root / 'missing-production'
            calls = []

            def refuse(*args, **kwargs):
                calls.append(args)
                raise AssertionError('should not register')

            with patch('src.studio.review_job.register_review_production', side_effect=refuse):
                locked = main(['--work-dir', str(work), '--base-url', 'http://127.0.0.1:8765',
                               'attach', '--batch', batch['batch_id'], '--character', '10',
                               '--production', str(production)])
                missing = main(['--work-dir', str(work), '--base-url', 'http://127.0.0.1:8765',
                                'attach', '--batch', batch['batch_id'], '--character', 'missing',
                                '--production', str(production)])
            self.assertEqual((locked, missing, calls), (1, 1, []))
            self.assertEqual([path.name for path in work.iterdir() if path.is_dir()], ['batches'])

    def test_attach_claims_are_serialized_across_batches(self):
        import tempfile
        import threading
        from scripts.batch_portrait import main
        from src.studio.batch_manager import BatchManager
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first_src, second_src = root / 'a', root / 'b'
            first_src.mkdir()
            second_src.mkdir()
            (first_src / '10.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            (second_src / '10.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            work = root / 'studio'
            batches = BatchManager(work)
            first = batches.create_or_rescan_batch(first_src, name='first')
            second = batches.create_or_rescan_batch(second_src, name='second')
            folder = work / 'job1'
            folder.mkdir()
            (folder / 'job-state.json').write_text(json.dumps({
                'job_id': 'job1', 'character': '10', 'locked': False, 'status': 'canvas_preview'}))
            barrier = threading.Barrier(2)
            codes = []

            def claim(batch_id):
                barrier.wait()
                codes.append(main(['--work-dir', str(work), '--base-url', 'http://127.0.0.1:8765',
                                   'attach', '--batch', batch_id, '--character', '10', '--job', 'job1']))

            threads = [threading.Thread(target=claim, args=(batch['batch_id'],))
                       for batch in (first, second)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(sorted(codes), [0, 1])
            owners = []
            for batch in (first, second):
                item = next(row for row in BatchManager(work).get_batch(batch['batch_id'])['items']
                            if row['character'] == '10')
                if item.get('job_id') == 'job1':
                    owners.append(batch['batch_id'])
            self.assertEqual(len(owners), 1)
