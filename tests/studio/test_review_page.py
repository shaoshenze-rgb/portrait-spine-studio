import hashlib
import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.canvas_to_spine import run_preview
from src.pipeline.character_motion_defaults import merge_saved_motion_tweaks
from src.studio.review_job import register_review_production
from src.studio.server import StudioJobManager
from src.studio.signoff_recheck import format_hard_check_failure, hard_check_failures
from tests.studio import test_canvas_studio_flow as flow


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
        failures = hard_check_failures({
            'general_rig_gates': {'no_gaps': False, 'no_visible_effect_cut': None},
            'dynamic_checks': {'new_gap': {'area_px': 12, 'time': 4.0, 'bbox': [1, 2, 3, 4]}},
            'cleanup': {'warnings': []},
        })
        self.assertEqual([item['gate'] for item in failures], ['no_gaps'])
        text = format_hard_check_failure(failures)
        self.assertIn('未写入签收', text)
        self.assertIn('全程无透明洞或裂缝', text)
        self.assertIn('t=4.0s', text)
        self.assertIn('[1, 2, 3, 4]', text)


class ReviewPageTests(unittest.TestCase):
    def setUp(self):
        self.host = flow.CanvasStudioFlowTests()
        self.host.setUp()
        self.addCleanup(self.host.doCleanups)

    def test_signoff_reruns_hard_checks_and_refuses_without_a_record(self):
        path, _, job = self.host.preview_fixture()
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])

        def fail_remeasure(canvas_output, base=None):
            diagnostics = json.loads(json.dumps(base)) if isinstance(base, dict) else json.loads(
                (Path(canvas_output) / 'preview-diagnostics.json').read_text())
            diagnostics['general_rig_gates'] = {'no_gaps': False}
            diagnostics.setdefault('dynamic_checks', {})['new_gap'] = {'area_px': 40, 'time': 2.5, 'bbox': [8, 9, 10, 11]}
            diagnostics.setdefault('cleanup', {'warnings': []})
            return diagnostics

        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', fail_remeasure):
            status, body = self.host.post(path + '/user-signoff', {
                'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(status, 409, body)
        self.assertEqual(body['errorCode'], 'HARD_CHECK_FAILED')
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertIn('未写入签收', body['message'])
        self.assertEqual(body['failures'][0]['locations'][0]['bbox'], [8, 9, 10, 11])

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
            diagnostics['general_rig_gates'] = {'no_gaps': False}
            diagnostics.setdefault('dynamic_checks', {})['new_gap'] = {'area_px': 9, 'time': 1.0, 'bbox': [4, 5, 6, 7]}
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
        destination = Path(self.host.manager._jobs[job['job_id']]['canvas_output'])
        status, body = self.host.post(path + '/user-signoff', {
            'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(status, 409, body)
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertFalse(self.host.manager._jobs[job['job_id']].get('canvas_signoff'))

    def test_advisory_backing_limit_refuses_signoff_lock_and_export(self):
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        diagnostics = internal['canvas_diagnostics']
        diagnostics['advisory'] = True
        diagnostics.setdefault('cleanup', {})['contour_backing'] = {
            'needs_review': [{'rear': 'body', 'front': 'head', 'required_width_px': 80}],
            'advisory': True,
        }
        destination = Path(internal['canvas_output'])
        approval = {'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}
        status, body = self.host.post(path + '/user-signoff', approval)
        self.assertEqual((status, body.get('errorCode')), (409, 'CONTOUR_BACKING_LIMIT'), body)
        self.assertFalse((destination / 'user-signoff.json').exists())
        lock_status, lock_body = self.host.post(path + '/lock', approval)
        self.assertEqual(lock_status, 409, lock_body)
        self.assertFalse(internal.get('locked'))
        export_status, export_body = self.host.post(path + '/export', {'kind': 'spine_package', 'expected_rig_version': job['rig_version']})
        self.assertNotEqual(export_status, 200, export_body)
        self.assertFalse(internal.get('exports'))


class ReviewBoundaryTests(unittest.TestCase):
    def test_effect_cut_failure_has_a_place(self):
        from src.studio.signoff_recheck import hard_check_failures
        failures = hard_check_failures({
            'general_rig_gates': {'no_visible_effect_cut': False},
            'dynamic_checks': {'material_seams': [{
                'pair': ['flame', 'body'], 'time': 1.5, 'bbox': [1, 2, 3, 4]}]},
            'cleanup': {'warnings': []},
        })
        place = failures[0]['locations'][0]
        self.assertEqual(place['part'], 'flame、body')
        self.assertEqual(place['time'], 1.5)
        self.assertEqual(place['bbox'], [1, 2, 3, 4])
        self.assertEqual(place['screenshot'], 'seam-worst-crops.jpg')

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
        from src.studio.signoff_recheck import apply_gate_contract
        diagnostics = {'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0},
                       'motion_floor': {'status': 'pass'}, 'cleanup': {'warnings': []}}
        with self.assertRaises(ValueError):
            apply_gate_contract({}, diagnostics)
        with self.assertRaises(ValueError):
            apply_gate_contract({'moduleContract': {'generalRig': True}}, {'dynamic_checks': {}})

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
