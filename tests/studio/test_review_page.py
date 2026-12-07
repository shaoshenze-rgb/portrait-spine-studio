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
        self.assertIn(body.get('errorCode'), ('HARD_CHECK_FAILED', 'CONTOUR_BACKING_LIMIT'))
        self.assertFalse((destination / 'user-signoff.json').exists())
        self.assertFalse(internal.get('canvas_signoff'))

    def test_recheck_failure_revokes_signoff_lock_and_export(self):
        import urllib.error
        import urllib.request
        path, _, job = self.host.preview_fixture()
        approval = {'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL}
        status, signed = self.host.post(path + '/user-signoff', approval)
        self.assertEqual(status, 200, signed)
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
        diagnostics['advisory'] = True
        diagnostics.setdefault('cleanup', {})['contour_backing'] = {
            'needs_review': [{'rear': 'body', 'front': 'head'}], 'advisory': True}
        status, body = self.host.post(path + '/user-signoff', approval)
        self.assertEqual((status, body.get('errorCode')), (409, 'CONTOUR_BACKING_LIMIT'), body)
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
        gates = internal['canvas_diagnostics'].get('general_rig_gates') or {}
        self.assertEqual(set(gates), {
            'original_rest', 'independent_motion', 'no_gaps', 'no_deformation',
            'one_object_per_part', 'no_visible_effect_cut'})
        self.assertNotIn('缺少', body.get('message', ''))
        if status == 200:
            self.assertTrue((Path(internal['canvas_output']) / 'user-signoff.json').is_file())
            self.assertTrue(all(value is True for value in gates.values()))
        else:
            self.assertEqual(status, 409, body)
            self.assertEqual(body.get('errorCode'), 'HARD_CHECK_FAILED', body)
            self.assertIn('存在独立动作', body.get('message', ''))
            self.assertFalse((Path(internal['canvas_output']) / 'user-signoff.json').exists())
            self.assertIs(gates['independent_motion'], False)
            self.assertIs(gates['original_rest'], True)
        failing = json.loads(json.dumps(internal['canvas_diagnostics']))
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
            approval = {'decision': 'pass', 'expected_rig_version': version, **flow.HUMAN_APPROVAL}
            status, blocked = self.host.post(path + '/user-signoff', approval)
            self.assertEqual(status, 409, blocked)
            self.assertFalse((Path(internal['canvas_output']) / 'user-signoff.json').exists())
            status, both = record('lead', 'Bo')
            self.assertEqual(status, 200, both)
            self.assertEqual(both.get('agent_review_status'), 'reviewed')
            status, signed = self.host.post(path + '/user-signoff', approval)
        self.assertEqual(status, 200, signed)
        self.assertTrue((Path(internal['canvas_output']) / 'user-signoff.json').is_file())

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
        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=measured):
            internal['general_rig_selfcheck'] = {'rig_version': version, 'reviews': {'executor': review('executor', 'Ana')}}
            status, body = self.host.post(path + '/user-signoff', approval)
            self.assertEqual(status, 409, body)
            self.assertFalse((Path(internal['canvas_output']) / 'user-signoff.json').exists())
            internal['general_rig_selfcheck'] = {'rig_version': version, 'reviews': {
                'executor': review('executor', 'Ana'), 'lead': review('lead', 'Ana')}}
            status, body = self.host.post(path + '/user-signoff', approval)
            self.assertEqual(status, 409, body)
            self.assertFalse((Path(internal['canvas_output']) / 'user-signoff.json').exists())
            internal['general_rig_selfcheck'] = {'rig_version': version, 'reviews': {
                'executor': review('executor', 'Ana'), 'lead': review('lead', 'Bo')}}
            status, body = self.host.post(path + '/user-signoff', approval)
        self.assertEqual(status, 200, body)
        self.assertTrue((Path(internal['canvas_output']) / 'user-signoff.json').is_file())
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
        self.assertNotEqual(status, 200, again)
        self.assertFalse(internal.get('locked'))

    def test_recheck_exception_and_persist_failure_keep_authorization_revoked(self):
        import urllib.request
        path, _, job = self.host.preview_fixture()
        internal = self.host.manager._jobs[job['job_id']]
        destination = Path(internal['canvas_output'])
        signoff = destination / 'user-signoff.json'
        signoff.write_text('{"decision": "pass"}', encoding='utf-8')
        internal.update(locked=True, canvas_signoff=str(signoff), exports={'spine_package': {'files': [
            {'filename': 'package.zip', 'url': '/jobs/' + job['job_id'] + '/canvas-r1/exports/package.zip'}]}})
        export_dir = destination / 'exports'
        export_dir.mkdir()
        (export_dir / 'package.zip').write_bytes(b'package')
        with patch('src.studio.signoff_recheck.remeasure_canvas_diagnostics', side_effect=RuntimeError('boom')):
            status, body = self.host.post(path + '/user-signoff', {
                'decision': 'pass', 'expected_rig_version': job['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(status, 409, body)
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
        fresh_job['canvas_diagnostics'].setdefault('cleanup', {})['contour_backing'] = {
            'needs_review': [{'rear': 'body', 'front': 'head'}]}
        original = self.host.manager._persist_job_meta

        def fail_after_marker(target):
            if target.get('authorization_revoked'):
                raise OSError('disk full')
            return original(target)

        with patch.object(self.host.manager, '_persist_job_meta', side_effect=fail_after_marker):
            status, body = self.host.post(fresh_path + '/user-signoff', {
                'decision': 'pass', 'expected_rig_version': fresh['rig_version'], **flow.HUMAN_APPROVAL})
        self.assertEqual(status, 409, body)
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
        self.assertTrue(hard_check_failures(pending))
        unknown = json.loads(json.dumps(diagnostics))
        unknown['review_policy'] = 'not-a-known-policy'
        self.assertEqual(hard_check_failures(unknown)[0]['gate'], 'general_rig_gates')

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
            'general_rig_gates': {'no_deformation': False},
            'dynamic_checks': report,
            'cleanup': {'warnings': []},
        })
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
