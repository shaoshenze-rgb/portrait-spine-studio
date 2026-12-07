import hashlib
import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.canvas_to_spine import run_preview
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
        run_preview(self.host.parts, self.host.planpath, out, evidence_root=self.host.root, character='rework',
                    cleanup=True, motion_defaults_dir=self.host.manager.work_dir)
        spec = json.loads((out / 'rig-spec' / 'rig-spec.json').read_text())
        self.assertEqual(spec['canvas_motion_ratios']['head'], 0.8)
        self.assertEqual(spec['canvas_motion_requests']['head'], 0.8)
