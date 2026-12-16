"""C2: Studio traffic light reads the unified gate contract.

Contract precedence, error/unmeasured degradation, motion_floor downgrade,
and the user sign-off exception for locked artifacts. No character ids.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.studio.server import StudioJobManager


def _manager(tmp):
    return StudioJobManager(Path(tmp))


def _write_gate_contract(directory, payload):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'gate-contract.json').write_text(json.dumps(payload), encoding='utf-8')


def _write_spine_artifact(directory):
    rig = Path(directory) / 'rig'
    rig.mkdir(parents=True, exist_ok=True)
    spine = rig / 'portrait.spine.json'
    spine.write_bytes(b'{"skeleton":{}}')
    (rig / 'rig-build-report.json').write_text(json.dumps({'spineFile': spine.name}))
    return spine


class GateContractTrafficLightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mgr = _manager(self.root)
        self.output = self.root / 'canvas-r1'
        self.spine = _write_spine_artifact(self.output)

    def _job(self, **extra):
        job = {
            'job_id': 'jobx',
            'status': 'ready',
            'canvas_mode': True,
            'canvas_output': str(self.output),
            'canvas_revision': 1,
            'rig_build_count': 1,
            'canvas_checks': {},
            'canvas_diagnostics': {},
        }
        job.update(extra)
        return job

    def test_green_contract_yields_green(self):
        _write_gate_contract(self.output, {'traffic_light': 'green', 'hard': {}, 'warn': []})
        light, _ = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, self._job())
        self.assertEqual(light, 'green')

    def test_yellow_contract_yields_yellow_with_first_warning(self):
        _write_gate_contract(self.output, {'traffic_light': 'yellow', 'hard': {},
                                           'warn': [{'code': 'motion_floor', 'detail': '幅度不足'}]})
        light, summary = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, self._job())
        self.assertEqual(light, 'yellow')
        self.assertIn('幅度不足', summary)

    def test_error_contract_is_yellow_never_green(self):
        _write_gate_contract(self.output, {'error': 'crashed'})
        light, _ = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, self._job())
        self.assertEqual(light, 'yellow')

    def test_missing_traffic_verdict_is_yellow(self):
        _write_gate_contract(self.output, {'hard': {}, 'warn': []})
        light, _ = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, self._job())
        self.assertEqual(light, 'yellow')

    def test_produce_error_marker_is_yellow(self):
        job = self._job(canvas_diagnostics={'gate_contract': {'error': 'boom'}})
        light, _ = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, job)
        self.assertEqual(light, 'yellow')

    def test_red_unsigned_stays_plain_red(self):
        _write_gate_contract(self.output, {'traffic_light': 'red', 'hard_failures': ['H1_rest_fidelity'],
                                           'hard': {}, 'warn': []})
        light, summary = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, self._job())
        self.assertEqual(light, 'red')
        self.assertNotIn('已签收例外', summary)

    def _signoff(self, job, **signoff_fields):
        evidence = {'decision': 'pass', 'human_override': True,
                    'user_quote': '用户确认按当前机器警告锁定并导出。',
                    'date': '2026-12-14T06:56:06+00:00'}
        evidence.update(signoff_fields)
        signoff_path = self.output / 'user-signoff.json'
        signoff_path.write_text(json.dumps(evidence), encoding='utf-8')
        job['canvas_signoff'] = str(signoff_path)
        sha = hashlib.sha256(self.spine.read_bytes()).hexdigest()
        job['review_source'] = {'production_dir': str(self.output), 'spine_sha256': sha}
        return job

    def test_red_signed_unchanged_shows_signoff_exception(self):
        _write_gate_contract(self.output, {'traffic_light': 'red', 'hard_failures': ['H1_rest_fidelity'],
                                           'hard': {}, 'warn': []})
        job = self._signoff(self._job())
        item = {'status': 'approved_locked', 'locked': True}
        light, summary = self.mgr._compute_item_traffic_light(item, job)
        self.assertEqual(light, 'red')
        self.assertIn('已签收例外', summary)
        self.assertIn('H1_rest_fidelity', summary)

    def test_red_signed_but_spine_changed_is_not_exception(self):
        _write_gate_contract(self.output, {'traffic_light': 'red', 'hard_failures': ['H1_rest_fidelity'],
                                           'hard': {}, 'warn': []})
        job = self._signoff(self._job())
        self.spine.write_bytes(b'{"skeleton":{},"changed":true}')
        light, summary = self.mgr._compute_item_traffic_light({'status': 'approved_locked', 'locked': True}, job)
        self.assertEqual(light, 'red')
        self.assertNotIn('已签收例外', summary)

    def test_red_signed_without_human_override_is_not_exception(self):
        _write_gate_contract(self.output, {'traffic_light': 'red', 'hard_failures': ['H1'],
                                           'hard': {}, 'warn': []})
        job = self._signoff(self._job(), human_override=False)
        light, summary = self.mgr._compute_item_traffic_light({'status': 'approved_locked', 'locked': True}, job)
        self.assertNotIn('已签收例外', summary)

    def test_motion_floor_fail_is_yellow_not_red(self):
        job = self._job(canvas_diagnostics={'motion_floor': {'status': 'fail'}})
        light, _ = self.mgr._compute_item_traffic_light({'status': 'preview_ready'}, job)
        self.assertEqual(light, 'yellow')

    def test_no_contract_legacy_locked_display_unchanged(self):
        # Legacy items (no contract anywhere) keep the historical lock view:
        # nothing in the legacy path degrades them further because a contract
        # is absent. This fixture lacks material-source provenance, so the
        # historical yellow applies — the assertion is only that the gate
        # contract logic does not fire.
        job = self._job(canvas_diagnostics={
            'motion_floor': {'status': 'pass'},
            'exposure_stress': {'status': 'pass'},
            'cleanup': {'recovered_pixel_count': 0, 'recovered_region_count': 0},
        }, canvas_checks={
            'files_complete': True, 'loop_seam': True, 'original_coverage': True,
            'rigid_no_stretch': True, 'original_rest_fidelity': True, 'material_source_valid': True,
        })
        item = {'status': 'approved_locked', 'locked': True}
        light, summary = self.mgr._compute_item_traffic_light(item, job)
        self.assertNotIn('门禁', summary)
        self.assertIn(light, ('green', 'yellow'))


class ContractUnmeasuredJointTests(unittest.TestCase):
    def test_report_with_only_unmeasurable_joints_is_never_green(self):
        from src.gates.contract import evaluate
        diagnostics = {
            'canvas_intake_material': True,
            'original_rest_coverage': {'original_rest_composite_diff': {
                'missingContentPx': 0, 'extraContentPx': 0, 'rgbOnlyDeviationPx': 0}},
            'original_rest_composite_diff': {'maxRGBA': 0},
            'motion_floor': {'independent_motion_groups': {'count': 3, 'review_moving_count': 3}, 'status': 'pass'},
            'dynamic_checks': {'rigid_max_singular_deviation': 0.0, 'loop_seam_max_diff': 1,
                               'new_gap': {'area_px': 0}},
            'loop_seam_max_diff': 1,
            'files': {'x.spine.json': {}},
        }
        report = {'measured': False, 'pairs': [
            {'child': 'a', 'measurable': False, 'reason': 'missing masks'},
            {'child': 'b', 'measurable': False, 'reason': 'missing masks'}]}
        verdict = evaluate(diagnostics, joint_report=report, canvas_size=(100, 100), export_valid=True)
        self.assertEqual(verdict['traffic_light'], 'yellow')
        self.assertTrue(any(w['code'] == 'unmeasured' for w in verdict['warn']))

    def test_report_with_all_exempt_joints_still_measures(self):
        from src.gates.contract import evaluate
        diagnostics = {
            'canvas_intake_material': True,
            'original_rest_coverage': {'original_rest_composite_diff': {
                'missingContentPx': 0, 'extraContentPx': 0, 'rgbOnlyDeviationPx': 0}},
            'original_rest_composite_diff': {'maxRGBA': 0},
            'motion_floor': {'independent_motion_groups': {'count': 3, 'review_moving_count': 3}, 'status': 'pass'},
            'dynamic_checks': {'rigid_max_singular_deviation': 0.0, 'loop_seam_max_diff': 1,
                               'new_gap': {'area_px': 0}},
            'loop_seam_max_diff': 1,
            'files': {'x.spine.json': {}},
        }
        report = {'measured': False, 'pairs': [
            {'child': 'fx', 'measurable': False, 'exempt': True}]}
        verdict = evaluate(diagnostics, joint_report=report, canvas_size=(100, 100), export_valid=True)
        # Exempt joints are policy, not a missing measurement: no unmeasured warn.
        self.assertFalse(any(w['code'] == 'unmeasured' for w in verdict['warn']))


if __name__ == '__main__':
    unittest.main()
