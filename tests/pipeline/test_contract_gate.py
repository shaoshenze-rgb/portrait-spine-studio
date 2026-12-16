"""Unit tests for the merged-plan stage-1 gate contract, joint dislocation
measurement and z-order verdict tiers."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.contract import evaluate, joint_tolerance_px


def _diag(**over):
    base = {
        'original_rest_composite_diff': {'maxRGBA': 1},
        'original_rest_coverage': {'original_rest_composite_diff': {
            'missingContentPx': 0, 'extraContentPx': 0, 'rgbOnlyDeviationPx': 0}},
        'motion_floor': {'independent_motion_groups': {'count': 3, 'review_moving_count': 3,
                                                  'review_kinds_present': 3}},
        'dynamic_checks': {
            'rigid_max_singular_deviation': 0.0,
            'new_gap': {'area_px': 0},
        },
        'loop_seam_max_diff': 0,
        'files': {'hero.spine.json': 1234},
    }
    base.update(over)
    return base


CLEAN_JOINT = {'measured': True, 'pairs': [
    {'child': 'head', 'parent': 'torso', 'motion_type': 'rigid',
     'measurable': True, 'max_separation_px': 0.0, 'worst_time': None}]}


class GateContractTests(unittest.TestCase):
    def test_clean_preview_is_green(self):
        verdict = evaluate(_diag(), joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertEqual(verdict['traffic_light'], 'green')
        self.assertEqual(verdict['hard_failures'], [])
        self.assertTrue(verdict['hard']['H1_rest_fidelity']['pass'])
        self.assertTrue(verdict['hard']['H4_motion_integrity']['pass'])
        self.assertTrue(verdict['hard']['H5_export_contract']['pass'])

    def test_psd_chain_max_rgba_above_two_is_red(self):
        diag = _diag()
        diag['original_rest_composite_diff']['maxRGBA'] = 5
        verdict = evaluate(diag, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertEqual(verdict['traffic_light'], 'red')
        self.assertIn('H1_rest_fidelity', verdict['hard_failures'])

    def test_canvas_chain_counter_driven_h1(self):
        diag = _diag(canvas_intake_material=True)
        diag['original_rest_composite_diff']['maxRGBA'] = 64  # legal backing, informational only
        verdict = evaluate(diag, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertTrue(verdict['hard']['H1_rest_fidelity']['pass'])
        diag['original_rest_coverage']['original_rest_composite_diff']['missingContentPx'] = 500
        verdict = evaluate(diag, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertIn('H1_rest_fidelity', verdict['hard_failures'])

    def test_stage1_holes_are_always_yellow_never_red(self):
        for area in (100, 900, 12768):
            diag = _diag()
            diag['dynamic_checks']['new_gap'] = {'area_px': area}
            verdict = evaluate(diag, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
            self.assertEqual(verdict['traffic_light'], 'yellow', area)
            self.assertNotIn('H4_motion_integrity', verdict['hard_failures'])
            self.assertIn('visible_hole', [w['code'] for w in verdict['warn']])

    def test_loop_seam_above_two_is_red(self):
        diag = _diag()
        diag['loop_seam_max_diff'] = 3
        verdict = evaluate(diag, canvas_size=(4096, 2728), export_valid=True)
        self.assertFalse(verdict['hard']['H4_motion_integrity']['subchecks']['loop_seam']['pass'])

    def test_high_confidence_inversion_red_undecided_yellow(self):
        diag = _diag()
        diag['ownership'] = {'foreground_order_inversions': [
            {'lower': 'a', 'higher': 'b', 'confidence': 'high'}]}
        verdict = evaluate(diag, canvas_size=(4096, 2728), export_valid=True)
        self.assertIn('H2_ownership_purity', verdict['hard_failures'])
        diag2 = _diag()
        diag2['ownership'] = {'foreground_order_inversions': [
            {'lower': 'a', 'higher': 'b', 'confidence': 'undecided'}]}
        verdict2 = evaluate(diag2, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertNotIn('H2_ownership_purity', verdict2['hard_failures'])
        self.assertIn('zorder_undecided', [w['code'] for w in verdict2['warn']])
        # correct-confidence rows are informational only and never yellow.
        diag3 = _diag()
        diag3['ownership'] = {'foreground_order_inversions': [
            {'lower': 'a', 'higher': 'b', 'confidence': 'correct'}]}
        verdict3 = evaluate(diag3, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertNotIn('zorder_undecided', [w['code'] for w in verdict3['warn']])

    def test_unmeasured_subchecks_never_green(self):
        diag = _diag()
        diag['loop_seam_max_diff'] = None
        del diag['loop_seam_max_diff']
        verdict = evaluate(diag, joint_report=CLEAN_JOINT, canvas_size=(4096, 2728), export_valid=True)
        self.assertNotEqual(verdict['traffic_light'], 'green')
        self.assertIn('unmeasured', [w['code'] for w in verdict['warn']])
        verdict2 = evaluate(_diag(), joint_report=None, canvas_size=(4096, 2728), export_valid=True)
        self.assertNotEqual(verdict2['traffic_light'], 'green')

    def test_rigid_dislocation_red_soft_drift_yellow(self):
        joint = {'measured': True, 'pairs': [
            {'child': 'head', 'parent': 'torso', 'motion_type': 'rigid',
             'measurable': True, 'max_separation_px': 12.0, 'worst_time': 1.5}]}
        verdict = evaluate(_diag(), joint_report=joint, canvas_size=(4096, 2728), export_valid=True)
        self.assertFalse(verdict['hard']['H4_motion_integrity']['subchecks']['joint_dislocation']['pass'])
        soft = {'measured': True, 'pairs': [
            {'child': 'hair', 'parent': 'head', 'motion_type': 'soft',
             'measurable': True, 'max_separation_px': 12.0, 'worst_time': 1.5}]}
        verdict2 = evaluate(_diag(), joint_report=soft, canvas_size=(4096, 2728), export_valid=True)
        self.assertTrue(verdict2['hard']['H4_motion_integrity']['subchecks']['joint_dislocation']['pass'])
        self.assertIn('soft_joint_drift', [w['code'] for w in verdict2['warn']])
        within = {'measured': True, 'pairs': [
            {'child': 'arm', 'parent': 'torso', 'motion_type': 'rigid',
             'measurable': True, 'max_separation_px': 3.5, 'worst_time': 1.5}]}
        verdict3 = evaluate(_diag(), joint_report=within, canvas_size=(4096, 2728), export_valid=True)
        self.assertTrue(verdict3['hard']['H4_motion_integrity']['subchecks']['joint_dislocation']['pass'])

    def test_stored_joint_dislocation_enters_verdict_without_live_report(self):
        # Authorization chain integration: sign-off/lock/export rechecks call
        # evaluate() without a live joint_report. A rigid dislocation measured
        # at produce time and stored in the diagnostics must still surface as
        # an H4 red instead of degrading to an unmeasured yellow.
        diag = _diag()
        diag['joint_dislocation'] = {'measured': True, 'pairs': [
            {'child': 'head', 'parent': 'torso', 'motion_type': 'rigid',
             'measurable': True, 'max_separation_px': 12.0, 'worst_time': 1.5}]}
        verdict = evaluate(diag, joint_report=None, canvas_size=(4096, 2728), export_valid=True)
        self.assertFalse(verdict['hard']['H4_motion_integrity']['subchecks']['joint_dislocation']['pass'])
        self.assertIn('H4_motion_integrity', verdict['hard_failures'])

    def test_stored_joint_dislocation_blocks_hard_check_failures(self):
        from src.studio.signoff_recheck import hard_check_failures
        diag = _diag()
        diag['joint_dislocation'] = {'measured': True, 'pairs': [
            {'child': 'head', 'parent': 'torso', 'motion_type': 'rigid',
             'measurable': True, 'max_separation_px': 12.0, 'worst_time': 1.5}]}
        failures = hard_check_failures(diag)
        self.assertIn('H4_motion_integrity', [row['gate'] for row in failures])

    def test_stored_clean_joint_report_stays_measured_not_unmeasured(self):
        diag = _diag()
        diag['joint_dislocation'] = dict(CLEAN_JOINT)
        verdict = evaluate(diag, joint_report=None, canvas_size=(4096, 2728), export_valid=True)
        self.assertTrue(verdict['hard']['H4_motion_integrity']['pass'])
        self.assertNotIn('unmeasured', [w['code'] for w in verdict['warn']])

    def test_unmeasured_stored_joint_report_stays_yellow(self):
        diag = _diag()
        diag['joint_dislocation'] = {'measured': False, 'pairs': [], 'reason': 'no layers'}
        verdict = evaluate(diag, joint_report=None, canvas_size=(4096, 2728), export_valid=True)
        self.assertIn('unmeasured', [w['code'] for w in verdict['warn']])
        self.assertTrue(verdict['hard']['H4_motion_integrity']['pass'])

    def test_tolerance_scales_with_resolution(self):
        self.assertEqual(joint_tolerance_px(4096), 4.0)
        self.assertAlmostEqual(joint_tolerance_px(2048), 2.0)
        self.assertEqual(joint_tolerance_px(None), 4.0)

    def test_gate_version_present(self):
        verdict = evaluate(_diag(), canvas_size=(4096, 2728), export_valid=True)
        self.assertIn('gate_version', verdict)
        self.assertIn('hard', verdict)
        self.assertIn('warn', verdict)
        self.assertIn('traffic_light', verdict)
        self.assertIn('evidence', verdict)


def _build_synth_rig(root, *, head_shift=0.0):
    """Minimal two-piece rig: parent torso, child head overlapping its top.
    head_shift translates the child bone away for dislocation cases."""
    root = Path(root)
    (root / 'images').mkdir(parents=True, exist_ok=True)
    parent_img = np.zeros((200, 100, 4), np.uint8)
    parent_img[..., 3] = 255
    parent_img[..., :3] = (200, 100, 100)
    child_img = np.zeros((80, 80, 4), np.uint8)
    child_img[..., 3] = 255
    child_img[..., :3] = (100, 200, 100)
    Image.fromarray(parent_img).save(root / 'images/torso.png')
    Image.fromarray(child_img).save(root / 'images/head.png')
    spine = {
        'skeleton': {'spine': '4.2.43', 'x': -200, 'y': -200, 'width': 400, 'height': 400,
                     'fps': 30, 'images': './images/'},
        'bones': [
            {'name': 'root'},
            {'name': 'module_torso', 'parent': 'root', 'x': 0, 'y': -100},
            {'name': 'module_head', 'parent': 'module_torso', 'x': head_shift, 'y': 100},
        ],
        'slots': [
            {'name': 'torso', 'bone': 'module_torso', 'attachment': 'torso'},
            {'name': 'head', 'bone': 'module_head', 'attachment': 'head'},
        ],
        'skins': [{'name': 'default', 'attachments': {
            'torso': {'torso': {'x': 0, 'y': 100, 'width': 100, 'height': 200}},
            'head': {'head': {'x': 0, 'y': 40, 'width': 80, 'height': 80}},
        }}],
        'animations': {'idle': {'bones': {'module_head': {'rotate': [
            {'time': 0, 'value': 0}, {'time': 4, 'value': 0}]}}}},
    }
    (root / 'rig').mkdir(exist_ok=True)
    shutil.copytree(root / 'images', root / 'rig/images')
    (root / 'rig/synth.spine.json').write_text(json.dumps(spine))
    (root / 'rig/rig-build-report.json').write_text(json.dumps({
        'canvas': [400, 400], 'origin': [200, 200], 'duration': 8.0,
        'attachments': [
            {'moduleId': 'torso', 'pieceId': 'torso', 'part': 'torso'},
            {'moduleId': 'head', 'pieceId': 'head', 'part': 'head'},
        ]}))
    return root / 'rig'


def _write_prepared_masks(root):
    """Full-frame rest masks matching the synthetic rig rest pose."""
    layers = Path(root) / 'prepared/layers'
    layers.mkdir(parents=True, exist_ok=True)
    # rest render coordinates observed: torso bbox x150-249 y100-299, head x160-239 y120-199
    torso = np.zeros((400, 400, 4), np.uint8)
    torso[100:300, 150:250] = [200, 100, 100, 255]
    head = np.zeros((400, 400, 4), np.uint8)
    head[120:200, 160:240] = [100, 200, 100, 255]
    Image.fromarray(torso).save(layers / 'torso.png')
    Image.fromarray(head).save(layers / 'head.png')
    return Path(root) / 'prepared'


class JointDislocationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='joint-test-')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _plan(self):
        return {'modules': [
            {'id': 'torso', 'parent': None, 'motion_type': 'rigid'},
            {'id': 'head', 'parent': 'torso', 'motion_type': 'rigid'},
        ]}

    def _measure(self, rig_dir, prepared):
        from src.render.renderer import SpineRenderer
        from src.gates.joint_dislocation import measure
        renderer = SpineRenderer(rig_dir, spine_json_path=Path(rig_dir) / 'synth.spine.json')
        return measure(renderer, self._plan(), prepared, sample_times=[0.0, 1.0, 2.0])

    def test_attached_joint_stays_within_tolerance(self):
        root = Path(self.tmp) / 'normal'
        rig = _build_synth_rig(root)
        prepared = _write_prepared_masks(root)
        report = self._measure(rig, prepared)
        self.assertTrue(report['measured'])
        pair = next(row for row in report['pairs'] if row.get('measurable'))
        self.assertLessEqual(pair['max_separation_px'], joint_tolerance_px(400) + 1.0)

    def test_dislocated_joint_detected(self):
        root = Path(self.tmp) / 'torn'
        # shift the head far off the torso: the neck joint visibly tears.
        rig = _build_synth_rig(root, head_shift=120.0)
        prepared = _write_prepared_masks(root)
        report = self._measure(rig, prepared)
        pair = next((row for row in report['pairs'] if row.get('measurable')), None)
        self.assertIsNotNone(pair)
        self.assertGreater(pair['max_separation_px'], joint_tolerance_px(400))

    def test_no_shared_boundary_is_exempt(self):
        root = Path(self.tmp) / 'floating'
        rig = _build_synth_rig(root)
        prepared = Path(root) / 'prepared'
        layers = prepared / 'layers'
        layers.mkdir(parents=True, exist_ok=True)
        torso = np.zeros((400, 400, 4), np.uint8)
        torso[100:300, 150:250] = [200, 100, 100, 255]
        head = np.zeros((400, 400, 4), np.uint8)
        head[10:40, 10:40] = [100, 200, 100, 255]  # floating piece nowhere near torso
        Image.fromarray(torso).save(layers / 'torso.png')
        Image.fromarray(head).save(layers / 'head.png')
        report = self._measure(rig, prepared)
        pair = report['pairs'][0]
        self.assertTrue(pair.get('exempt') or not pair.get('measurable'))


class ForegroundOrderTierTests(unittest.TestCase):
    def test_high_confidence_inversion_rejected(self):
        from src.pipeline.canvas_ownership import _check_foreground_order
        original = np.full((30, 30, 4), 255, dtype=np.uint8)
        original[..., :3] = 100
        low = original.copy()
        high = original.copy()
        high[..., :3] = 160
        nodes = [{'node_id': 'low'}, {'node_id': 'high'}]
        layers = {'low': low, 'high': high}
        domain = np.ones((30, 30), bool)
        with self.assertRaisesRegex(ValueError, 'foreground order inversion'):
            _check_foreground_order(domain, nodes, layers, original)

    def test_correct_order_passes_with_supporting_evidence(self):
        from src.pipeline.canvas_ownership import _check_foreground_order
        original = np.full((30, 30, 4), 255, dtype=np.uint8)
        original[..., :3] = 160
        low = original.copy()
        low[..., :3] = 100
        high = original.copy()
        nodes = [{'node_id': 'low'}, {'node_id': 'high'}]
        layers = {'low': low, 'high': high}
        domain = np.ones((30, 30), bool)
        rows = _check_foreground_order(domain, nodes, layers, original)
        self.assertTrue(rows)
        self.assertEqual(rows[0]['confidence'], 'correct')

    def test_same_color_overlap_is_undecided_and_never_raises(self):
        from src.pipeline.canvas_ownership import _check_foreground_order
        original = np.full((30, 30, 4), 255, dtype=np.uint8)
        original[..., :3] = 100
        low = original.copy()
        high = original.copy()
        high[..., :3] = 114  # below the delta: no ordering evidence exists
        nodes = [{'node_id': 'low'}, {'node_id': 'high'}]
        layers = {'low': low, 'high': high}
        domain = np.ones((30, 30), bool)
        report = {}
        rows = _check_foreground_order(domain, nodes, layers, original, report=report)
        self.assertEqual(rows, [])
        self.assertIn('foreground_order_undecided', report)


class AlphaOwnershipThresholdTests(unittest.TestCase):
    def test_assign_seeds_only_at_alpha_128_or_above(self):
        from src.pipeline.canvas_ownership import replay_canvas_ownership  # noqa: F401  (import smoke)
        # Directly exercise the seeding rule via a minimal single-node case is
        # covered inside replay tests; here we assert the constant contract by
        # inspecting the module source once, guarding against silent regressions.
        src = Path('src/pipeline/canvas_ownership.py').read_text()
        self.assertIn('threshold = 128', src)


if __name__ == '__main__':
    unittest.main()
