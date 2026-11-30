import copy
import json
from pathlib import Path
import tempfile
import unittest

from src.gates.motion_floor import (REFERENCE, evaluate_motion_floor, motion_binding, requires_motion_floor,
                                    _same_patched_pixels, _verify_exposure_proof, _visibility)
from src.studio.server import StudioJobManager


class MotionFloorTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads(REFERENCE.read_text())['acceptance']['motion_floor']
        self.modules = [
            {'id': role, 'role': role, 'motion': 'required', 'effective_scale': 1.0}
            for role in ('torso', 'arm', 'hair', 'weapon', 'effect_group')
        ]
        self.measurements = {
            module['id']: dict(angle_peak_to_peak_deg=4.0, tip_peak_from_rest_px=10.0,
                               relative_to_torso_px=10.0, absolute_tip_peak_px=10.0)
            for module in self.modules
        }

    def evaluate(self, proof=None, inventory=None):
        return evaluate_motion_floor(self.modules, self.measurements, 1000, self.policy, inventory or {}, proof)

    def assert_red(self, report, code):
        self.assertEqual(report['status'], 'fail')
        self.assertIn(code, [item['code'] for item in report['issues']])
        job = {'status': 'canvas_preview', 'canvas_mode': True,
               'canvas_diagnostics': {'motion_floor': report, 'exposure_stress': {'status': 'pass'}}}
        self.assertEqual(StudioJobManager._compute_item_traffic_light(None, {'status': 'needs_fix'}, job)[0], 'red')
        self.assertNotEqual(StudioJobManager._compute_item_traffic_light(None, {'status': 'approved_locked', 'locked': True}, job)[0], 'red')

    def test_full_scale(self):
        self.assertEqual(self.evaluate()['status'], 'pass')

    def test_whole_motion_zero(self):
        for module in self.modules:
            module['effective_scale'] = 0
        self.assert_red(self.evaluate(), 'scale_below_floor')

    def test_torso_0_25_percent(self):
        self.modules[0]['effective_scale'] = .0025
        self.assert_red(self.evaluate(), 'scale_below_floor')

    def test_health_modules_at_60_percent(self):
        for module in self.modules[1:]:
            module['effective_scale'] = .6
        self.assert_red(self.evaluate(), 'multiple_reduced_modules')

    def test_single_lower_scale_requires_evidence(self):
        self.modules[1]['effective_scale'] = .85
        self.assert_red(self.evaluate(), 'unsubstantiated_scale_reduction')
        self.assertEqual(self.evaluate('arm')['status'], 'pass')
        self.modules[2]['effective_scale'] = .85
        self.assert_red(self.evaluate('arm'), 'multiple_reduced_modules')

    def test_insufficient_motion_and_false_not_applicable(self):
        self.measurements['weapon']['tip_peak_from_rest_px'] = 1
        self.assert_red(self.evaluate(), 'category_below_floor')
        absent = {'categories': {'weapon': {'status': 'not_applicable', 'reason': '原稿无武器'}}}
        self.assert_red(self.evaluate(inventory=absent), 'applicability_conflict')
        self.measurements.pop('weapon')
        self.assert_red(self.evaluate(inventory=absent), 'applicability_conflict')
        self.modules = [module for module in self.modules if module['id'] != 'weapon']
        self.assert_red(self.evaluate(), 'category_below_floor')
        passed = self.evaluate(inventory=absent)
        self.assertEqual(passed['status'], 'pass')
        self.assertEqual(passed['categories']['weapon']['reason'], '原稿无武器')

    def test_torso_motion_does_not_mask_stationary_parts(self):
        self.measurements['hair']['relative_to_torso_px'] = 0
        self.assert_red(self.evaluate(), 'category_below_floor')
        self.measurements['effect_group']['relative_to_torso_px'] = 0
        self.assertEqual(self.evaluate()['categories']['effects']['status'], 'fail')

    def test_stationary_effect_does_not_borrow_torso_movement(self):
        self.measurements['effect_group']['absolute_tip_peak_px'] = 0
        self.assert_red(self.evaluate(), 'category_below_floor')

    def test_approved_replacement_must_be_the_specific_moving_module(self):
        inventory = {'substitutions': [{'category': 'weapon', 'role': 'prop', 'module_id': 'bottles',
                                       'part': '药瓶', 'reason': '原画药瓶取代武器'}]}
        self.assert_red(self.evaluate(inventory=inventory), 'substitute_below_floor')
        self.modules[3].update(id='bottles', role='prop')
        self.measurements['bottles'] = self.measurements['weapon']
        self.assertEqual(self.evaluate(inventory=inventory)['status'], 'pass')

    def test_visibility_excludes_occluded_and_offscreen_points(self):
        import numpy as np
        square = np.array([[0, 0], [0, 10], [10, 10], [10, 0]], dtype=float)
        uv = np.array([[0, 1], [0, 0], [1, 0], [1, 1]], dtype=float)
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        points = np.array([[4, 5], [14, 5], [24, 5]], dtype=float)
        result = _visibility(points, {'cover': (square, uv, triangles)}, np.array([0, 0, 0]),
                             {'cover': 1}, {'cover': np.full((8, 8), 255)}, (20, 20), (0, 10))
        np.testing.assert_array_equal(result, [0, 1, 0])

    def test_missing_legacy_report_cannot_turn_a_scoped_canvas_green(self):
        job = {'status': 'canvas_preview', 'canvas_mode': True, 'canvas_diagnostics': {'exposure_stress': {'status': 'pass'}}}
        item = {'status': 'done', 'motion_floor_required': True}
        self.assertEqual(StudioJobManager._compute_item_traffic_light(None, item, job)[0], 'yellow')
        self.assertEqual(StudioJobManager._compute_item_traffic_light(None, dict(item, locked=True), job)[0], 'yellow')
        self.assertEqual(StudioJobManager._compute_item_traffic_light(None, {'status': 'done'}, job)[0], 'green')

    def test_reference_scope(self):
        batch_id = self.policy['scope']['batch_id']
        self.assertTrue(requires_motion_floor(batch_id, '10'))
        self.assertFalse(requires_motion_floor(batch_id, '09'))
        self.assertFalse(requires_motion_floor('different-batch', '10'))

    def test_batch_refuses_lock_after_preview_job_is_rebound(self):
        from unittest.mock import Mock
        from src.studio.server import InvalidJobStateError
        manager = Mock()
        manager.batch_manager.get_item.return_value = {'job_id': 'new-identity', 'item_id': 'cell'}
        with self.assertRaises(InvalidJobStateError):
            StudioJobManager.lock_batch_item(manager, 'batch', 'cell', {
                'expected_job_id': 'old-identity', 'expected_rig_version': 1,
            })
        manager.lock_job.assert_not_called()
        manager.batch_manager.reload_batch.assert_called_once_with('batch')

    def test_backing_pixels_survive_cleanup_outside_patch_only(self):
        import hashlib
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            patch = root / 'patch.png'
            cleaned = root / 'cleaned.png'
            image = Image.new('RGBA', (8, 8), (200, 0, 0, 255))
            image.save(patch)
            original_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
            for position, expected in [((7, 7), True), ((2, 2), False)]:
                image.putpixel(position, (0, 0, 0, 0))
                image.save(cleaned)
                layer = {'image': str(cleaned), 'sha256': hashlib.sha256(cleaned.read_bytes()).hexdigest()}
                self.assertEqual(_same_patched_pixels(layer, patch, original_sha, [1, 1, 4, 4], root), expected)

    def test_backing_pixels_accept_symlinked_evidence_root(self):
        import hashlib
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            actual = root / 'actual'
            actual.mkdir()
            alias = root / 'alias'
            alias.symlink_to(actual, target_is_directory=True)
            patch = actual / 'patch.png'
            Image.new('RGBA', (8, 8), (200, 0, 0, 255)).save(patch)
            layer = {'image': 'patch.png', 'sha256': hashlib.sha256(patch.read_bytes()).hexdigest()}
            self.assertTrue(_same_patched_pixels(layer, patch, 'prior-sha', [1, 1, 4, 4], alias))

    def test_proof_binds_source_material_patched_layer_area_and_150_percent(self):
        import hashlib
        modules = [{'id': 'arm', 'role': 'arm', 'pieces': ['sleeve']}]
        spec = {'moduleContract': {'modules': modules}}
        blob = b'fixture patch image'
        sha = hashlib.sha256(blob).hexdigest()
        parts = {'parts': [{'name': 'sleeve'}, {'name': 'body', 'canvasLayer': {'sha256': sha}}]}
        binding = motion_binding(spec, parts, 'source')
        report = {'source_sha256': 'source', 'motion_floor': {'binding_sha256': binding, 'modules': []},
                  'exposure_stress': {'status': 'fail', 'threshold_px': 20,
                    'levels': {'1.5x': {'frames': [{'regions': [{'area_px': 21, 'bbox': [1, 1, 7, 7], 'layers': ['sleeve', 'body']}]}]}}}}
        plan = {'motion_tuning_evidence': {'module_id': 'arm', 'diagnostics': 'previous.json', 'backing_report': 'backing.json'}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {'rig-spec/rig-spec.json': spec, 'rig/rig-build-report.json': {'preset': 'regular', 'gain': 1},
                     'motion-plan.json': {}, 'parts.json': parts,
                     'backing.json': {'ok': True, 'stats': {'patched_px': 10, 'max_outside_diff': 0,
                                                          'backing_diagnosis': 'usable_backing', 'patched_bbox': [0, 0, 4, 4]},
                                      'out': 'patch.png', 'check_image': 'patch-check.jpg', 'out_sha256': sha}}
            for name, item in files.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(item))
            for name in ('patch.png', 'patch-check.jpg', 'stress-150-frame.jpg', 'seam-worst-crops.jpg'):
                (root / name).write_bytes(blob)
            path = root / 'previous.json'
            report['parts_dir'] = temporary
            path.write_text(json.dumps(report))
            self.assertEqual(_verify_exposure_proof(plan, modules, parts, 'source', binding, 'regular', root), 'arm')
            self.assertIsNone(_verify_exposure_proof(plan, modules, parts, 'source', 'stale binding', 'regular', root))
            self.assertNotEqual(motion_binding(dict(spec, pose_type='airborne'), parts, 'source'), binding)
            displaced = copy.deepcopy(files['backing.json'])
            displaced['stats']['patched_bbox'] = [20, 20, 25, 25]
            (root / 'backing.json').write_text(json.dumps(displaced))
            self.assertIsNone(_verify_exposure_proof(plan, modules, parts, 'source', binding, 'regular', root))
            (root / 'backing.json').write_text(json.dumps(files['backing.json']))
            only_normal = copy.deepcopy(report)
            only_normal['exposure_stress']['levels']['1.0x'] = only_normal['exposure_stress']['levels'].pop('1.5x')
            path.write_text(json.dumps(only_normal))
            self.assertIsNone(_verify_exposure_proof(plan, modules, parts, 'source', binding, 'regular', root))
