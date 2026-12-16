import copy
import json
from pathlib import Path
import tempfile
import unittest

from src.gates.motion_floor import (REFERENCE, evaluate_motion_floor, measure_screen_track, motion_binding, motion_structure_issues, requires_motion_floor,
                                    _general_support_exemptions, _same_patched_pixels, _verify_exposure_proof, _visibility)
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
        # The motion floor itself keeps failing closed (report status fail);
        # the batch-page traffic light treats it as a yellow warning per the
        # merged plan (motion_floor is an L2 yellow-light item, red belongs
        # to H1-H5 hard gates only). The helper keeps its historical name.
        self.assertEqual(report['status'], 'fail')
        self.assertIn(code, [item['code'] for item in report['issues']])
        job = {'status': 'canvas_preview', 'canvas_mode': True,
               'canvas_diagnostics': {'motion_floor': report, 'exposure_stress': {'status': 'pass'}}}
        self.assertEqual(StudioJobManager._compute_item_traffic_light(None, {'status': 'needs_fix'}, job)[0], 'yellow')
        self.assertNotEqual(StudioJobManager._compute_item_traffic_light(None, {'status': 'approved_locked', 'locked': True}, job)[0], 'red')

    def test_general_held_hardware_requires_real_amplitude(self):
        modules = {row['id']: dict(row, generalRig=True, pieces=[row['id']])
                   for row in self.modules if row['role'] != 'arm'}
        modules['torso'].update(parent='lower_body', shape='rigid', motionProfile='sway')
        modules['weapon'].update(parent='torso', shape='rigid', motionProfile='follow')
        modules['lower_body'] = dict(id='lower_body', role='lower_body', parent=None,
            pieces=['lower_body'], shape='rigid', motion='static', motionProfile='static',
            generalRig=True, effective_scale=1.)
        modules['head'] = dict(modules['torso'], id='head', role='head', parent='torso', pieces=['head'])
        rig = dict(pose_type='grounded', moduleContract=dict(generalRig=True, modules=list(modules.values()),
            contacts=[dict(type='grip', a={'module': 'torso'}, b={'module': 'weapon'})]))
        metrics = copy.deepcopy(self.measurements)
        metrics['head'] = metrics['torso']
        metrics['weapon']['relative_to_torso_px'] = 0.

        def evaluate(spec, expected_exemptions):
            parts = spec['moduleContract']['modules']
            exemptions = _general_support_exemptions(spec, parts)
            self.assertEqual(exemptions, expected_exemptions)
            report = evaluate_motion_floor(parts, metrics, 1000, self.policy, {},
                pose_type=spec['pose_type'], anchored_grip=all(exemptions))
            return report, motion_structure_issues(spec, parts, {})

        report, issues = evaluate(rig, (True, True))
        self.assertEqual(issues, [])
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['categories']['limbs']['status'], 'not_applicable')
        self.assertEqual(report['categories']['weapon']['status'], 'pass')

        for key, value in (('absolute_tip_peak_px', 0.), ('tip_peak_from_rest_px', 1.)):
            with self.subTest(below_floor=key):
                target = metrics['weapon']
                prior = target[key]
                target[key] = value
                report, _ = evaluate(rig, (True, True))
                self.assert_red(report, 'active_module_below_floor')
                target[key] = prior

        cases = ('wrong_parent', 'weapon_soft', 'airborne', 'missing_lower', 'disconnected_lower')
        for case in cases:
            with self.subTest(invalid_structure=case):
                invalid = copy.deepcopy(rig)
                rows = invalid['moduleContract']['modules']
                by_id = {row['id']: row for row in rows}
                if case == 'wrong_parent':
                    by_id['weapon']['parent'] = 'lower_body'
                elif case == 'weapon_soft':
                    by_id['weapon']['shape'] = 'soft'
                elif case == 'airborne':
                    invalid['pose_type'] = 'airborne'
                elif case == 'missing_lower':
                    rows.remove(by_id['lower_body'])
                else:
                    by_id['torso']['parent'] = None
                missing_arms = case in ('wrong_parent', 'weapon_soft')
                report, issues = evaluate(invalid, (not missing_arms, missing_arms))
                self.assertEqual({issue['part'] for issue in issues},
                                 {'arm_L', 'arm_R'} if missing_arms else {'leg_L', 'leg_R'})
                self.assert_red(report, 'category_below_floor')
                self.assertEqual(report['categories']['limbs']['status'], 'fail')

    def test_limbs_not_applicable_when_inventory_exempts_fused_arms(self):
        # 10-31 fused-armour portraits (e.g. no.10): arms are inventory-exempt because the
        # original art fuses rigid arm guards with the hand-cannon, legs are static support.
        # With zero measurable limb rows the limbs category must be not_applicable instead
        # of failing with category_below_floor, per the P4 contract (no hard limbs quota).
        modules = [dict(row, generalRig=True, pieces=[row['id']]) for row in self.modules
                   if row['role'] in ('torso', 'hair', 'effect_group')]
        inventory = {'categories': {'weapon': {'status': 'not_applicable', 'reason': '手炮与护臂整段融合'}},
                     'required_parts': {
            'arm_L': {'status': 'not_applicable', 'reason': '整段刚性护臂融合'},
            'arm_R': {'status': 'not_applicable', 'reason': '整段刚性护臂融合'}}}
        report = evaluate_motion_floor(modules, self.measurements, 1000, self.policy, inventory)
        self.assertEqual(report['categories']['limbs']['status'], 'not_applicable')
        self.assertNotIn('category_below_floor', [item['code'] for item in report['issues']])

        # Partial exemption (one arm only) must NOT exempt the category: an empty limbs
        # class then still fails honestly instead of hiding missing structure.
        partial = {'categories': {'weapon': {'status': 'not_applicable', 'reason': '手炮与护臂整段融合'}},
                   'required_parts': {
            'arm_L': {'status': 'not_applicable', 'reason': '整段刚性护臂融合'}}}
        report = evaluate_motion_floor(modules, self.measurements, 1000, self.policy, partial)
        self.assertEqual(report['categories']['limbs']['status'], 'fail')

        # Exemption without a documented reason must not count.
        no_reason = {'categories': {'weapon': {'status': 'not_applicable', 'reason': '手炮与护臂整段融合'}},
                     'required_parts': {
            'arm_L': {'status': 'not_applicable', 'reason': ''},
            'arm_R': {'status': 'not_applicable', 'reason': '  '}}}
        report = evaluate_motion_floor(modules, self.measurements, 1000, self.policy, no_reason)
        self.assertEqual(report['categories']['limbs']['status'], 'fail')

        # Exempt arms but measurable limb rows present (e.g. moving legs): category is
        # evaluated normally, not blanketed as not_applicable.
        rows = modules + [dict(id='leg', role='leg', motion='required', effective_scale=1.0,
                               generalRig=True, pieces=['leg'])]
        self.measurements['leg'] = dict(angle_peak_to_peak_deg=4.0, tip_peak_from_rest_px=10.0,
                                        relative_to_torso_px=10.0, absolute_tip_peak_px=10.0)
        report = evaluate_motion_floor(rows, self.measurements, 1000, self.policy, inventory)
        self.assertEqual(report['categories']['limbs']['status'], 'pass')

    def test_general_uses_measured_soft_and_grip_motion_with_global_floor(self):
        modules = [dict(row, generalRig=True) for row in self.modules]
        scarf = next(row for row in modules if row['role'] == 'hair')
        scarf['effective_scale'] = .36
        weapon = next(row for row in modules if row['role'] == 'weapon')
        weapon.update(motionProfile='sway', integrated_sway=True)
        self.measurements['weapon']['angle_peak_to_peak_deg'] = 2.1

        def evaluate(gain):
            return evaluate_motion_floor(modules, self.measurements, 1000, self.policy, {}, bake_gain=gain)

        self.assertEqual(evaluate(1.)['status'], 'pass')
        self.assert_red(evaluate(.79), 'bake_gain_below_floor')
        self.measurements['hair']['angle_peak_to_peak_deg'] = 1.
        self.assert_red(evaluate(1.), 'active_module_below_floor')
        self.measurements['hair']['angle_peak_to_peak_deg'] = 4.
        self.measurements['weapon']['tip_peak_from_rest_px'] = 2.
        self.assert_red(evaluate(1.), 'active_module_below_floor')

    def test_unarmed_character_weapon_not_applicable_and_armed_below_floor_still_fails(self):
        # 无武器角色：合同与可测模块均不含 weapon/prop/pet 类，整体可 pass。
        unarmed = [module for module in self.modules if module['role'] != 'weapon']
        # 空库存/未登记 SHA：合同明确「未登记仍必检，不能从成片缺模块反推原画缺类别」，
        # 没有可测武器模块只能 fail，绝不自动豁免。
        report = evaluate_motion_floor(unarmed, self.measurements, 1000, self.policy, {})
        self.assertEqual(report['status'], 'fail')
        self.assertEqual(report['categories']['weapon']['status'], 'fail')
        # 唯一合法的 not_applicable 路径：库存显式声明没有武器/道具。
        declared_unarmed = evaluate_motion_floor(unarmed, self.measurements, 1000, self.policy,
                                                 {'categories': {'weapon': {'status': 'not_applicable', 'reason': '空手'}}})
        self.assertEqual(declared_unarmed['categories']['weapon']['status'], 'not_applicable')
        self.assertIn('空手', declared_unarmed['categories']['weapon']['reason'])
        # 有武器但幅度不达标：严格底线不变，仍 fail。
        metrics = copy.deepcopy(self.measurements)
        metrics['weapon']['tip_peak_from_rest_px'] = 1
        metrics['weapon']['angle_peak_to_peak_deg'] = 0.1
        report = evaluate_motion_floor(self.modules, metrics, 1000, self.policy, {})
        self.assertEqual(report['status'], 'fail')
        self.assertEqual(report['categories']['weapon']['status'], 'fail')
        self.assertIn('category_below_floor', [item['code'] for item in report['issues']])
        # 有武器模块但库存声明武器不适用：声明冲突仍 fail（原有语义保留）。
        conflict = evaluate_motion_floor(self.modules, self.measurements, 1000, self.policy,
                                         {'categories': {'weapon': {'status': 'not_applicable', 'reason': '徒手'}}})
        self.assertEqual(conflict['categories']['weapon']['status'], 'fail')

    def test_general_missing_weapon_is_not_applicable_only_with_explicit_declaration(self):
        # 空手角色的 not_applicable 只认库存显式声明：categories.weapon 为
        # not_applicable 且带理由。没有声明（空库存 / 未登记 SHA / 登记了但
        # 没提武器）都必须按缺漏 fail——合同明确「未登记仍必检，不能从成片
        # 缺模块反推原画缺类别」。
        self.modules = [dict(row, generalRig=True) for row in self.modules if row['role'] != 'weapon']
        declared = self.evaluate(inventory={'categories': {'weapon': {'status': 'not_applicable', 'reason': '空手'}}})
        self.assertEqual(declared['status'], 'pass')
        self.assertEqual(declared['categories']['weapon']['status'], 'not_applicable')
        for inventory in ({}, {'categories': {'effects': {'status': 'not_applicable', 'reason': '光泽'}}}):
            with self.subTest(inventory=inventory):
                report = self.evaluate(inventory=inventory)
                self.assertEqual(report['status'], 'fail')
                self.assertEqual(report['categories']['weapon']['status'], 'fail')
                self.assertIn('category_below_floor', [item['code'] for item in report['issues']])

    def test_weapon_not_applicable_declaration_conflicts_with_weapon_part_classes(self):
        # categories.weapon 声明不适用、但 part_classes 同时把部件归入武器类：
        # 声明互相矛盾，必须按冲突 fail，绝不能用矛盾声明当不适用依据。
        self.modules = [dict(row, generalRig=True) for row in self.modules if row['role'] != 'weapon']
        inventory = {'categories': {'weapon': {'status': 'not_applicable', 'reason': '徒手'}},
                     'part_classes': {'爪甲': 'weapon'}}
        report = self.evaluate(inventory=inventory)
        self.assertEqual(report['status'], 'fail')
        self.assertEqual(report['categories']['weapon']['status'], 'fail')
        self.assertIn('applicability_conflict', [item['code'] for item in report['issues']])

    def test_general_missing_weapon_fails_when_inventory_declares_weapon_present(self):
        # 库存显式声明武器存在（categories.weapon 非 not_applicable 状态，或
        # part_classes 把部件归入武器类）却没有任何可测模块：这是缺漏不是豁免，
        # 必须 fail，绝不能被「没有就不考」误赦。
        self.modules = [dict(row, generalRig=True) for row in self.modules if row['role'] != 'weapon']
        declared_inventories = (
            {'categories': {'weapon': {'status': 'present'}}},
            {'part_classes': {'爪甲': 'weapon'}},
        )
        for inventory in declared_inventories:
            with self.subTest(inventory=inventory):
                report = self.evaluate(inventory=inventory)
                self.assertEqual(report['status'], 'fail')
                self.assertEqual(report['categories']['weapon']['status'], 'fail')
                self.assertIn('applicability_conflict', [item['code'] for item in report['issues']])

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
        # 空库存不能从缺模块反推原画无武器：未登记仍必检，缺失即 fail。
        self.assert_red(self.evaluate(), 'category_below_floor')
        passed = self.evaluate(inventory=absent)
        self.assertEqual(passed['status'], 'pass')
        self.assertEqual(passed['categories']['weapon']['status'], 'not_applicable')
        self.assertEqual(passed['categories']['weapon']['reason'], '原稿无武器')

    def test_torso_motion_does_not_mask_stationary_parts(self):
        self.measurements['hair']['relative_to_torso_px'] = 0
        self.assert_red(self.evaluate(), 'category_below_floor')
        self.measurements['effect_group']['relative_to_torso_px'] = 0
        self.assertEqual(self.evaluate()['categories']['effects']['status'], 'fail')

    def test_stationary_effect_does_not_borrow_torso_movement(self):
        self.measurements['effect_group']['absolute_tip_peak_px'] = 0
        self.assert_red(self.evaluate(), 'category_below_floor')

    def test_ground_and_fixed_feet_are_not_reduced_or_counted_as_motion(self):
        ground = dict(id='shadow', role='ground', motion='required', motionProfile='sway', effective_scale=0.)
        foot = dict(id='planted', role='foot', motion='static', motionProfile='static', effective_scale=0.)
        metrics = dict(self.measurements, planted=self.measurements['arm'])
        modules = [*self.modules, ground, foot]
        report = evaluate_motion_floor(modules, metrics, 1000, self.policy, {}, pose_type='grounded')
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['categories']['limbs']['modules'], ['arm'])
        self.assertEqual([row['support'] for row in report['modules'][-2:]], ['ground_or_contact_shadow', 'planted_foot'])
        modules[1] = dict(modules[1], role='lower_leg')
        metrics.pop('arm')
        report = evaluate_motion_floor(modules, metrics, 1000, self.policy, {}, pose_type='grounded')
        self.assertEqual(report['categories']['limbs']['status'], 'fail')

    def test_one_piece_cannot_qualify_as_both_prop_and_effect(self):
        self.modules[-2].update(role='prop', pieces=['orb'])
        self.modules[-1].update(pieces=['orb'])
        report = self.evaluate()
        self.assert_red(report, 'duplicate_category_credit')
        self.assertEqual(report['categories']['weapon']['qualified_modules'], 0)
        self.assertEqual(report['categories']['effects']['qualified_modules'], 0)
        self.modules[-1]['pieces'] = ['orb-glow']
        self.assertEqual(self.evaluate()['status'], 'pass')

    def test_static_foot_or_lower_body_cannot_supply_limb_credit_without_pose(self):
        for pose in (None, 'airborne', 'grounded'):
            for role in ('foot', 'lower_body'):
                with self.subTest(role=role, pose=pose):
                    module = dict(self.modules[1], role=role, motion='static', motionProfile='static')
                    result = evaluate_motion_floor([module], self.measurements, 1000, self.policy, {}, pose_type=pose)
                    self.assertEqual(result['categories']['limbs']['qualified_modules'], 0)
                    self.assertFalse(result['modules'][0]['moving'])

    def test_screen_motion_matches_anchor_subtraction_and_visible_pair_angle(self):
        import numpy as np
        anchor = [[0, 0], [30, 20], [0, 0]]
        base = [[10, 10], [40, 30], [10, 10]]
        tip = [[20, 10], [45, 35], [20, 10]]
        metrics = measure_screen_track(anchor, base, tip)
        self.assertAlmostEqual(metrics['angle_peak_to_peak_deg'], 45.)
        self.assertAlmostEqual(metrics['tip_peak_from_rest_px'], np.sqrt(50))
        self.assertAlmostEqual(metrics['absolute_tip_peak_px'], np.sqrt(1250))
        masked = measure_screen_track(anchor, base, tip, [True, False, True])
        self.assertEqual(masked['angle_peak_to_peak_deg'], 0.)
        self.assertIsNone(measure_screen_track(anchor, base, tip, [False, True, True]))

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
        self.assertEqual(StudioJobManager._compute_item_traffic_light(None, {'status': 'done'}, job)[0], 'yellow')

    def test_reference_scope(self):
        batch_id = self.policy['scope']['batch_id']
        self.assertTrue(requires_motion_floor(batch_id, '10'))
        self.assertFalse(requires_motion_floor(batch_id, '09'))
        self.assertFalse(requires_motion_floor('different-batch', '10'))

    def test_structure_requires_both_arm_chains_and_two_real_foot_anchors(self):
        def module(role, side=None, parent=None, motion='sway'):
            mid = role + (side or '')
            return dict(id=mid, bone=mid, role=role, side=side, parent=parent,
                        motionProfile=motion, pieces=[mid])

        modules = [module('head')]
        for side in ('L', 'R'):
            modules += [module('upper_arm', side), module('forearm', side, 'upper_arm'+side),
                        module('upper_leg', side), module('lower_leg', side, 'upper_leg'+side),
                        module('foot', side, motion='static')]
        spec = {'pose_type':'grounded', 'ik':[{'bones':['upper_leg'+side, 'lower_leg'+side], 'target':'foot'+side}
                                                for side in ('L', 'R')]}
        self.assertEqual(motion_structure_issues(spec, modules, {}), [])
        face_modules = [dict(modules[0], role='face'), *modules[1:]]
        self.assertEqual(motion_structure_issues(spec, face_modules, {}), [])
        face_modules[0]['motionProfile'] = 'static'
        self.assertEqual([issue['part'] for issue in motion_structure_issues(spec, face_modules, {})], ['head'])
        spec['ik'].pop()
        modules = [item for item in modules if item['id'] != 'forearmR']
        self.assertEqual({item['part'] for item in motion_structure_issues(spec, modules, {})}, {'arm_R', 'leg_R'})
        absent = {'required_parts':{key:{'status':'not_applicable','reason':'explicit source evidence'} for key in ('arm_R','leg_R')}}
        self.assertEqual(motion_structure_issues(spec, modules, absent), [])

    def test_150_percent_pressure_and_ghost_are_advisory_but_100_is_blocking(self):
        from src.studio.server import InvalidJobStateError
        manager = StudioJobManager.__new__(StudioJobManager)
        pressure = {'status':'fail', 'threshold_px':20, 'levels':{'1.0x':{'largest_region_px':10}, '1.5x':{'largest_region_px':120}}}
        job = {'status':'canvas_preview', 'canvas_mode':True, 'canvas_checks':{'basic':True},
               'canvas_diagnostics':{'exposure_stress':copy.deepcopy(pressure), 'dynamic_silhouette_ghost':copy.deepcopy(pressure)}}
        job['canvas_checks']['material_source_valid'] = True
        job['canvas_diagnostics']['cleanup'] = {'material_source_policy': {
            'passed': True, 'canvas_layers': [], 'canvas_intake_evidence': {},
        }}
        self.assertEqual(manager._compute_item_traffic_light({'status':'preview_ready'}, job)[0], 'green')
        manager._check_canvas_pressure(job)
        job['canvas_diagnostics']['dynamic_silhouette_ghost']['levels']['1.0x']['largest_region_px'] = 21
        self.assertEqual(manager._compute_item_traffic_light({'status':'preview_ready'}, job)[0], 'red')
        with self.assertRaises(InvalidJobStateError):
            manager._check_canvas_pressure(job)

    def test_comparison_rejects_missing_replaced_or_copied_revision_evidence(self):
        import hashlib
        import shutil
        from src.gates.review_binding import (_comparison_binding, _reference_profile,
                                               ExportApprovalError, verify_reference_comparison)
        with tempfile.TemporaryDirectory() as temporary:
            revision = Path(temporary).resolve()/'job/canvas-r3'
            (revision/'rig/images').mkdir(parents=True)
            files = {'rig/rig-build-report.json': b'{"spineFile":"hero.json","character":"hero"}',
                     'rig/hero.json': b'{"slots":[{"attachment":"arm"}]}', 'rig/images/arm.png': b'arm',
                     'hero-preview-dark.mp4': b'baked', 'reference-comparison.mp4': b'comparison'}
            for name, content in files.items():
                (revision/name).write_bytes(content)
            with self.assertRaises(ExportApprovalError):
                verify_reference_comparison(revision)
            receipt = {'binding':_comparison_binding(revision), 'reference':'carino',
                       'contract_sha256':_reference_profile('carino')['source_sha256'],
                       'preview_sha256':hashlib.sha256(files['hero-preview-dark.mp4']).hexdigest(),
                       'movie_sha256':hashlib.sha256(files['reference-comparison.mp4']).hexdigest()}
            (revision/'reference-comparison.json').write_text(json.dumps(receipt))
            self.assertEqual(verify_reference_comparison(revision), revision/'reference-comparison.mp4')
            stale = shutil.copytree(revision, revision.with_name('canvas-r4'))
            with self.assertRaises(ExportApprovalError):
                verify_reference_comparison(stale)
            for name in ('reference-comparison.mp4', 'hero-preview-dark.mp4', 'rig/images/arm.png'):
                with self.subTest(file=name):
                    (revision/name).write_bytes(b'changed')
                    with self.assertRaises(ExportApprovalError):
                        verify_reference_comparison(revision)
                    (revision/name).write_bytes(files[name])

    def test_readonly_audit_only_certifies_matching_lock_and_bound_plan(self):
        import hashlib
        from unittest.mock import patch
        from scripts.audit_motion_floor import audit_batch
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary).resolve()
            batch = work/'batches'/self.policy['scope']['batch_id']/'batch.json'
            revision = work/'job/canvas-r3'
            snapshot = revision/'motion-plan.json'
            plan = b'{"proof": "archived"}'
            locked_at = '2026-11-30T00:00:00+00:00'
            item = dict(character='01', job_id='job', locked=True, locked_revision=3, locked_rig_version=7,
                        locked_at=locked_at)
            files = {batch: {'items': [item]}, revision.parent/'job-state.json':
                     dict(job_id='job', canvas_mode=True, locked=True, locked_at=locked_at,
                          locked_revision=3, canvas_revision=3, locked_rig_version=7,
                          rig_build_count=7, canvas_output=str(revision)),
                     revision/'preview-diagnostics.json': {'parts_dir': str(revision),
                         'motion_evidence_sha256': {'plan': hashlib.sha256(plan).hexdigest()}},
                     revision/'rig-spec/rig-spec.json': {}, revision/'parts.json': {},
                     revision/'rig/rig-build-report.json': {'spineFile': 'job.spine.json'},
                     revision/'rig/job.spine.json': {}}
            for path, value in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
            snapshot.write_bytes(plan)
            with patch('scripts.audit_motion_floor.inspect_motion_floor', return_value={'status': 'pass'}) as inspect:
                self.assertEqual(audit_batch(batch, {'01'})['items'], [])
                run = lambda: audit_batch(batch, {'01'}, include_locked=True)['items'][0]
                self.assertEqual(run()['lock_evidence'], 'verified')
                self.assertEqual(inspect.call_args.args[3], {'proof': 'archived'})
                for field, value in [('locked_at', None), ('locked_at', '2026-11-30T00:00:01+00:00'),
                                     ('locked_revision', True), ('locked_rig_version', True)]:
                    with self.subTest(field=field, value=value):
                        batch.write_text(json.dumps({'items': [dict(item, **{field:value})]}))
                        self.assertEqual(run()['status'], 'fail')
                job_state = revision.parent/'job-state.json'
                original_state = files[job_state]
                for field, values in [('locked_revision', {'locked_revision':True, 'canvas_revision':True}),
                                      ('locked_rig_version', {'locked_rig_version':True, 'rig_build_count':True})]:
                    batch.write_text(json.dumps({'items':[dict(item, **{field:1})]}))
                    job_state.write_text(json.dumps({**original_state, **values}))
                    self.assertEqual(run()['status'], 'fail')
                job_state.write_text(json.dumps(original_state))
                for batch_revision, expected in [(2, 'fail'), (None, 'unverified')]:
                    batch.write_text(json.dumps({'items': [dict(item, locked_revision=batch_revision)]}))
                    outcome = run()
                    self.assertEqual(outcome['status'], expected)
                    if expected == 'unverified':
                        self.assertNotIn('motion_floor', outcome)
                        self.assertEqual(outcome['observed_motion_floor']['status'], 'pass')
                batch.write_text(json.dumps({'items': [item]}))
                for contents in (b'{"proof": "stale"}', None):
                    if contents is None:
                        snapshot.unlink()
                    else:
                        snapshot.write_bytes(contents)
                    self.assertEqual(run()['status'], 'unverified')
                    self.assertEqual(inspect.call_args.args[3], {})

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
            patch_bytes = patch.read_bytes()
            for position, expected in [((7, 7), True), ((2, 2), False)]:
                image.putpixel(position, (0, 0, 0, 0))
                image.save(cleaned)
                layer = {'image': str(cleaned), 'sha256': hashlib.sha256(cleaned.read_bytes()).hexdigest()}
                self.assertEqual(_same_patched_pixels(layer, patch_bytes, [1, 1, 4, 4], root), expected)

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
            self.assertTrue(_same_patched_pixels(layer, patch.read_bytes(), [1, 1, 4, 4], alias))

    def test_proof_binds_source_material_patched_layer_area_and_150_percent(self):
        import hashlib
        from PIL import Image
        modules = [{'id': 'arm', 'role': 'arm', 'pieces': ['sleeve']}]
        spec = {'moduleContract': {'modules': modules}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('patch.png', 'current.png', 'texture.png', 'patch-check.jpg', 'stress-150-frame.jpg', 'seam-worst-crops.jpg'):
                Image.new('RGB', (8, 8), (210, 0, 0)).save(root/name)
            def digest(name):
                return hashlib.sha256((root/name).read_bytes()).hexdigest()
            part = {'name': 'body', 'image': 'texture.png', 'imageSHA256': digest('texture.png'), 'bbox': [0, 0, 8, 8],
                    'canvasLayer': {'image': 'current.png', 'sha256': digest('patch.png')}}
            parts = {'parts': [{'name': 'sleeve'}, part]}
            binding = motion_binding(spec, parts, 'source')
            report = {'source_sha256': 'source', 'parts_dir': str(root),
                      'motion_floor': {'binding_sha256': binding, 'modules': []},
                      'exposure_stress': {'status': 'fail', 'threshold_px': 20, 'levels': {
                          '1.5x': {'frames': [{'regions': [{'area_px': 21, 'bbox': [1, 1, 7, 7], 'layers': ['sleeve', 'body']}]}]}}}}
            files = {'rig-spec/rig-spec.json': spec, 'rig/rig-build-report.json': {'preset': 'regular', 'gain': 1},
                     'motion-plan.json': {}, 'parts.json': parts,
                     'backing.json': {'ok': True, 'source_sha256': 'source', 'stats': {'patched_px': 10, 'max_outside_diff': 0,
                                                          'backing_diagnosis': 'usable_backing', 'patched_bbox': [0, 0, 4, 4]},
                                      'out': 'patch.png', 'check_image': 'patch-check.jpg', 'out_sha256': digest('patch.png'),
                                      'check_image_sha256': digest('patch-check.jpg')}}
            for name, item in files.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(item))
            report['motion_evidence_sha256'] = {key: digest(name) for key, name in {
                'spec': 'rig-spec/rig-spec.json', 'build': 'rig/rig-build-report.json', 'plan': 'motion-plan.json',
                'parts': 'parts.json', 'stress_150': 'stress-150-frame.jpg', 'seam': 'seam-worst-crops.jpg'}.items()}
            (root / 'previous.json').write_text(json.dumps(report))
            record = {'module_id': 'arm', 'diagnostics': 'previous.json', 'backing_report': 'backing.json',
                      'diagnostics_sha256': digest('previous.json'), 'backing_report_sha256': digest('backing.json')}
            plan = {'motion_tuning_evidence': record}

            def verify(expected_binding=binding):
                return _verify_exposure_proof(plan, modules, parts, 'source', expected_binding, 'regular', root, parts_root=root)

            self.assertEqual(verify(), 'arm')
            self.assertIsNone(verify('stale binding'))
            self.assertNotEqual(motion_binding(dict(spec, pose_type='airborne'), parts, 'source'), binding)
            for name in ('current.png', 'texture.png', 'patch.png', 'patch-check.jpg', 'stress-150-frame.jpg',
                         'seam-worst-crops.jpg', 'parts.json', 'motion-plan.json', 'previous.json', 'backing.json'):
                with self.subTest(changed_file=name):
                    path = root / name
                    original = path.read_bytes()
                    path.write_bytes(original + b' changed')
                    self.assertIsNone(verify())
                    path.write_bytes(original)
            part['bbox'] = [5, 0, 3, 8]
            self.assertIsNone(verify())
            part['bbox'] = [0, 0, 8, 8]
            displaced = copy.deepcopy(files['backing.json'])
            displaced['stats']['patched_bbox'] = [20, 20, 25, 25]
            (root / 'backing.json').write_text(json.dumps(displaced))
            record['backing_report_sha256'] = digest('backing.json')
            self.assertIsNone(verify())
            (root / 'backing.json').write_text(json.dumps(files['backing.json']))
            record['backing_report_sha256'] = digest('backing.json')
            only_normal = copy.deepcopy(report)
            only_normal['exposure_stress']['levels']['1.0x'] = only_normal['exposure_stress']['levels'].pop('1.5x')
            (root / 'previous.json').write_text(json.dumps(only_normal))
            record['diagnostics_sha256'] = digest('previous.json')
            self.assertIsNone(verify())
