import hashlib
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.contact_motion import (InvalidGripContract, bake_two_hand_grip, exposed_overlap_pairs,
    compare_premultiplied_rgba, original_rest_pass, premultiply_rgba,
                                      independent_motion_groups, inspect_contact_motion, select_non_transitive_pairs,
                                      synchronization_preserves_amplitude, try_sync_pair, two_hand_grips)
from src.gates.human_preview import rest_fidelity_pass
from src.gates.review_binding import ExportApprovalError
from src.pipeline.canvas_layer_parts import reassign_line_art
from src.studio.server import StudioJobManager


def module(name, role, side=None, parent='torso'):
    return {'id': name, 'bone': name, 'role': role, 'parent': parent, 'side': side,
            'shape': 'rigid', 'motionProfile': 'sway', 'motion_scale': 1, 'pivot': [0, 0]}


def track(amount):
    samples = np.tile(np.eye(3), (1, 3, 1, 1))
    samples[0, 1, 0, 2] = amount
    return samples


class ContactMotionTests(unittest.TestCase):
    def test_all_pairs_overlap_without_transitive_weld(self):
        roles = [('head', 'head', None), ('left', 'upper_arm', 'L'), ('right', 'upper_arm', 'R'),
                 ('legs', 'leg', 'L'), ('knife', 'weapon', None), ('cape', 'cape', None),
                 ('armor', 'armor', None), ('prop', 'prop', None)]
        modules = [module(*row) for row in roles]
        required = {'head', 'arm_L', 'arm_R', 'legs', 'weapon', 'soft'}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new('RGBA', (8, 8), (0, 0, 0, 255)).save(root/'part.png')
            digest = hashlib.sha256((root/'part.png').read_bytes()).hexdigest()
            layers = [{'name': row['id'], 'moduleId': row['id'], 'bbox': [0, 0, 8, 8], 'image': 'part.png',
                       'imageSHA256': digest} for row in modules]
            regions = [{'layers': list(pair), 'area_px': 100} for pair in itertools.combinations((row['id'] for row in modules), 2)]
            pressure = {'threshold_px': 1, 'levels': {'1.0x': {'frames': [{'regions': regions}]}}}
            pairs = exposed_overlap_pairs(pressure, root, {'parts': layers}, modules)
            self.assertEqual(len(pairs), len(regions))
            for key, value in (('image', '../part.png'), ('imageSHA256', '0' * 64)):
                changed = [dict(layers[0], **{key: value}), *layers[1:]]
                with self.assertRaises(ExportApprovalError):
                    exposed_overlap_pairs(pressure, root, {'parts': changed}, modules)
        accepted, rejected = select_non_transitive_pairs(pairs, modules)
        self.assertTrue(accepted)
        self.assertTrue(rejected)
        self.assertEqual(len(set(itertools.chain.from_iterable(accepted))), len(accepted) * 2)
        tracks = {row['id']: track(index + 1.) for index, row in enumerate(modules)}
        for first, second in accepted:
            tracks[second] = tracks[first].copy()
        outcome = independent_motion_groups(tracks, modules, required)
        self.assertEqual(outcome['status'], 'pass')
        welded = independent_motion_groups({name: track(3.) for name in tracks}, modules, required)
        self.assertEqual(welded['status'], 'fail')
        self.assertEqual(welded['count'], 1)
        self.assertEqual(welded['review_moving_count'], 1)

    def test_review_motion_does_not_count_legs_effects_or_constant_offsets(self):
        modules = [module('head', 'head'), module('cloth', 'cape'), module('legs', 'leg'),
                   module('glow', 'effect_group'), module('arm', 'upper_arm', 'L')]
        constant = track(0.)
        constant[..., 0, 2] = 5.
        tracks = {'head': track(2.), 'cloth': track(2.), 'legs': track(4.), 'glow': track(6.), 'arm': constant}
        self.assertEqual(independent_motion_groups(tracks, modules, ())['review_moving_count'], 1)
        tracks['cloth'] = track(8.)
        self.assertEqual(independent_motion_groups(tracks, modules, ())['review_moving_count'], 2)

    def test_review_gates_ignore_advisory_failure_but_reject_static_or_rest_drift(self):
        from src.gates.human_preview import review_gates, review_warnings

        rest = {'maxRGBA': 2, 'pixelsOver2': 0}
        diagnostics = {'original_material_composite_diff': rest, 'original_rest_composite_diff': rest,
                       'motion_floor': {'status': 'fail', 'independent_motion_groups': {'review_moving_count': 2},
                                        'categories': {'soft': {'status': 'fail'}}},
                       'cleanup': {'warnings': [{'code': 'separated_soft_islands'}]}}
        self.assertTrue(all(review_gates(diagnostics).values()))
        self.assertIn('软层断岛', review_warnings(diagnostics))
        diagnostics['motion_floor']['independent_motion_groups']['review_moving_count'] = 1
        self.assertFalse(review_gates(diagnostics)['independent_motion'])
        diagnostics['original_rest_composite_diff'] = {'maxRGBA': 3, 'pixelsOver2': 1}
        self.assertFalse(review_gates(diagnostics)['original_rest'])

    def test_review_counts_independent_moving_weapon_prop_and_pet(self):
        for role in ('weapon', 'prop', 'pet'):
            with self.subTest(role=role):
                modules = [module('head', 'head'), module('item', role)]
                moving = independent_motion_groups({'head': track(2.), 'item': track(6.)}, modules, {'head', 'weapon'})
                self.assertEqual(moving['review_moving_count'], 2)
                self.assertEqual(moving['status'], 'pass')
                for item_track in (track(0.), track(2.)):
                    result = independent_motion_groups({'head': track(2.), 'item': item_track}, modules, ())
                    self.assertEqual(result['review_moving_count'], 1)

    def test_sync_rejects_an_apparent_fix_by_reducing_displacement(self):
        self.assertFalse(synchronization_preserves_amplitude(track(10.), track(6.), (0, 0)))
        self.assertTrue(synchronization_preserves_amplitude(track(10.), track(10.), (0, 0)))
        modules = [module('rear', 'leg', 'L'), module('front', 'leg', 'R')]
        for settings in ({'ratios': {'front': .85}}, {'gain': .9}):
            self.assertEqual(select_non_transitive_pairs([('rear', 'front')], modules, **settings),
                             ([], [['rear', 'front']]))
        data = {'slots': [], 'skins': [{'name': 'default', 'attachments': {}}], 'bones': [{'name': 'torso'}, {'name': 'rear', 'parent': 'torso'},
                          {'name': 'front', 'parent': 'torso', 'x': 100}],
                'animations': {'idle': {'bones': {name: {'rotate': [{'time': 0, 'value': 0},
                    {'time': .5, 'value': angle}, {'time': 1., 'value': 0}]} for name, angle in (('rear', 4), ('front', 8))}}}}
        synced = try_sync_pair(data, modules, ['rear', 'front'], 1., (0., 0.))
        self.assertIsNotNone(synced)
        self.assertEqual(inspect_contact_motion(synced, modules, 1.)['count'], 1)

    def test_both_static_comparisons_allow_two_lsb_but_reject_three(self):
        source = np.array([[[100, 100, 100, 128]]], dtype=np.uint8)
        original = premultiply_rgba(source)
        keys = ('original_material_composite_diff', 'original_rest_composite_diff')
        good = {key: compare_premultiplied_rgba(original, original) for key in keys}
        good['motion_floor'] = {'status': 'pass', 'structure_checked': True,
                                'independent_motion_groups': {'status': 'pass'}}
        for key in keys:
            for amount in (1, 2, 3):
                different = source.copy()
                different[0, 0, 0] += amount * 2
                comparison = compare_premultiplied_rgba(premultiply_rgba(different), original)
                with self.subTest(key=key, max_difference=amount):
                    self.assertEqual(comparison['maxRGBA'], amount)
                    self.assertEqual(comparison['pixelsOver2'], int(amount > 2))
                    diagnostics = dict(good, **{key: comparison})
                    self.assertEqual(original_rest_pass(diagnostics), amount <= 2)
                    # The canonical rest verdict (H1/export, per M5) judges the
                    # PSD chain by the rest composite alone; a degradation that
                    # exists only in the material composite is an ownership/L2
                    # signal, not a rest-fidelity failure. Both still block on
                    # the rest composite itself.
                    rest_canonical = rest_fidelity_pass(diagnostics)
                    if key == 'original_rest_composite_diff':
                        self.assertEqual(rest_canonical, amount <= 2)
                        self.assertEqual(StudioJobManager._canvas_motion_pass({'canvas_diagnostics': diagnostics}), amount <= 2)
                    else:
                        self.assertTrue(rest_canonical)
                        self.assertTrue(StudioJobManager._canvas_motion_pass({'canvas_diagnostics': diagnostics}))
            for invalid in ({'maxRGBA': True, 'pixelsOver2': 0}, {'maxRGBA': 2, 'pixelsOver2': 1}, None):
                self.assertFalse(original_rest_pass(dict(good, **{key: invalid})))

    def test_contour_moves_without_deleting_pixels_or_changing_rest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = root/'outline.png'
            Image.fromarray(np.array([[255, 0]], dtype=np.uint8)).save(mask)
            data = np.array([[[21, 16, 19, 192], [0, 0, 0, 0]]], dtype=np.uint8)
            layers = {'glow': (0, data.copy()), 'blade': (1, np.zeros_like(data))}
            count = reassign_line_art(layers, [{'from_piece': 'glow', 'to_piece': 'blade',
                'mask': str(mask), 'mask_sha256': hashlib.sha256(mask.read_bytes()).hexdigest()}], data, root=root)
            self.assertEqual(count, 1)
            self.assertFalse(layers['glow'][1].any())
            np.testing.assert_array_equal(layers['blade'][1], data)

    def test_two_hands_baked_with_elbows_and_sword_held_together(self):
        modules = [module('torso', 'torso', parent=None), module('arm_left', 'upper_arm', 'L'),
                   module('arm_right', 'upper_arm', 'R'), module('primary', 'forearm', 'L', 'arm_left'),
                   module('secondary', 'forearm', 'R', 'arm_right'), module('sword', 'weapon', parent='primary')]
        positions = [(0, 0), (-35, 0), (36, 0), (13, -30), (-9, -23), (20, 3)]
        skeleton = {'slots': [], 'skins': [{'name': 'default', 'attachments': {}}], 'bones': [{'name': row['bone'], 'x': x, 'y': y, **({'parent': row['parent']} if row['parent'] else {})}
                              for row, (x, y) in zip(modules, positions)],
                    'animations': {'idle': {'bones': {'primary': {'rotate': [{'time': 0., 'value': 0},
                                         {'time': .5, 'value': 2.}, {'time': 1., 'value': 0.}]}}}}}
        contacts = [{'type': role, 'a': {'module': hand}, 'b': {'module': 'sword'}}
                    for role, hand in (('grip', 'primary'), ('secondary_grip', 'secondary'))]
        self.assertEqual(len(inspect_contact_motion(skeleton, modules, 1., contacts=contacts)['grip_failures']), 1)
        result = bake_two_hand_grip(skeleton, modules, ('primary', 'secondary', 'sword'), 1.)
        self.assertIsNotNone(result)
        self.assertEqual(inspect_contact_motion(result, modules, 1., contacts=contacts)['grip_failures'], [])

    def test_grip_contract_bounds_ancestor_motion_and_keeps_both_hands_linked(self):
        from src.pipeline.build_rig import _bake_grips_with_hardware_limits, hardware_world_violations
        from src.studio.vision_schema import VisionReviewRequired

        modules = [module('torso', 'torso', parent=None), module('arm_left', 'upper_arm', 'L'),
                   module('arm_right', 'upper_arm', 'R'), module('primary', 'forearm', 'L', 'arm_left'),
                   module('secondary', 'forearm', 'R', 'arm_right'), module('sword', 'weapon', parent='primary')]
        positions = [(0, 0), (-35, 0), (36, 0), (13, -30), (-9, -23), (20, 3)]
        contacts = [{'type': role, 'a': {'module': hand}, 'b': {'module': 'sword'}}
                    for role, hand in (('grip', 'primary'), ('secondary_grip', 'secondary'))]
        contract = {'generalRig': True, 'modules': modules, 'contacts': contacts}
        sword = {'sword': {'module': 'sword', 'bone': 'sword', 'world': [[255, -28], [260, -26]]}}
        skeleton = {'slots': [], 'skins': [{'name': 'default', 'attachments': {}}],
                    'bones': [dict(name=row['bone'], x=x, y=y, **({'parent': row['parent']} if row['parent'] else {}))
                              for row, (x, y) in zip(modules, positions)]}
        # A1 semantics: a gripped weapon measured against its host. Host
        # motion (translation AND rotation, at any amplitude) cancels out of
        # the residual — carrying the weapon is never a violation. Independent
        # weapon motion still is. The ancestor torso therefore animates freely
        # and the bake never flattens it.
        for degrees in (2.2, .8):
            skeleton['animations'] = {'idle': {'bones': {'torso': {
                'rotate': [{'value': 0.}, {'time': .5, 'value': degrees}, {'time': 1., 'value': 0.}],
                'translate': [{'x': 0., 'y': 0.}, {'time': .5, 'x': 12., 'y': 0.},
                              {'time': 1., 'x': 0., 'y': 0.}],
            }}}}
            self.assertFalse(hardware_world_violations(skeleton, contract, 1., 30, sword))
            bounded, failures = _bake_grips_with_hardware_limits(skeleton, contract, 1., 30, sword)
            self.assertFalse(failures)
            self.assertFalse(hardware_world_violations(bounded, contract, 1., 30, sword))
            # The torso keeps its full authored translation — host motion is
            # legitimate and must never be scaled down.
            self.assertEqual(bounded['animations']['idle']['bones']['torso']['translate'][1]['x'], 12.)
            self.assertEqual(inspect_contact_motion(bounded, modules, 1., contacts=contacts)['grip_failures'], [])
        # And the flip side: independent weapon rotation is still caught even
        # though the host does not move at all.
        skeleton['animations'] = {'idle': {'bones': {'sword': {
            'rotate': [{'value': 0.}, {'time': .5, 'value': 5.}, {'time': 1., 'value': 0.}],
        }, 'torso': {
            'rotate': [{'value': 0.}, {'time': .5, 'value': .8}, {'time': 1., 'value': 0.}],
            'translate': [{'x': 0., 'y': 0.}, {'time': .5, 'x': 12., 'y': 0.},
                          {'time': 1., 'x': 0., 'y': 0.}],
        }}}}
        violations = hardware_world_violations(skeleton, contract, 1., 30, sword)
        self.assertTrue(any(issue.get('degrees', 0) > 2 for issue in violations), violations)
        with self.assertRaises(VisionReviewRequired) as rejected:
            _bake_grips_with_hardware_limits(skeleton, contract, 1., 30, sword)
        self.assertEqual(rejected.exception.code, 'HARDWARE_WORLD_ROTATION')

    def test_incomplete_grip_contract_is_rejected_and_audit_fails_closed(self):
        secondary = {'type': 'secondary_grip', 'a': {'module': 'offhand'}, 'b': {'module': 'blade'}}
        with self.assertRaisesRegex(InvalidGripContract, '主握点'):
            two_hand_grips([secondary])
        with self.assertRaises(InvalidGripContract):
            two_hand_grips([dict(secondary, a=None)])
        with self.assertRaises(InvalidGripContract):
            two_hand_grips([dict(secondary, type='grip'), secondary])
        skeleton = {'slots': [], 'skins': [{'name': 'default', 'attachments': {}}],
                    'bones': [{'name': 'root'}], 'animations': {'idle': {}}}
        result = inspect_contact_motion(skeleton, [], 1., contacts=[secondary])
        self.assertEqual(result['status'], 'fail')
        self.assertIn('主握点', result['grip_contract_error'])
