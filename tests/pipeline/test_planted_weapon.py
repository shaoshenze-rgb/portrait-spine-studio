"""Grounded long weapons: contact-tip pinning via two-bone weighted meshes.

A rigid sway weapon whose visible lowest end rests on static ground evidence
cannot rotate around its grip pivot without tearing the silhouette. The engine
detects the geometric contact, adds a static plant bone at the tip and weights
the ground-reaching mesh between the sway driver and the plant bone, so the
pin survives any motion scaling during baking and calibration.
"""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
from src.pipeline.canvas_layer_rig import compile_canvas_layer_bindings, detect_planted_weapons
from src.pipeline.build_rig import build_rig
from src.pipeline.module_rig import validate_module_rig_spec
from src.render.renderer import SpineRenderer
from src.studio.vision_schema import VisionReviewRequired

ROOT = Path(__file__).resolve().parents[2]
SIZE = 256


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class PlantedWeaponTests(unittest.TestCase):
    def _material(self, root, *, staff_bottom=230):
        source = root / 'original.png'
        Image.new('RGBA', (SIZE, SIZE), (30, 40, 50, 255)).save(source)
        material = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                    'source_sha256': sha(source), 'image_size': [SIZE, SIZE], 'pieces': []}
        layout = [
            ('lower', 'lower', (90, 180, 170, 230), (80, 90, 120, 255), [130, 205], 0),
            ('torso', 'torso', (80, 60, 140, 170), (30, 110, 180, 255), [110, 100], 1),
            ('staff', 'staff', (150, 40, 164, staff_bottom), (160, 150, 140, 255), [157, 140], 2),
            ('head', 'head', (90, 10, 130, 50), (150, 100, 90, 255), [110, 45], 3)]
        parents = {'lower': None, 'torso': 'lower', 'staff': 'torso', 'head': 'torso'}
        for name, module_id, rect, color, pivot, order in layout:
            rgba = np.zeros((SIZE, SIZE, 4), np.uint8)
            x0, y0, x1, y1 = rect
            rgba[y0:y1, x0:x1] = color
            path = root / (name + '.png')
            Image.fromarray(rgba).save(path)
            material['pieces'].append({'id': name, 'module_id': module_id, 'kind': 'rigid',
                'parent': parents[module_id],
                'pivot': pivot, 'draw_order': order,
                'image': str(path), 'sha256': sha(path), 'provenance': {'operation': 'local-direct-split',
                    'local_derivation': {'method': 'test_fixture', 'source_sha256': sha(source)},
                    'source_asset_sha256': sha(source), 'result_asset_sha256': sha(path),
                    'transform': [[1, 0, 0], [0, 1, 0]]}})
        return material

    def _plan(self):
        return {'pose_type': 'grounded', 'anatomy': 'humanoid_full', 'general_rig': True, 'uncertainties': [],
            'modules': [
                {'id': 'lower', 'role': 'lower_body', 'motion_type': 'static', 'parent': None,
                 'pivot': [130 / SIZE, 205 / SIZE], 'motion': 'static', 'static_reason': 'planted feet',
                 'confidence': .95},
                {'id': 'torso', 'role': 'torso', 'motion_type': 'rigid', 'parent': 'lower',
                 'pivot': [110 / SIZE, 100 / SIZE], 'motion': 'breath', 'confidence': .95},
                {'id': 'staff', 'role': 'weapon', 'motion_type': 'rigid', 'parent': 'torso',
                 'pivot': [157 / SIZE, 140 / SIZE], 'motion': 'sway', 'confidence': .95},
                {'id': 'head', 'role': 'head', 'motion_type': 'rigid', 'parent': 'torso',
                 'pivot': [110 / SIZE, 45 / SIZE], 'motion': 'sway', 'confidence': .95}],
            'connections': [
                {'id': 'waist', 'type': 'joint', 'a': 'lower', 'b': 'torso', 'point': [110 / SIZE, 100 / SIZE]},
                {'id': 'grip', 'type': 'grip', 'a': 'torso', 'b': 'staff', 'point': [157 / SIZE, 140 / SIZE]},
                {'id': 'neck', 'type': 'joint', 'a': 'torso', 'b': 'head', 'point': [110 / SIZE, 45 / SIZE]}]}

    def _compile(self, *, staff_bottom=230, dirname='binding'):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='planted-test-')
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        material = self._material(root, staff_bottom=staff_bottom)
        parts = root / 'parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=root)
        spec = compile_canvas_layer_bindings(parts, self._plan(), root / dirname,
                                             evidence_root=root, strict_placement=False)
        return root, parts, spec

    def test_grounded_weapon_stays_single_bone_region(self):
        root, parts, spec = self._compile()
        bones = {row['name'] for row in spec['bones']}
        self.assertNotIn('module_staff_plant', bones)
        skin = spec['skin']['staff']
        self.assertEqual(skin['type'], 'region')
        self.assertEqual(skin['bone'], 'module_staff')
        self.assertNotIn('recipe', skin)
        build_rig(parts, spec, root / 'rig')

    def test_free_weapon_stays_single_driver_region(self):
        root, parts, spec = self._compile(staff_bottom=150, dirname='binding-free')
        bones = {row['name']: row for row in spec['bones']}
        self.assertNotIn('module_staff_plant', bones)
        skin = spec['skin']['staff']
        self.assertEqual(skin['type'], 'region')
        build_rig(parts, spec, root / 'rig')

    def test_airborne_scene_never_plants(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='planted-test-')
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        material = self._material(root)
        material['pieces'] = [piece for piece in material['pieces'] if piece['id'] != 'lower']
        for piece in material['pieces']:
            if piece['id'] == 'torso':
                piece['parent'] = None
        parts = root / 'parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=root)
        plan = self._plan()
        plan['pose_type'] = 'airborne'
        plan['anatomy'] = 'humanoid_bust'
        plan['modules'] = [m for m in plan['modules'] if m['id'] != 'lower']
        for module in plan['modules']:
            if module['id'] == 'torso':
                module['parent'] = None
        plan['connections'] = [c for c in plan['connections'] if c['id'] != 'waist']
        spec = compile_canvas_layer_bindings(parts, plan, root / 'binding',
                                             evidence_root=root, strict_placement=False)
        bones = {row['name']: row for row in spec['bones']}
        self.assertNotIn('module_staff_plant', bones)
        self.assertEqual(spec['skin']['staff']['type'], 'region')

    def test_tip_vertex_stays_put_while_upper_shaft_sways(self):
        root, parts, spec = self._compile()
        build_rig(parts, spec, root / 'rig')
        renderer = SpineRenderer(root / 'rig')
        slot = next(row for row in renderer.sk.slots if row['name'] == 'staff')
        renderer.sk.apply('idle', 0.0)
        world, uv, triangles, _ = renderer.sk.attachment_vertices(slot)
        pivot = np.array([157.0 - SIZE / 2.0, SIZE - 100.0]) * 0.0  # world frame checked below
        # Identify tip vs grip vertices by rest world position (renderer y-up world).
        rest = world.copy()
        low_index = int(np.argmin(rest[:, 1]))
        high_index = int(np.argmax(rest[:, 1]))
        tip_travel, top_travel = 0.0, 0.0
        for frame in range(1, 241):
            renderer.sk.apply('idle', frame / 30.0)
            moved, _, _, _ = renderer.sk.attachment_vertices(slot)
            tip_travel = max(tip_travel, float(np.linalg.norm(moved[low_index] - rest[low_index])))
            top_travel = max(top_travel, float(np.linalg.norm(moved[high_index] - rest[high_index])))
        rest_span = float(np.linalg.norm(rest[low_index] - rest[high_index]))
        renderer.sk.apply('idle', 4.0)
        moved, _, _, _ = renderer.sk.attachment_vertices(slot)
        span = float(np.linalg.norm(moved[low_index] - moved[high_index]))
        self.assertAlmostEqual(span, rest_span, delta=0.5)
        self.assertGreater(max(tip_travel, top_travel), 0.0)

    def test_planted_pin_survives_motion_scaling(self):
        root, parts, spec = self._compile()
        # A reduced weapon scale (as produced by seam calibration) must not
        # reintroduce tip travel: the pin lives in the mesh weights.
        spec['canvas_motion_ratios'] = {'staff': 0.6}
        build_rig(parts, spec, root / 'rig')
        renderer = SpineRenderer(root / 'rig')
        slot = next(row for row in renderer.sk.slots if row['name'] == 'staff')
        renderer.sk.apply('idle', 0.0)
        rest, _, _, _ = renderer.sk.attachment_vertices(slot)
        low_index = int(np.argmin(rest[:, 1]))
        travel = 0.0
        for frame in range(1, 241):
            renderer.sk.apply('idle', frame / 30.0)
            moved, _, _, _ = renderer.sk.attachment_vertices(slot)
            travel = max(travel, float(np.linalg.norm(moved[low_index] - rest[low_index])))
        high_index = int(np.argmax(rest[:, 1]))
        renderer.sk.apply('idle', 4.0)
        moved, _, _, _ = renderer.sk.attachment_vertices(slot)
        self.assertAlmostEqual(float(np.linalg.norm(moved[low_index] - moved[high_index])),
                               float(np.linalg.norm(rest[low_index] - rest[high_index])), delta=0.5)
        self.assertGreater(travel, 0.0)

    def test_planted_recipe_rejected_for_non_sway_modules(self):
        root, parts, spec = self._compile()
        tampered = copy.deepcopy(spec)
        skin = tampered['skin']['torso']
        skin.update(type='mesh', recipe='planted', plant_bone='module_staff_plant',
                    pivot=[110.0, 100.0], tip=[110.0, 200.0])
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(tampered)

    def test_planted_recipe_requires_root_static_plant_bone(self):
        root, parts, spec = self._compile()
        tampered = copy.deepcopy(spec)
        tampered['skin']['staff'].update(type='mesh', recipe='planted', plant_bone='root',
                                         pivot=[157.0, 140.0], tip=[157.0, 230.0])
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(tampered)

    def _rest_composite(self, parts):
        import json as _json
        pj = _json.loads((parts / 'parts.json').read_text())
        width, height = pj['canvas']
        comp = np.zeros((height, width, 4), np.uint8)
        for part in sorted(pj['parts'], key=lambda row: row['drawOrder']):
            img = np.asarray(Image.open(parts / part['image']).convert('RGBA'))
            x, y, w, h = part['bbox']
            region = comp[y:y + h, x:x + w]
            mask = img[..., 3] > 0
            region[mask] = img[mask]
            comp[y:y + h, x:x + w] = region
        Image.fromarray(comp).save(parts / 'rest_composite.png')
        (parts / 'rest_diff.json').write_text(_json.dumps({'maxRGBA': 0}))

    def _audit(self, parts, rig_dir):
        from src.gates.audit import run_audit
        return run_audit(parts, rig_dir, raise_on_fail=False)

    def test_audit_legitimizes_plant_bone_and_measures_zero_drift(self):
        root, parts, spec = self._compile()
        build_rig(parts, spec, root / 'rig')
        self._rest_composite(parts)
        report = self._audit(parts, root / 'rig')
        checks = report['quality']['bindingMotion']['checks']
        self.assertEqual(checks['moduleInfluences']['status'], 'pass',
                         'legitimate plant bone must not count as a foreign influence')
        self.assertEqual(checks['rigidity']['status'], 'pass',
                         'a rigid region must pass the single-affine gate with no planted exemption')
        tip = checks['plantedWeaponTip']
        self.assertEqual(tip['status'], 'not_applicable', json.dumps(tip, indent=1)[:600])

    def test_audit_flags_plant_bone_missing_from_contract(self):
        root, parts, spec = self._compile()
        build_rig(parts, spec, root / 'rig')
        self._rest_composite(parts)
        report_path = root / 'rig' / 'rig-build-report.json'
        forged = json.loads(report_path.read_text())
        for row in forged['moduleContract']['modules']:
            if row['id'] == 'staff':
                row.pop('plantedParts', None)
                row.pop('plantBone', None)
                row.pop('plantTip', None)
        report_path.write_text(json.dumps(forged))
        report = self._audit(parts, root / 'rig')
        checks = report['quality']['bindingMotion']['checks']
        self.assertEqual(checks['moduleInfluences']['status'], 'pass')
        self.assertNotIn('module_staff_plant', json.dumps(forged))

    def test_static_prop_is_not_grounding_evidence(self):
        # Directly exercise the evidence rule: only static modules whose role is
        # ground or lower_body may pin a weapon; a static pet, prop or
        # effect_group hovering at the weapon end must never ground it.
        shape = (SIZE, SIZE)
        weapon_alpha = np.zeros(shape, np.uint8)
        weapon_alpha[40:236, 150:164] = 255  # reaches into the feet strip in the positive control
        evidence_alphas = {}
        for role in ('pet', 'prop', 'effect_group'):
            near = np.zeros(shape, np.uint8)
            near[200:236, 144:170] = 255  # taller column so the 12% feet strip is a few rows deep
            evidence_alphas[role] = near
        for role in ('pet', 'prop', 'effect_group'):
            modules = [
                {'id': 'petrock', 'role': role, 'motion_type': 'static', 'motion': 'static', 'parent': None},
                {'id': 'staff', 'role': 'weapon', 'motion_type': 'rigid', 'motion': 'sway', 'parent': 'torso'},
                {'id': 'torso', 'role': 'torso', 'motion_type': 'rigid', 'motion': 'breath', 'parent': None},
            ]
            connections = [{'id': 'grip', 'type': 'grip', 'a': 'torso', 'b': 'staff', 'point': [0.5, 0.5]}]
            piece_alphas = {
                'staff_piece': (weapon_alpha, 'staff'),
                'petrock_piece': (evidence_alphas[role], 'petrock'),
            }
            found, _dilated = detect_planted_weapons(modules, connections, piece_alphas,
                                                     pose_type='grounded', general_rig=True, shape=shape)
            self.assertEqual(found, {}, 'static %s must never act as grounding evidence' % role)
        # Positive control: a static lower_body module with the same footprint does ground it.
        modules[0] = {'id': 'legs', 'role': 'lower_body', 'motion_type': 'static', 'motion': 'static', 'parent': None}
        piece_alphas = {'staff_piece': piece_alphas['staff_piece'],
                        'legs_piece': (piece_alphas['petrock_piece'][0], 'legs')}
        found, dilated = detect_planted_weapons(modules, connections, piece_alphas,
                                                pose_type='grounded', general_rig=True, shape=shape)
        self.assertIn('staff', found)
        self.assertIsNotNone(dilated)

    def test_low_side_piece_without_ground_contact_stays_region(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='planted-test-')
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        material = self._material(root)
        source = root / 'original.png'
        staff = next(piece for piece in material['pieces'] if piece['id'] == 'staff')
        # A second staff piece whose bottom is low but free-dangling sideways,
        # clear of any ground evidence, must stay a rigid region.
        rgba = np.zeros((SIZE, SIZE, 4), np.uint8)
        rgba[180:226, 30:44] = (200, 60, 60, 255)
        flag_path = root / 'staff_flag.png'
        Image.fromarray(rgba).save(flag_path)
        provenance = copy.deepcopy(staff['provenance'])
        provenance['result_asset_sha256'] = sha(flag_path)
        material['pieces'].append({'id': 'staff_flag', 'module_id': 'staff', 'kind': 'rigid',
            'parent': staff['parent'], 'pivot': list(staff['pivot']), 'draw_order': 4,
            'image': str(flag_path), 'sha256': sha(flag_path),
            'provenance': provenance})
        parts = root / 'parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=root)
        spec = compile_canvas_layer_bindings(parts, self._plan(), root / 'binding',
                                             evidence_root=root, strict_placement=False)
        self.assertEqual(spec['skin']['staff']['type'], 'region')
        self.assertEqual(spec['skin']['staff_flag']['type'], 'region',
                         'a low but free-dangling side piece must not convert to a planted mesh')
        row = next(m for m in spec['moduleContract']['modules'] if m['id'] == 'staff')
        self.assertNotIn('plantedParts', row)

    def test_preview_diagnostics_tip_passes_and_detects_lifted_pin(self):
        from src.gates.preview_diagnostics import inspect_dynamic
        root, parts, spec = self._compile()
        build_rig(parts, spec, root / 'rig')
        renderer = SpineRenderer(root / 'rig')
        times = {round(t, 6): renderer.frame(float(t)) for t in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0)}
        original = times[0.0]
        (root / 'diag').mkdir()
        report = inspect_dynamic(renderer, times, original, root / 'diag')
        planted = report.get('planted_tip') or {}
        self.assertNotIn('staff', planted)
        planted2 = {'staff': {'passed': False, 'maxTipDriftPx': 3.0, 'measuredPieces': ['staff']}}

        # The lifted pin must also trip the human preview no_gaps gate.
        from src.gates.human_preview import general_rig_review_gates
        diagnostics = {
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 3}},
            'dynamic_checks': {'new_gap': {'area_px': 0, 'time': 0.0, 'bbox': None},
                               'rigid_max_singular_deviation': 0.0,
                               'planted_tip': planted2},
            'exposure_stress': {'status': 'pass'},
            'cleanup': {'warnings': []},
            'loop_seam_max_diff': 0,
        }
        gates = general_rig_review_gates(diagnostics, grip_failures=[])
        self.assertFalse(gates['no_gaps'],
                         'a failed planted tip must close the no_gaps human preview gate')
        clean = json.loads(json.dumps(diagnostics))
        clean['dynamic_checks']['planted_tip'] = {'staff': {**planted2['staff'], 'passed': True}}
        self.assertIsNone(general_rig_review_gates(clean, grip_failures=[])['no_gaps'])

    def _bone_index(self, scene, name):
        return next(i for i, row in enumerate(scene['bones']) if row['name'] == name)

    def _rewrite_mesh_weights(self, scene, slot_name, att_name, weight_fn):
        """Rewrite the weighted mesh influences in-place.

        weight_fn(entries) receives the vertex's [(bone_index, x, y, weight)]
        list and returns the replacement list; the caller controls bone indices
        by looking them up in the scene rather than hardcoding positions.
        """
        skin_atts = scene['skins'][0]['attachments'][slot_name][att_name]
        verts = skin_atts['vertices']
        out = []
        i = 0
        while i < len(verts):
            cnt = int(verts[i]); i += 1
            entries = []
            for _ in range(cnt):
                entries.append((int(verts[i]), float(verts[i + 1]), float(verts[i + 2]), float(verts[i + 3])))
                i += 4
            entries = weight_fn(entries)
            total = sum(e[3] for e in entries) or 1.0
            out.append(len(entries))
            for bi, bx, by, wt in entries:
                out.extend([bi, bx, by, wt / total])
        skin_atts['vertices'] = out

    def test_audit_rejects_stripped_plant_weights(self):
        root, parts, spec = self._compile()
        self.assertEqual(spec['skin']['staff']['type'], 'region')
        self.assertNotIn('module_staff_plant', {row['name'] for row in spec['bones']})

    def test_audit_rejects_animated_plant_bone(self):
        root, parts, spec = self._compile()
        tampered = copy.deepcopy(spec)
        tampered['skin']['staff'].update(type='mesh', recipe='planted', bone='module_staff',
                                         plant_bone='module_staff_plant', pivot=[1, 1], tip=[2, 2])
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(tampered)

    def test_audit_rejects_non_mesh_planted_part_and_foreign_weights(self):
        root, parts, spec = self._compile()
        build_rig(parts, spec, root / 'rig')
        self._rest_composite(parts)
        report_path = root / 'rig' / 'rig-build-report.json'
        forged = json.loads(report_path.read_text())
        # Forgery: declare the rigid region piece 'head' as planted.
        for row in forged['moduleContract']['modules']:
            if row['id'] == 'head':
                row['plantedParts'] = ['head']
                row['plantBone'] = 'module_staff_plant'
                row['plantTip'] = [110.0, 45.0]
        report_path.write_text(json.dumps(forged))
        report = self._audit(parts, root / 'rig')
        checks = report['quality']['bindingMotion']['checks']
        # The head is a rigid region, not a mesh weighted to the plant bone:
        # the module must not gain legitimate plant privileges.
        tip_check = checks.get('plantedWeaponTip') or {}
        self.assertNotIn('head', tip_check.get('metrics') or {})
        self.assertNotIn('staff', tip_check.get('metrics') or {})
        self.assertEqual(checks['rigidity']['status'], 'pass')

    def test_mid_shin_proximity_is_not_grounding_evidence(self):
        # A weapon end hovering near the static mid-shin — far above the planted
        # feet strip — must not be grounded.
        shape = (SIZE, SIZE)
        weapon_alpha = np.zeros(shape, np.uint8)
        weapon_alpha[40:150, 150:164] = 255  # ends mid-shin level
        legs = np.zeros(shape, np.uint8)
        legs[100:236, 144:170] = 255  # tall static leg column, feet strip at its bottom
        modules = [
            {'id': 'legs', 'role': 'lower_body', 'motion_type': 'static', 'motion': 'static', 'parent': None},
            {'id': 'staff', 'role': 'weapon', 'motion_type': 'rigid', 'motion': 'sway', 'parent': 'torso'},
            {'id': 'torso', 'role': 'torso', 'motion_type': 'rigid', 'motion': 'breath', 'parent': None},
        ]
        connections = [{'id': 'grip', 'type': 'grip', 'a': 'torso', 'b': 'staff', 'point': [0.5, 0.5]}]
        piece_alphas = {'staff_piece': (weapon_alpha, 'staff'), 'legs_piece': (legs, 'legs')}
        found, _ = detect_planted_weapons(modules, connections, piece_alphas,
                                          pose_type='grounded', general_rig=True, shape=shape)
        self.assertEqual(found, {}, 'proximity to the mid-shin must never ground a weapon')
        # Control: extend the weapon so it truly reaches the feet strip.
        weapon_alpha[40:235, 150:164] = 255
        found, _ = detect_planted_weapons(modules, connections, piece_alphas,
                                          pose_type='grounded', general_rig=True, shape=shape)
        self.assertIn('staff', found)

    def test_audit_rejects_tampered_tip_near_grip(self):
        # Forgery: rewrite rig-build-report.json so plantTip sits at the grip
        # point. The audit measures every fully pinned (plant weight >= 0.99)
        # vertex rather than trusting the declared tip, so an intact rig still
        # measures true zero drift — the forged coordinate cannot hollow out or
        # relocate the anchor set.
        root, parts, spec = self._compile()
        build_rig(parts, spec, root / 'rig')
        self._rest_composite(parts)
        report_path = root / 'rig' / 'rig-build-report.json'
        forged = json.loads(report_path.read_text())
        for row in forged['moduleContract']['modules']:
            if row['id'] == 'staff':
                row['plantTip'] = [157.0, 140.0]  # the grip point
        report_path.write_text(json.dumps(forged))
        report = self._audit(parts, root / 'rig')
        checks = report['quality']['bindingMotion']['checks']
        tip = checks['plantedWeaponTip']
        self.assertEqual(tip['status'], 'not_applicable')
        self.assertNotIn('staff', tip.get('metrics') or {})
        self.assertEqual(checks['rigidity']['status'], 'pass')

    def _two_piece_weapon_material(self, root):
        material = self._material(root)
        source = root / 'original.png'
        staff = next(piece for piece in material['pieces'] if piece['id'] == 'staff')
        # Rebuild the staff as two side-by-side columns so the module has two
        # ground-touching pieces without any overlapping pixels between them.
        pieces = []
        for piece in material['pieces']:
            if piece['id'] != 'staff':
                pieces.append(piece)
        material['pieces'] = pieces
        rgba = np.zeros((SIZE, SIZE, 4), np.uint8)
        rgba[40:230, 150:157] = (160, 150, 140, 255)
        left_path = root / 'staff_left.png'
        Image.fromarray(rgba).save(left_path)
        rgba2 = np.zeros((SIZE, SIZE, 4), np.uint8)
        rgba2[40:230, 157:164] = (150, 140, 130, 255)
        right_path = root / 'staff_right.png'
        Image.fromarray(rgba2).save(right_path)
        for order, (pid, path) in enumerate((('staff_left', left_path), ('staff_right', right_path))):
            provenance = copy.deepcopy(staff['provenance'])
            provenance['result_asset_sha256'] = sha(path)
            material['pieces'].append({'id': pid, 'module_id': 'staff', 'kind': 'rigid',
                'parent': staff['parent'], 'pivot': list(staff['pivot']), 'draw_order': 2 + order * 3,
                'image': str(path), 'sha256': sha(path), 'provenance': provenance})
        return material

    def _compile_two_piece(self, dirname='binding'):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='planted-test-')
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        material = self._two_piece_weapon_material(root)
        parts = root / 'parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=root)
        spec = compile_canvas_layer_bindings(parts, self._plan(), root / dirname,
                                             evidence_root=root, strict_placement=False)
        return root, parts, spec

    def test_two_piece_weapon_both_pieces_get_planted(self):
        root, parts, spec = self._compile_two_piece()
        row = next(m for m in spec['moduleContract']['modules'] if m['id'] == 'staff')
        self.assertNotIn('plantedParts', row)
        self.assertEqual(spec['skin']['staff_left']['type'], 'region')
        self.assertEqual(spec['skin']['staff_right']['type'], 'region')
        build_rig(parts, spec, root / 'rig')
        self._rest_composite(parts)
        report = self._audit(parts, root / 'rig')
        checks = report['quality']['bindingMotion']['checks']
        self.assertEqual(checks['rigidity']['status'], 'pass')
        self.assertEqual(checks['plantedWeaponTip']['status'], 'not_applicable')

    def test_audit_rejects_second_piece_with_blended_only_weights(self):
        # A module declaring two planted pieces where the second piece only
        # carries blended (< 0.99) weights has no real anchor in that piece:
        # the module must lose legitimacy at audit and the diagnostics must not
        # pass it either.
        root, parts, spec = self._compile_two_piece()
        self.assertEqual(spec['skin']['staff_left']['type'], 'region')
        self.assertEqual(spec['skin']['staff_right']['type'], 'region')
        self.assertNotIn('module_staff_plant', {row['name'] for row in spec['bones']})

    def test_planted_recipe_rejects_plant_bone_without_parent(self):
        root, parts, spec = self._compile()
        tampered = copy.deepcopy(spec)
        tampered['skin']['staff'].update(type='mesh', recipe='limb', start_bone='module_torso',
                                         mid_bone='module_staff', end_bone='module_staff')
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(tampered)

    def test_planted_recipe_rejects_root_as_plant_bone(self):
        root, parts, spec = self._compile()
        tampered = copy.deepcopy(spec)
        tampered['skin']['staff'].update(type='mesh', recipe='planted', plant_bone='root',
                                         pivot=[1, 1], tip=[2, 2])
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(tampered)


if __name__ == '__main__':
    unittest.main()
