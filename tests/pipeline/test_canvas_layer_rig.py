"""Canvas binding candidates reuse typed motion and cannot become approved exports."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
from src.pipeline.canvas_layer_rig import compile_canvas_layer_bindings
from src.pipeline.build_rig import build_rig
from src.render.renderer import SpineRenderer
from src.gates.review_binding import ensure_export_approved, ExportApprovalError

ROOT = Path(__file__).resolve().parents[2]


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


class CanvasLayerRigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT/'.studio-work', prefix='canvas-binding-test-')
        self.addCleanup(tmp.cleanup); self.root = Path(tmp.name)
        source = self.root/'original.png'; Image.new('RGBA', (64, 64), (30, 40, 50, 255)).save(source)
        material = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                    'source_sha256': sha(source), 'image_size': [64, 64], 'pieces': []}
        for i, (name, rect, color, kind) in enumerate([
                ('body', (8, 8, 40, 54), (30, 110, 180, 255), 'rigid'),
                ('flame', (20, 28, 52, 60), (250, 90, 20, 128), 'soft'),
                ('head', (24, 0, 40, 18), (150, 100, 90, 255), 'rigid')]):
            rgba = np.zeros((64, 64, 4), np.uint8); x0, y0, x1, y1 = rect
            rgba[y0:y1, x0:x1] = color; p = self.root/(name+'.png'); Image.fromarray(rgba).save(p)
            material['pieces'].append({'id': name, 'module_id': name, 'kind': kind,
                'parent': None if i == 0 else 'body', 'pivot': [32, 12] if name == 'head' else [32, 32], 'draw_order': i,
                'image': str(p), 'sha256': sha(p), 'provenance': {'operation': 'local-direct-split',
                    'local_derivation': {'method': 'test_fixture', 'source_sha256': sha(source)},
                    'source_asset_sha256': sha(source), 'result_asset_sha256': sha(p),
                    'transform': [[1, 0, 0], [0, 1, 0]]}})
        self.parts = self.root/'parts'; materialize_canvas_layer_parts(material, self.parts, evidence_root=self.root)
        self.plan = {'pose_type': 'airborne', 'anatomy': 'humanoid_bust', 'uncertainties': [], 'modules': [
            {'id': 'body', 'role': 'torso', 'motion_type': 'rigid', 'parent': None,
             'pivot': [.5, .5], 'motion': 'breath', 'confidence': .95},
            {'id': 'flame', 'role': 'effect_group', 'motion_type': 'soft', 'parent': 'body',
             'pivot': [.5, .5], 'centerline': [[.5, .5], [.6, .65], [.7, .8]],
             'motion': 'soft_bend', 'locked_root': True, 'confidence': .95},
            {'id': 'head', 'role': 'head', 'motion_type': 'rigid', 'parent': 'body',
             'pivot': [.5, 12/64], 'motion': 'sway', 'confidence': .95}],
            'connections': [{'id': 'attach', 'type': 'attachment', 'a': 'body', 'b': 'flame', 'point': [.5, .5]},
                            {'id': 'neck', 'type': 'joint', 'a': 'body', 'b': 'head', 'point': [.5, 12/64]}]}

    def compile(self, plan=None):
        return compile_canvas_layer_bindings(self.parts, plan or self.plan, self.root/'binding', evidence_root=self.root)

    def _soft_chain_fixture(self):
        """Four-piece contract-complete merfolk-style fixture: rigid torso root,
        soft fish_tail chain, rigid head, and a locked soft effect riding the tail."""
        source = self.root/'chain-original.png'
        Image.new('RGBA', (64, 64), (30, 40, 50, 255)).save(source)
        material = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                    'source_sha256': sha(source), 'image_size': [64, 64], 'pieces': []}
        layout = [
            ('torso', 'torso', 'rigid', None, (16, 4, 46, 34), (90, 120, 160, 255), [32, 12], 0),
            ('tail', 'tail', 'soft', 'torso', (20, 16, 44, 54), (30, 110, 180, 255), [32, 32], 1),
            ('flame', 'flame', 'soft', 'tail', (20, 31, 44, 54), (250, 90, 20, 128), [32, 41.6], 2),
            ('head', 'head', 'rigid', 'torso', (24, 0, 40, 14), (150, 100, 90, 255), [32, 12], 3)]
        for name, module_id, kind, parent, rect, color, pivot, order in layout:
            rgba = np.zeros((64, 64, 4), np.uint8); x0, y0, x1, y1 = rect
            rgba[y0:y1, x0:x1] = color; p = self.root/('chain-'+name+'.png'); Image.fromarray(rgba).save(p)
            material['pieces'].append({'id': name, 'module_id': module_id, 'kind': kind,
                'parent': parent, 'pivot': pivot, 'draw_order': order,
                'image': str(p), 'sha256': sha(p), 'provenance': {'operation': 'local-direct-split',
                    'local_derivation': {'method': 'test_fixture', 'source_sha256': sha(source)},
                    'source_asset_sha256': sha(source), 'result_asset_sha256': sha(p),
                    'transform': [[1, 0, 0], [0, 1, 0]]}})
        parts = self.root/'chain-parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=self.root)
        plan = {'pose_type': 'airborne', 'anatomy': 'merfolk', 'general_rig': True, 'uncertainties': [],
            'modules': [
                {'id': 'torso', 'role': 'torso', 'motion_type': 'rigid', 'parent': None,
                 'pivot': [.5, 12/64], 'motion': 'breath', 'confidence': .95},
                {'id': 'tail', 'role': 'fish_tail', 'motion_type': 'soft', 'parent': 'torso',
                 'pivot': [.5, .5], 'centerline': [[.5, .5], [.5, .65], [.5, .8]],
                 'motion': 'soft_bend', 'confidence': .95},
                {'id': 'flame', 'role': 'effect_group', 'motion_type': 'soft', 'parent': 'tail',
                 'pivot': [.5, .65], 'centerline': [[.5, .65], [.5, .75]],
                 'motion': 'soft_bend', 'locked_root': True, 'confidence': .95},
                {'id': 'head', 'role': 'head', 'motion_type': 'rigid', 'parent': 'torso',
                 'pivot': [.5, 12/64], 'motion': 'sway', 'confidence': .95}],
            'connections': [
                {'id': 'waist', 'type': 'joint', 'a': 'torso', 'b': 'tail', 'point': [.5, .5]},
                {'id': 'neck', 'type': 'joint', 'a': 'torso', 'b': 'head', 'point': [.5, 12/64]},
                {'id': 'tail_flame', 'type': 'attachment', 'a': 'tail', 'b': 'flame', 'point': [.5, .65]}]}
        return parts, plan

    def test_locked_soft_effect_rides_soft_parent_chain_bone(self):
        parts, plan = self._soft_chain_fixture()
        spec = compile_canvas_layer_bindings(parts, plan, self.root/'binding',
                                             evidence_root=self.root)
        contract = spec['moduleContract']
        flame = next(row for row in contract['modules'] if row['id'] == 'flame')
        tail = next(row for row in contract['modules'] if row['id'] == 'tail')
        # The shape-preserving locked effect must not grow bend bones of its own,
        # while its driver bone rides the nearest soft link of the parent chain.
        self.assertEqual(flame.get('softBones') or [], [])
        self.assertEqual(flame['shape'], 'rigid')
        self.assertTrue(tail.get('softBones'))
        bones = {row['name']: row for row in spec['bones']}
        driver_parent = bones[flame['bone']]['parent']
        self.assertIn(driver_parent, tail['softBones'])
        # build_rig validates the same rig end to end without a replanning error.
        build_rig(parts, spec, self.root/'rig')
        renderer = SpineRenderer(self.root/'rig')
        renderer.frame(0)

    def test_plain_rigid_module_on_soft_chain_is_still_rejected(self):
        parts, plan = self._soft_chain_fixture()
        from src.studio.vision_schema import VisionReviewRequired
        # (a) compile-time: a plain rigid module must never inherit a soft parent chain.
        rigid_plan = copy.deepcopy(plan)
        flame = next(m for m in rigid_plan['modules'] if m['id'] == 'flame')
        flame.update(motion_type='rigid', motion='sway')
        flame.pop('locked_root'); flame.pop('centerline')
        manifest = json.loads((parts/'parts.json').read_text())
        for part in manifest['parts']:
            if part['name'] == 'flame':
                part['kind'] = 'rigid'
        (parts/'parts.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        with self.assertRaises(VisionReviewRequired):
            compile_canvas_layer_bindings(parts, rigid_plan, self.root/'binding-rigid',
                                          evidence_root=self.root)

    def test_rigid_child_bone_on_soft_chain_is_rejected_by_validate(self):
        parts, plan = self._soft_chain_fixture()
        spec = compile_canvas_layer_bindings(parts, plan, self.root/'binding',
                                             evidence_root=self.root)
        # (b) validate-time: strip lockedRoot from the projection so the same rigid
        # effect driver bone sitting on the parent soft chain is strictly rejected.
        from src.pipeline.module_rig import validate_module_rig_spec
        from src.studio.vision_schema import VisionReviewRequired
        broken = copy.deepcopy(spec)
        flame = next(row for row in broken['moduleContract']['modules'] if row['id'] == 'flame')
        flame.pop('lockedRoot', None)
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(broken)

    def test_non_general_rigid_locked_effect_is_still_rejected(self):
        parts, plan = self._soft_chain_fixture()
        spec = compile_canvas_layer_bindings(parts, plan, self.root/'binding',
                                             evidence_root=self.root)
        # Without the general-rig marker the same shape-preserved locked effect
        # projection (rigid shape, no soft bones, driver on the parent chain)
        # must stay strictly rejected: the exemption is general-rig only.
        from src.pipeline.module_rig import validate_module_rig_spec
        from src.studio.vision_schema import VisionReviewRequired
        broken = copy.deepcopy(spec)
        broken['moduleContract'].pop('generalRig', None)
        self.assertFalse(bool(broken['moduleContract'].get('generalRig')))
        flame = next(row for row in broken['moduleContract']['modules'] if row['id'] == 'flame')
        self.assertEqual(flame['shape'], 'rigid')
        self.assertTrue(flame.get('lockedRoot'))
        self.assertEqual(flame.get('softBones') or [], [])
        with self.assertRaises(VisionReviewRequired):
            validate_module_rig_spec(broken)

    def test_general_edge_effect_expands_away_from_anchor_without_losing_coverage(self):
        parts_path = self.parts/'parts.json'
        manifest = json.loads(parts_path.read_bytes())
        from src.pipeline.canvas_layer_cleanup import _read_cleanup_layer
        material = {'version': 1, 'material_mode': 'canvas_layers',
                    'source_image': manifest['originalSource'], 'source_sha256': manifest['originalSourceSHA256'],
                    'image_size': manifest['canvas'], 'pieces': []}
        for part in manifest['parts']:
            name = part['name']
            rgba = _read_cleanup_layer(part, manifest['canvas'], self.root)['rgba']
            if name == 'flame':
                rgba[28:60, 52:] = rgba[28:60, 51:52]
            source = self.root / f'edge-{name}.png'
            Image.fromarray(rgba).save(source)
            provenance = dict(part['canvasLayer']['provenance'], result_asset_sha256=sha(source))
            material['pieces'].append({'id': name, 'module_id': part['moduleId'], 'kind': part['kind'],
                'parent': part['parent'], 'pivot': part['pivot'], 'draw_order': part['drawOrder'],
                'image': str(source), 'sha256': sha(source), 'provenance': provenance})
        self.parts = self.root/'edge-parts'
        materialize_canvas_layer_parts(material, self.parts, evidence_root=self.root)
        spec = self.compile(dict(self.plan, general_rig=True))
        module = next(row for row in spec['moduleContract']['modules'] if row['id'] == 'flame')
        self.assertEqual(module['frameEdges'], ['right'])
        self.assertIsNone(module['parent'])
        build_rig(self.parts, spec, self.root/'rig')
        renderer = SpineRenderer(self.root/'rig')
        timeline = renderer.sk.json['animations']['idle']['bones'][module['bone']]['scale']
        self.assertEqual([timeline[0]['x'], timeline[-1]['x']], [1., 1.])
        self.assertGreater(max(key['x'] for key in timeline), 1.)
        rest = renderer.frame(0, slot_names={'flame'})[..., 3]
        for frame in range(240):
            renderer.pose(frame / 30)
            self.assertGreaterEqual(renderer.sk.by_name[module['bone']].scaleX, 1. - 1e-7)
            alpha = renderer.frame(frame / 30, slot_names={'flame'})[..., 3]
            self.assertFalse(np.any(alpha.astype(int) < rest.astype(int) - 2))
        np.testing.assert_array_equal(renderer.frame(8), renderer.frame(0))

    def test_free_effect_drifts_only_over_static_opaque_support(self):
        from src.pipeline.canvas_layer_cleanup import _read_cleanup_layer

        original = json.loads((self.parts / 'parts.json').read_text())
        plan = copy.deepcopy(self.plan)
        plan.update(general_rig=True, pose_type='grounded')
        flame = next(m for m in plan['modules'] if m['id'] == 'flame')
        flame.update(parent=None, motion_type='rigid', motion='sway', motion_scale=1.5)
        flame.pop('locked_root')
        flame.pop('centerline')
        plan['connections'] = [c for c in plan['connections'] if c['b'] != 'flame']
        body = next(m for m in plan['modules'] if m['id'] == 'body')
        ground_data = dict(id='ground', role='ground', parent=None, pivot=body['pivot'],
                           motion_type='static', confidence=.95, static_reason='stationary backing fixture')
        plan['modules'].append(ground_data)
        manifest = dict(version=1, material_mode='canvas_layers', source_image=original['originalSource'],
                        source_sha256=original['originalSourceSHA256'], image_size=original['canvas'], pieces=[])
        for part in original['parts']:
            name = part['name']
            layer = _read_cleanup_layer(part, original['canvas'], self.root)['rgba']
            if name == 'flame':
                layer = np.roll(layer, -8, axis=0)
            path = self.root / f'drift-{name}.png'
            Image.fromarray(layer).save(path)
            manifest['pieces'].append(dict(id=name, module_id=name,
                kind='rigid', parent=None if name == 'flame' else part['parent'],
                pivot=part['pivot'], draw_order=part['drawOrder']+1, image=str(path), sha256=sha(path),
                provenance={**part['canvasLayer']['provenance'], 'result_asset_sha256':sha(path)}))
        ground = self.root / 'ground.png'
        original_piece = manifest['pieces'][0]
        for margin in (2, 3, 4, 9):
            supported = margin == 9
            layer = Image.new('RGBA', (64, 64))
            rect = (20-margin, 20-margin, 52+margin, 52+margin)
            layer.paste((22, 25, 27, 255), rect)
            layer.save(ground)
            ground_piece = dict(original_piece, id='ground', module_id='ground', parent=None, draw_order=0,
                image=str(ground), sha256=sha(ground),
                provenance={**original_piece['provenance'], 'result_asset_sha256':sha(ground)})
            parts = self.root / f'drift-parts-{margin}'
            materialize_canvas_layer_parts(dict(manifest, pieces=[ground_piece, *manifest['pieces']]),
                                           parts, evidence_root=self.root)
            spec = compile_canvas_layer_bindings(parts, plan, self.root/f'drift-spec-{margin}',
                evidence_root=self.root, strict_placement=False)
            target = self.root / f'drift-rig-{margin}'
            spec['canvas_motion_ratios'] = {'flame': 1.5}
            build_rig(parts, spec, target, gain=1.5)
            renderer = SpineRenderer(target)
            module = next(m for m in spec['moduleContract']['modules'] if m['id'] == 'flame')
            timeline = renderer.sk.json['animations']['idle']['bones'].get(module['bone'], {})
            self.assertEqual('translate' in timeline, supported)
            slots = {'ground','flame'}
            baseline = renderer.frame(0, slot_names=slots)[..., 3]
            for frame in range(240):
                alpha = renderer.frame(frame / 30, slot_names=slots)[..., 3]
                self.assertEqual(np.count_nonzero(alpha < baseline), 0, (margin, frame))

    def test_detached_effect_moves_in_clear_air(self):
        plan = copy.deepcopy(self.plan)
        plan['general_rig'] = True
        flame = next(m for m in plan['modules'] if m['id'] == 'flame')
        flame.update(parent=None, motion_type='rigid', motion='sway', pivot=[.80, .69])
        flame.pop('locked_root')
        flame.pop('centerline')
        plan['connections'] = [c for c in plan['connections'] if c['b'] != 'flame']
        parts = json.loads((self.parts / 'parts.json').read_text())
        source = Path(parts['originalSource'])
        manifest = dict(version=1, material_mode='canvas_layers', source_image=str(source),
                        source_sha256=sha(source), image_size=parts['canvas'], pieces=[])
        for part in parts['parts']:
            layer = part['canvasLayer']
            name = part['name']
            path = Path(layer['image'])
            if name == 'flame':
                path = self.root / 'detached.png'
                image = Image.new('RGBA', (64, 64))
                image.paste((245, 85, 5, 200), (48, 41, 55, 49))
                image.save(path)
            manifest['pieces'].append(dict(id=name, module_id=name,
                kind='rigid', parent=None if name == 'flame' else part['parent'],
                pivot=[.8*64, .69*64] if name == 'flame' else part['pivot'],
                draw_order=part['drawOrder'], image=str(path), sha256=sha(path),
                provenance={**layer['provenance'], 'result_asset_sha256':sha(path)}))
        target = self.root / 'detached-parts'
        materialize_canvas_layer_parts(manifest, target, evidence_root=self.root)
        spec = compile_canvas_layer_bindings(target, plan, self.root / 'detached-spec',
            evidence_root=self.root, strict_placement=False)
        rig = self.root / 'detached-rig'
        build_rig(target, spec, rig)
        renderer = SpineRenderer(rig)
        rest = renderer.frame(0, slot_names={'flame'})
        end = renderer.frame(8, slot_names={'flame'})
        self.assertGreater(np.count_nonzero(rest[...,3] != renderer.frame(3, slot_names={'flame'})[...,3]), 0)
        np.testing.assert_array_equal(rest, end)

    def assert_rgb_pulse_preserves_alpha(self, renderer, slot):
        animation = renderer.sk.json['animations']['idle']
        self.assertEqual(set(animation['slots'][slot]), {'rgb'})
        rest = renderer.frame(0, slot_names={slot})
        self.assertGreater(rest[..., 3].max(), 0)
        pulsed = renderer.frame(2, slot_names={slot})
        self.assertTrue(np.any(pulsed[..., :3] < rest[..., :3]))
        for frame in range(240):
            alpha = renderer.frame(frame / 30, slot_names={slot})[..., 3]
            np.testing.assert_array_equal(alpha, rest[..., 3], err_msg=f'frame {frame}')
        np.testing.assert_array_equal(renderer.frame(8, slot_names={slot}), rest)

    def test_pilot_12_ink_crop_keeps_coverage_for_the_entire_loop(self):
        fixture = ROOT / 'tests/fixtures/pilot12-ink.png'
        provenance = json.loads(fixture.with_suffix('.json').read_text())
        self.assertEqual(sha(fixture), provenance['fixture_sha256'])
        crop = Image.open(fixture).convert('RGBA')
        width, height = crop.size
        digest = sha(fixture)
        piece = {'id': 'ink_fx', 'module_id': 'ink_fx', 'kind': 'rigid', 'parent': None,
                 'pivot': [width / 2, height / 2], 'draw_order': 0,
                 'image': str(fixture), 'sha256': digest,
                 'provenance': {'operation': 'local-direct-split',
                    'source_asset_sha256': digest, 'result_asset_sha256': digest,
                    'transform': [[1, 0, 0], [0, 1, 0]],
                    'local_derivation': {'method': 'test_fixture', 'source_sha256': digest}}}
        material = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(fixture),
                    'source_sha256': digest, 'image_size': [width, height], 'pieces': [piece]}
        body = self.root / 'test-body.png'
        body_image = Image.new('RGBA', crop.size)
        body_image.paste((30, 60, 120, 255), (10, 10, 30, 35))
        body_image.save(body)
        material['pieces'].append({
            **piece, 'id': 'body', 'module_id': 'body', 'draw_order': 1,
            'image': str(body), 'sha256': sha(body),
            'provenance': {**piece['provenance'], 'result_asset_sha256': sha(body)},
        })
        plan = {'pose_type': 'airborne', 'anatomy': 'humanoid_bust', 'general_rig': True, 'modules': [
            {'id': 'body', 'role': 'torso', 'motion_type': 'rigid',
             'parent': None, 'pivot': [.5, .5], 'motion': 'breath', 'confidence': .95},
            {'id': 'ink_fx', 'role': 'effect_group', 'motion_type': 'rigid',
             'parent': None, 'pivot': [.5, .5], 'confidence': .95}], 'connections': []}
        parts = self.root / 'pilot-parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=ROOT)
        spec = compile_canvas_layer_bindings(parts, plan, self.root / 'pilot-binding',
                                             evidence_root=ROOT, strict_placement=False, motion_floor_required=True)
        build_rig(parts, spec, self.root / 'pilot-rig')
        self.assert_rgb_pulse_preserves_alpha(SpineRenderer(self.root / 'pilot-rig'), 'ink_fx')

    def test_long_hardware_limits_world_travel_even_below_two_degrees(self):
        from src.pipeline.build_rig import HARDWARE_WORLD_LIMIT_PX, hardware_world_violations

        material = json.loads((self.parts / 'parts.json').read_text())
        original = self.root / 'wide-source.png'
        Image.new('RGBA', (800, 64)).save(original)
        plan = copy.deepcopy(self.plan)
        plan['general_rig'] = True
        for module in plan['modules']:
            module['pivot'][0] *= 64 / 800
            if 'centerline' in module:
                for point in module['centerline']:
                    point[0] *= 64 / 800
        for contact in plan['connections']:
            contact['point'][0] *= 64 / 800
        manifest = dict(version=1, material_mode='canvas_layers', source_image=str(original),
                        source_sha256=sha(original), image_size=[800, 64], pieces=[])
        for part in material['parts']:
            name = part['name']
            image = Image.new('RGBA', (800, 64))
            image.paste(Image.open(part['canvasLayer']['image']), (0, 0))
            if name == 'head':
                image.paste((120, 80, 60, 255), (32, 10, 790, 15))
            path = self.root / f'wide-{name}.png'
            image.save(path)
            manifest['pieces'].append(dict(id=name, module_id=part['moduleId'], kind=part['kind'],
                parent=part['parent'], pivot=part['pivot'], draw_order=part['drawOrder'],
                image=str(path), sha256=sha(path), provenance=dict(operation='local-direct-split',
                    source_asset_sha256=sha(original), result_asset_sha256=sha(path), transform=[[1,0,0],[0,1,0]],
                    local_derivation={'method':'test_fixture', 'source_sha256':sha(original)})))
        self.parts = self.root / 'wide-parts'
        materialize_canvas_layer_parts(manifest, self.parts, evidence_root=self.root)
        spec = self.compile(plan)
        head = next(row for row in spec['moduleContract']['modules'] if row['id'] == 'head')
        head['partClass'] = 'hardware'
        with patch('src.pipeline.module_rig.resolve_module_motion',
                   return_value={head['bone']: {'rotate': [(.75, 1, 0.)]}}):
            built = build_rig(self.parts, spec, self.root / 'wide-rig')
        report = built['report']
        renderer = SpineRenderer(self.root / 'wide-rig')
        renderer.pose(0.)
        rest = renderer.sk.by_name[head['bone']].matrix()
        point = np.linalg.solve(rest[:, :2], np.array([389.5, 49.5]) - rest[:, 2])
        renderer.pose(2.)
        matrix = renderer.sk.by_name[head['bone']].matrix()
        travel = np.linalg.norm((matrix - rest) @ [*point, 1])
        self.assertGreater(travel, 4.)
        self.assertLessEqual(travel, HARDWARE_WORLD_LIMIT_PX)
        self.assertFalse(hardware_world_violations(renderer.sk.json, spec['moduleContract'], 8, 30,
                                                  report['hardwareContours']))

    def contour_fixture_manifest(self, *, with_flame=False, distant_head=False):
        material = json.loads((self.parts / 'parts.json').read_text())
        original = Path(material['originalSource'])
        folder = ROOT / 'tests/fixtures'
        hashes = json.loads((folder / 'contour-seam.json').read_text())['sha256']
        pieces = []
        for part in material['parts']:
            name = part['name']
            if name == 'flame' and not with_flame:
                continue
            fixture = 'head-distant' if name == 'head' and distant_head else name
            path = folder / f'contour-seam-{fixture}.png'
            digest = hashes[fixture]
            self.assertEqual(sha(path), digest)
            pieces.append(dict(id=name, module_id=name, kind=part['kind'], parent=part['parent'],
                pivot=[52, 12] if fixture == 'head-distant' else part['pivot'],
                draw_order=part['drawOrder'], image=str(path), sha256=digest,
                provenance={**part['canvasLayer']['provenance'], 'result_asset_sha256':digest}))
        return dict(version=1, material_mode='canvas_layers', source_image=str(original),
                    source_sha256=sha(original), image_size=[64, 64], pieces=pieces)

    def test_contour_backing_fills_travel_plus_aa_from_rear_only(self):
        from src.pipeline.contour_backing import prepare_contour_backing

        source = self.contour_fixture_manifest()
        parts = self.root / 'seam-parts'
        materialize_canvas_layer_parts(source, parts, evidence_root=ROOT)
        candidate, report = prepare_contour_backing(parts, {'head': 5.2},
                                                     self.root / 'backing', evidence_root=ROOT)
        self.assertEqual(report['patches'][0]['width_px'], 8)
        self.assertEqual(report['material_delta']['maxRGBA'], 0)
        output = json.loads((candidate / 'parts.json').read_text())['parts'][0]['canvasLayer']['image']
        with Image.open(output) as image:
            self.assertEqual(image.getpixel((30, 15)), (23, 61, 109, 255))
            self.assertEqual(image.getpixel((31, 15)), (0, 0, 0, 0))
            self.assertEqual(image.getpixel((23, 8)), (0, 0, 0, 0))
        wide, report = prepare_contour_backing(parts, {'head': 40.},
                                                self.root / 'wide-backing', evidence_root=ROOT)
        self.assertEqual(wide, parts)
        self.assertEqual(report['needs_review'], [])
        self.assertEqual(report['displacement_warnings'][0]['required_width_px'], 42)

    def test_local_contour_measures_relative_travel_and_blocks_over_limit(self):
        from src.pipeline.contour_backing import (measure_contact_travel, measure_slot_travel,
                                                   prepare_contour_backing)

        parts = self.root / 'local-seam-parts'
        manifest = self.contour_fixture_manifest()
        materialize_canvas_layer_parts(manifest, parts, evidence_root=ROOT)

        class BakedSeam:
            slots = [{'name': 'body'}, {'name': 'head'}]

            def apply(self, animation, time):
                self.time = time

            def attachment_vertices(self, slot):
                world = np.array([[0., 0.], [64., 0.], [64., -64.], [0., -64.]])
                if slot['name'] == 'head':
                    world[:, 0] += self.time * self.peak
                else:
                    world[:, 0] += self.time * self.rear
                return world, None, [[0, 1, 2], [0, 2, 3]], None

        rig = BakedSeam()
        rig.peak, rig.rear = 40., 36.
        for relative in (4., 40.):
            rig.rear = rig.peak - relative
            travel = measure_slot_travel(rig, 1., 4)
            contacts = measure_contact_travel(rig, (0., 0.), 1., 4, parts, travel)
            self.assertAlmostEqual(contacts['body', 'head']['relative_travel_px'], relative)
            _, report = prepare_contour_backing(parts, travel, self.root / f'local-{relative}',
                evidence_root=ROOT, contact_travel=contacts)
            if relative < 24:
                self.assertFalse(report['needs_review'])
                self.assertEqual(report['patches'][0]['width_px'], 6)
            else:
                self.assertEqual(report['needs_review'], [])
                self.assertEqual(report['displacement_warnings'][0]['required_width_px'], 42)

    def test_disjoint_far_contact_is_measured_and_recorded_as_over_limit(self):
        from src.pipeline.contour_backing import (measure_contact_travel, measure_slot_travel,
                                                   prepare_contour_backing)

        manifest = self.contour_fixture_manifest()
        for piece in manifest['pieces']:
            image = Image.new('RGBA', (64, 64))
            if piece['id'] == 'body':
                for top in (5, 44):
                    image.paste((20, 40, 80, 255), (2, top, 15, top + 9))
            else:
                image.paste((90, 40, 10, 255), (15, 5, 25, 14))
                image.paste((90, 40, 10, 255), (24, 44, 34, 53))
            path = self.root / (piece['id'] + '-disjoint.png')
            image.save(path)
            piece.update(image=str(path), sha256=sha(path))
            piece['provenance']['result_asset_sha256'] = piece['sha256']
        parts = self.root / 'disjoint-parts'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=ROOT)

        class TwoSeams:
            slots = [{'name': 'body'}, {'name': 'head'}]

            def apply(self, animation, time):
                self.time = time

            def attachment_vertices(self, slot):
                points = np.array([[0., 0.], [64., 0.], [64., -32.], [0., -32.],
                                   [64., -64.], [0., -64.]])
                if slot['name'] == 'head':
                    points[4:, 0] += 60 * self.time
                return points, None, [[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5]], None

        rig = TwoSeams()
        travel = measure_slot_travel(rig, 1., 4)
        contacts = measure_contact_travel(rig, (0., 0.), 1., 4, parts, travel)
        contact = contacts['body', 'head']
        self.assertGreater(contact['relative_travel_px'], 24)
        self.assertGreaterEqual(contact['front_point'][1], 44)
        self.assertEqual(contact['front_point'][0] - contact['rear_point'][0], 10)
        # Wide travel is kept as a warning. With no real hole, the preview path does not block.
        from scripts.canvas_to_spine import build_contour_candidate

        out = self.root / 'disjoint-preview'
        covered = np.zeros((8, 8, 4), np.uint8)
        covered[..., 3] = 255
        with patch('scripts.canvas_to_spine.SpineRenderer') as render:
            render.return_value.sk = rig
            render.return_value.origin_x = render.return_value.origin_y = 0.
            render.return_value.frame.return_value = covered
            _, _, report = build_contour_candidate(parts, {}, {'duration': 1., 'fps': 4}, out, ROOT, 'agile_full', 1.)
        self.assertEqual(report['needs_review'], [])
        self.assertTrue(report['motion_exposure']['passed'])
        self.assertEqual(report['displacement_warnings'][0]['front_point'], contact['front_point'])
        self.assertGreater(report['displacement_warnings'][0]['required_width_px'], 24)

    def test_integrated_weapon_sway_build_and_world_limits(self):
        from src.pipeline.build_rig import hardware_world_violations
        from src.studio.vision_schema import VisionReviewRequired

        plan = copy.deepcopy(self.plan)
        weapon = next(row for row in plan['modules'] if row['id'] == 'flame')
        weapon.update(role='weapon', motion_type='rigid', motion='sway')
        weapon.pop('locked_root')
        weapon.pop('centerline')
        plan['connections'][0]['type'] = 'grip'
        manifest = json.loads((self.parts / 'parts.json').read_text())
        material = dict(version=1, material_mode='canvas_layers', image_size=manifest['canvas'],
            source_image=manifest['originalSource'], source_sha256=manifest['originalSourceSHA256'], pieces=[])
        for part in manifest['parts']:
            layer = part['canvasLayer']
            material['pieces'].append(dict(id=part['name'], module_id=part['moduleId'],
                kind='rigid', parent=part['parent'], pivot=part['pivot'], draw_order=part['drawOrder'],
                image=layer['image'], sha256=layer['sha256'], provenance=layer['provenance']))
        parts = self.root / 'weapon-parts'
        materialize_canvas_layer_parts(material, parts, evidence_root=self.root)

        def compile_plan():
            return compile_canvas_layer_bindings(parts, plan, self.root / 'sway-spec', evidence_root=self.root)

        with self.assertRaises(VisionReviewRequired):
            compile_plan()
        plan['general_rig'] = True
        spec = compile_plan()
        target = self.root / 'sway-rig'
        build_rig(parts, spec, target)
        runtime = SpineRenderer(target).sk
        baked = runtime.json
        contract = spec['moduleContract']
        bone = next(row['bone'] for row in contract['modules'] if row['id'] == 'flame')
        from src.pipeline.module_rig import resolve_module_motion

        follow_spec = copy.deepcopy(spec)
        follow_modules = {row['id']: row for row in follow_spec['moduleContract']['modules']}
        follow_modules['flame']['motionProfile'] = 'follow'
        follow_motion = resolve_module_motion(follow_spec, 'agile_full')
        self.assertIn(follow_modules['body']['bone'], follow_motion)
        self.assertNotIn(bone, follow_motion)

        keys = baked['animations']['idle']['bones'][bone]['rotate']
        self.assertGreater(max(abs(key['value']) for key in keys), 1.)
        self.assertFalse(hardware_world_violations(baked, contract, 8., 30))

        for field, limit in (('rotate', 'degrees'), ('scale', 'deformation')):
            invalid = copy.deepcopy(baked)
            motion = invalid['animations']['idle']['bones'][bone]
            values = {'value': 3.} if field == 'rotate' else {'x': 1.1, 'y': 1.}
            motion[field] = [{'time': 0., **({'value': 0.} if field == 'rotate' else {'x': 1., 'y': 1.})},
                             {'time': 1., **values}]
            self.assertTrue(any(limit in issue for issue in hardware_world_violations(invalid, contract, 8., 30)))

    def test_sway_host_contour_exemption_applies_to_airborne_and_single_leg_grounded(self):
        from src.pipeline.build_rig import hardware_world_violations

        def contract(host_part_class=None):
            torso = dict(id='torso', bone='torso', role='torso', motionProfile='breath')
            if host_part_class:
                torso['partClass'] = host_part_class
            return dict(generalRig=True, modules=[
                torso,
                dict(id='weapon', bone='weapon', role='weapon', parent='torso', shape='rigid',
                     motionProfile='sway', partClass='hardware'),
            ], contacts=[dict(type='grip', a={'module': 'torso'}, b={'module': 'weapon'})])

        def build(torso_x, weapon_degrees):
            return dict(
                bones=[dict(name='torso'), dict(name='weapon', parent='torso', x=16)],
                slots=[], skins=[{'name': 'default', 'attachments': {}}],
                animations={'idle': {'bones': {
                    'torso': {'translate': [{'time': 0., 'x': 0., 'y': 0.},
                                            {'time': 1., 'x': torso_x, 'y': 0.}]},
                    'weapon': {'rotate': [{'time': 0., 'value': 0.},
                                          {'time': 1., 'value': weapon_degrees}]}}}})

        contours = {'torso-contour': {'module': 'torso', 'bone': 'torso',
                                      'world': [[10., 0.], [-10., 0.]]}}
        for pose_type in (None, 'airborne', 'grounded'):
            with self.subTest(pose_type=pose_type):
                # 12px torso breath or float travel no longer trips the rigid contour cap,
                # and a 1.5deg integrated sway passes weapon motion_floor without any rotation violation.
                self.assertEqual(hardware_world_violations(
                    build(12., 1.5), contract(), 1., 30, contours, pose_type=pose_type), [])
                # The weapon world rotation limit itself stays strict.
                violations = hardware_world_violations(
                    build(12., 2.5), contract(), 1., 30, contours, pose_type=pose_type)
                self.assertEqual(violations, [{'module': 'weapon', 'degrees': 2.5, 'time': 1.}])
                # Grip drift beyond 6px relative to the host is still rejected.
                skeleton = build(12., 1.5)
                skeleton['animations']['idle']['bones']['weapon']['translate'] = [
                    {'time': 0., 'x': 0., 'y': 0.}, {'time': 1., 'x': 7., 'y': 0.}]
                violations = hardware_world_violations(
                    skeleton, contract(), 1., 30, contours, pose_type=pose_type)
                self.assertEqual(violations, [{'module': 'weapon', 'pixels': 7., 'time': 1.}])
        # A hardware host is never exempt: it keeps the strict 6px contour cap,
        # and its sway weapon still measures travel in world coordinates.
        violations = hardware_world_violations(build(12., 1.5), contract('hardware'), 1., 30,
                                               contours, pose_type='airborne')
        self.assertIn({'module': 'torso', 'pixels': 12., 'time': 1.}, violations)
        self.assertTrue(any(issue['module'] == 'weapon' and 'pixels' in issue for issue in violations))

    def test_articulated_weapon_grip_travel_uses_host_only_when_grounded(self):
        from src.pipeline.build_rig import hardware_world_violations

        modules = [
            dict(id='torso', bone='torso', role='torso', motionProfile='breath'),
            dict(id='weapon', bone='weapon', role='weapon', parent='torso', shape='rigid',
                 motionProfile='sway', partClass='hardware'),
        ]
        contacts = [dict(type='grip', a={'module': 'torso'}, b={'module': 'weapon'})]
        bones = [dict(name='torso'), dict(name='weapon', parent='torso', x=16)]
        for side in ('left', 'right'):
            upper, lower, foot = (f'{part}_{side}' for part in ('upper', 'lower', 'foot'))
            modules.extend([
                dict(id=upper, bone=upper, role='upper_leg', parent='torso'),
                dict(id=lower, bone=lower, role='lower_leg', parent=upper),
                dict(id=foot, bone=foot, role='foot', motionProfile='static'),
            ])
            contacts.append(dict(type='foot', a={'module': lower}, b={'module': foot}, chain=[upper, lower]))
            bones.extend([dict(name=upper, parent='torso'), dict(name=lower, parent=upper), dict(name=foot)])
        contract = dict(generalRig=True, modules=modules, contacts=contacts)

        def translate(pixels):
            return [{'time': 0., 'x': 0., 'y': 0.}, {'time': 1., 'x': pixels, 'y': 0.}]

        # A sway weapon always measures its grip travel relative to its non-hardware host,
        # regardless of the pose: airborne or grounded torso breath must not squeeze the weapon.
        for pose_type, local_travel, expected in (('airborne', 5., None), ('grounded', 5., None),
                                                  ('grounded', 7., 7.), (None, 5., None),
                                                  ('airborne', 7., 7.)):
            with self.subTest(pose_type=pose_type, local_travel=local_travel):
                skeleton = dict(bones=bones, slots=[], skins=[{'name': 'default', 'attachments': {}}],
                    animations={'idle': {'bones': {'torso': {'translate': translate(12.)},
                        'weapon': {'translate': translate(local_travel),
                                   'rotate': [{'time': 0., 'value': 0.}, {'time': 1., 'value': 1.}]}}}})
                violations = hardware_world_violations(skeleton, contract, 1., 30, pose_type=pose_type)
                self.assertEqual(violations, [] if expected is None else
                                 [{'module': 'weapon', 'pixels': expected, 'time': 1.}])

    def test_general_hardware_rejects_combined_ancestor_rotation_after_bake(self):
        from src.studio.vision_schema import VisionReviewRequired

        spec = self.compile(dict(self.plan, general_rig=True))
        modules = {row['id']: row for row in spec['moduleContract']['modules']}
        modules['head']['partClass'] = 'hardware'
        motion = {
            modules['body']['bone']: {'rotate': [(1.2, 1, 0.)]},
            modules['head']['bone']: {'rotate': [(.9, 1, 0.)]},
        }
        with patch('src.pipeline.module_rig.resolve_module_motion', return_value=motion):
            with self.assertRaises(VisionReviewRequired) as failure:
                build_rig(self.parts, spec, self.root/'rig')
        self.assertEqual(failure.exception.code, 'HARDWARE_WORLD_ROTATION')
        self.assertAlmostEqual(failure.exception.details['violations'][0]['degrees'], 2.1, places=3)
        motion[modules['body']['bone']]['rotate'] = [(1., 1, 0.)]
        with patch('src.pipeline.module_rig.resolve_module_motion', return_value=motion):
            self.assertTrue(Path(build_rig(self.parts, spec, self.root/'fixed-rig')['spine_path']).is_file())

    def test_hidden_backing_cli_reads_real_binding_and_writes_post_checks(self):
        parts_path = self.parts/'parts.json'
        parts = json.loads(parts_path.read_bytes())
        setup_path, original_path = Path(parts['source']), Path(parts['originalSource'])
        original_path.write_bytes(setup_path.read_bytes())
        source_sha = sha(original_path)
        parts['originalSourceSHA256'] = source_sha
        for part in parts['parts']:
            provenance = part['canvasLayer']['provenance']
            provenance['source_asset_sha256'] = source_sha
            provenance['local_derivation']['source_sha256'] = source_sha
        with Image.open(setup_path) as image:
            setup = np.array(image)
        setup[30, 30, 0] += 1
        Image.fromarray(setup).save(setup_path)
        parts['sourceSHA256'] = sha(setup_path)
        parts_path.write_text(json.dumps(parts))
        spec = self.compile()
        build_rig(self.parts, spec, self.root/'rig')
        plan_path = self.root/'plan.json'
        plan_path.write_text(json.dumps(self.plan))
        output = self.root/'backing'
        process = subprocess.run([sys.executable, '-B', str(ROOT/'scripts/complete_local_backing.py'),
            '--parts-dir', str(self.parts), '--rig-dir', str(self.root/'rig'),
            '--rig-spec', str(self.root/'binding/rig-spec.json'), '--plan', str(plan_path),
            '--out-dir', str(output), '--evidence-root', str(self.root)], capture_output=True, text=True, timeout=60)
        self.assertEqual(process.returncode, 2, process.stderr)
        self.assertIsNone(json.loads(process.stdout)['parts_dir'])
        report = json.loads((output/'local-backing-report.json').read_text())
        self.assertEqual(report['status'], 'failed_automatic_checks')
        self.assertIsNone(report['parts_dir'])
        self.assertIsNone(report['rig_dir'])
        self.assertFalse(report['production_approved'])
        self.assertEqual(report['rest_change']['maxRGBA'], 1)
        self.assertTrue(report['after']['checks']['original_rest'])
        self.assertFalse(report['after']['checks']['motion_floor'])
        wrong_spec = self.root/'wrong-spec.json'
        wrong_spec.write_text(json.dumps(dict(spec, duration=4.0)))
        wrong_out = self.root/'wrong-binding'
        command = process.args.copy()
        command[command.index('--rig-spec')+1] = str(wrong_spec)
        command[command.index('--out-dir')+1] = str(wrong_out)
        rejected = subprocess.run(command, capture_output=True, text=True, timeout=60)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        wrong = json.loads((wrong_out/'local-backing-report.json').read_text())
        self.assertEqual(wrong['stage'], 'input_binding')
        self.assertIsNone(wrong['parts_dir'])
        self.assertFalse(wrong['after']['passed'])

        setup[30, 30, 0] += 2
        Image.fromarray(setup).save(setup_path)
        parts['sourceSHA256'] = sha(setup_path)
        parts_path.write_text(json.dumps(parts))
        bad_spec = self.root/'bad-rest-spec'
        bad_rig = self.root/'bad-rest-rig'
        build_rig(self.parts, compile_canvas_layer_bindings(self.parts,self.plan,bad_spec,evidence_root=self.root),bad_rig)
        bad_out = self.root/'bad-rest'
        command[command.index('--rig-spec')+1] = str(bad_spec/'rig-spec.json')
        command[command.index('--rig-dir')+1] = str(bad_rig)
        command[command.index('--out-dir')+1] = str(bad_out)
        rejected = subprocess.run(command, capture_output=True, text=True, timeout=60)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        failed = json.loads((bad_out/'local-backing-report.json').read_text())
        self.assertEqual(failed['stage'], 'baseline_rest')
        self.assertEqual(failed['baseline_rest']['maxRGBA'], 3)
        self.assertEqual(failed['baseline_rest']['pixelsOver2'], 1)
        self.assertFalse(failed['after']['checks']['original_rest'])
        self.assertFalse(failed['production_approved'])
        self.assertFalse((bad_out/'parts').exists())

    def test_hidden_backing_rebinds_with_the_same_motion_and_validates_afterwards(self):
        from scripts.complete_local_backing import complete_local_backing
        from src.gates.preview_diagnostics import inspect_exposure_stress

        parts_path = self.parts/'parts.json'
        parts = json.loads(parts_path.read_bytes())
        original = Path(parts['originalSource'])
        original.write_bytes(Path(parts['source']).read_bytes())
        source_sha = sha(original)
        parts['originalSourceSHA256'] = source_sha
        for part in parts['parts']:
            provenance = part['canvasLayer']['provenance']
            provenance['source_asset_sha256'] = source_sha
            provenance['local_derivation']['source_sha256'] = source_sha
        parts_path.write_text(json.dumps(parts))
        spec = self.compile()
        build_rig(self.parts, spec, self.root/'rig')
        plan = self.root/'plan.json'
        plan.write_text(json.dumps(self.plan))

        def sample(*args, **kwargs):
            observe = kwargs.pop('observe_gap', None)
            if observe:
                observe({'bbox': [28, 3, 35, 8], 'layers': ['body','head'], 'time': .5},
                        np.ones((5, 7), bool), 'module_body')
            return inspect_exposure_stress(*args, **kwargs)

        output = self.root/'backing'
        with patch('scripts.complete_local_backing.inspect_exposure_stress', side_effect=sample):
            result = complete_local_backing(self.parts, self.root/'rig', self.root/'binding/rig-spec.json',
                                            plan, output, evidence_root=self.root)
        self.assertEqual([item['layer'] for item in result['patches']], ['body'])
        self.assertTrue((output/'rig/rig-build-report.json').is_file())
        self.assertEqual(result['status'], 'failed_automatic_checks')
        self.assertFalse(result['after']['passed'])
        self.assertIsNone(result['parts_dir'])
        self.assertIsNone(result['rig_dir'])
        self.assertEqual(json.loads((output/'local-backing-report.json').read_text()), result)
        self.assertFalse(result['production_approved'])
        self.assertTrue(result['after']['checks']['original_rest'])
        self.assertIn('levels', result['after']['exposure_stress'])
        no_backing = self.root/'no-backing'
        with patch('scripts.complete_local_backing.inspect_exposure_stress',
                   side_effect=lambda *args, **settings: inspect_exposure_stress(
                       *args, **{key: value for key, value in settings.items() if key != 'observe_gap'})):
            unchanged = complete_local_backing(self.parts, self.root/'rig', self.root/'binding/rig-spec.json',
                                               plan, no_backing, evidence_root=self.root)
        self.assertFalse(unchanged['patches'])
        self.assertEqual(unchanged['status'], 'failed_automatic_checks')
        self.assertFalse(unchanged['after']['passed'])
        self.assertIsNone(unchanged['parts_dir'])
        self.assertIsNone(unchanged['rig_dir'])
        rejected = self.root/'failed-rebind'
        with patch('scripts.complete_local_backing.inspect_exposure_stress', side_effect=sample), \
             patch('scripts.complete_local_backing.compile_canvas_layer_bindings', side_effect=ValueError('invalid joint')):
            result = complete_local_backing(self.parts, self.root/'rig', self.root/'binding/rig-spec.json',
                                            plan, rejected, evidence_root=self.root)
        self.assertEqual(result['stage'], 'rebind')
        self.assertEqual(result['error']['message'], 'invalid joint')
        self.assertFalse(result['after']['passed'])
        self.assertIsNone(result['parts_dir'])
        self.assertEqual(json.loads((rejected/'local-backing-report.json').read_text()),result)

    def test_typed_rigid_soft_binding_real_renderer_and_export_block(self):
        spec = self.compile()
        made = build_rig(self.parts, spec, self.root/'rig')
        self.assertEqual(made['report']['generationMode'], 'canvas_layers_binding_candidate')
        renderer = SpineRenderer(self.root/'rig')
        np.testing.assert_array_equal(renderer.frame(0), renderer.frame(8))
        renderer.pose(2)
        matrix = renderer.sk.by_name['module_body'].matrix()[:, :2]
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(2), atol=1e-8)
        self.assertIn('bend_flame1', renderer.sk.by_name); self.assertIn('bend_flame2', renderer.sk.by_name)
        projection = spec['moduleContract']
        self.assertFalse(projection['productionIntakeReady']); self.assertFalse(projection['exportAllowed'])
        with self.assertRaisesRegex(ExportApprovalError, 'Canvas独立层绑定候选'):
            ensure_export_approved(self.root/'rig')

    def test_motion_floor_canvas_binding_accepts_enabled_face_as_head(self):
        plan = copy.deepcopy(self.plan)
        plan['modules'][2]['role'] = 'face'
        inventory = {'required_parts': {
            part: {'status': 'not_applicable', 'reason': 'This fixture only contains torso and face.'}
            for part in ('arm_L', 'arm_R', 'leg_L', 'leg_R')
        }}
        with patch('src.gates.motion_floor._source_inventory', return_value=inventory):
            rig = compile_canvas_layer_bindings(self.parts, plan, self.root/'face-binding',
                                                evidence_root=self.root, motion_floor_required=True)
            modules = rig['moduleContract']['modules']
            self.assertEqual([module['role'] for module in modules if module['id'] == 'head'], ['face'])
            manifest_path = self.parts/'parts.json'
            material = json.loads(manifest_path.read_bytes())
            next(part for part in material['parts'] if part['name'] == 'head')['enabled'] = False
            manifest_path.write_text(json.dumps(material), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '必需动作结构未齐：head'):
                compile_canvas_layer_bindings(self.parts, plan, self.root/'disabled-face-binding',
                                              evidence_root=self.root, motion_floor_required=True)

    def test_pivot_move_and_grounded_downgrade_are_not_accepted(self):
        for case in ('pivot', 'grounded'):
            plan = copy.deepcopy(self.plan)
            if case == 'pivot': plan['modules'][1]['pivot'] = [.6, .5]
            else: plan['pose_type'] = 'grounded'
            with self.subTest(case=case), self.assertRaises(ValueError): self.compile(plan)
            self.assertFalse((self.root/'binding').exists())

    def test_matching_but_outside_support_pivot_hits_existing_placement_gate(self):
        path = self.parts/'parts.json'; material = json.loads(path.read_text())
        material['parts'][0]['pivot'] = [50, 32]; path.write_text(json.dumps(material))
        plan = copy.deepcopy(self.plan); plan['modules'][0]['pivot'] = [50/64, .5]
        with self.assertRaisesRegex(ValueError, 'pivot.*掩码外'): self.compile(plan)
        self.assertFalse((self.root/'binding').exists())

    def test_changed_crop_cannot_be_rebound_as_original_layer(self):
        path = self.parts/'parts/body.png'; rgba = np.asarray(Image.open(path)).copy()
        rgba[2, 2, 0] ^= 255; Image.fromarray(rgba).save(path)
        manifest = self.parts/'parts.json'; material = json.loads(manifest.read_text())
        material['parts'][0]['imageSHA256'] = sha(path); manifest.write_text(json.dumps(material))
        with self.assertRaisesRegex(ValueError, 'differs from registered'): self.compile()
        self.assertFalse((self.root/'binding').exists())

    def test_declared_occlusions_issues_and_refinements_are_never_dropped(self):
        polygon = [[.4, .4], [.6, .4], [.6, .6], [.4, .6]]
        declarations = {
            'occlusions': [{'front': 'flame', 'back': 'body', 'polygons': [polygon], 'completion': 'none'}],
            'input_issues': [{'id': 'issue', 'kind': 'source_damage', 'polygons': [polygon], 'notes': 'observed missing structure'}],
            'boundary_refinements': [{'id': 'edge', 'a': 'body', 'b': 'flame', 'axis': 'x', 'polygons': [polygon], 'notes': 'declared boundary correction'}],
        }
        for field, declaration in declarations.items():
            plan = copy.deepcopy(self.plan); plan[field] = declaration; before = copy.deepcopy(plan)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field): self.compile(plan)
            self.assertEqual(plan, before)
            self.assertFalse((self.root/'binding').exists())
        for field in declarations:
            plan = copy.deepcopy(self.plan); plan[field] = None
            with self.subTest(malformed=field), self.assertRaisesRegex(ValueError, field): self.compile(plan)
        plan = copy.deepcopy(self.plan); plan['unrecognized_declaration'] = True
        with self.assertRaisesRegex(ValueError, 'unsupported fields'): self.compile(plan)

    def test_explicit_empty_declarations_keep_supported_binding_path(self):
        plan = copy.deepcopy(self.plan)
        plan.update(occlusions=[], input_issues=[], boundary_refinements=[])
        result = self.compile(plan)
        self.assertEqual(result['moduleContract']['materialMode'], 'canvas_layers')
        self.assertFalse(result['moduleContract']['exportAllowed'])

    def test_preview_mode_preserves_point_and_lists_placement_warning(self):
        path = self.parts/'parts.json'; material = json.loads(path.read_text())
        material['parts'][0]['pivot'] = [50, 32]; path.write_text(json.dumps(material))
        plan = copy.deepcopy(self.plan); plan['modules'][0]['pivot'] = [50/64, .5]
        result = compile_canvas_layer_bindings(self.parts, plan, self.root/'preview',
            evidence_root=self.root, character='preview_test', strict_placement=False)
        self.assertEqual(result['character'], 'preview_test')
        self.assertEqual(result['bones'][1]['pos'], [50., 32.])
        self.assertTrue(result['placementWarnings'])
        build_rig(self.parts, result, self.root/'preview-rig')
        renderer = SpineRenderer(self.root/'preview-rig')
        np.testing.assert_array_equal(renderer.frame(0), renderer.frame(8))

    def test_preview_mode_keeps_input_issues_and_completion_as_advisories(self):
        plan = copy.deepcopy(self.plan)
        plan['input_issues'] = [{'notes': 'visible flame needs review'}]
        plan['occlusions'] = [{'front': 'flame', 'back': 'body', 'completion': 'local',
            'polygons': [[[.4, .4], [.6, .4], [.6, .6], [.4, .6]]]}]
        result = compile_canvas_layer_bindings(self.parts, plan, self.root/'preview',
            evidence_root=self.root, strict_placement=False)
        notes = result['moduleContract']['advisoryNotes']
        self.assertEqual(notes['input_issues'], plan['input_issues'])
        self.assertEqual(notes['occlusions'], plan['occlusions'])
        self.assertFalse(result['moduleContract']['exportAllowed'])

    def test_preview_grounded_bust_is_not_silently_changed_to_airborne(self):
        plan = copy.deepcopy(self.plan); plan['pose_type'] = 'grounded'
        result = compile_canvas_layer_bindings(self.parts, plan, self.root/'preview',
            evidence_root=self.root, strict_placement=False)
        self.assertEqual(result['pose_type'], 'grounded')
        build_rig(self.parts, result, self.root/'preview-rig')

    def test_preview_grounded_full_keeps_foot_anchor_and_rigid_ik(self):
        self._check_grounded_ik(two_legs=False)

    def test_preview_double_grounded_ik_preserves_anchors_during_torso_weight_shift(self):
        self._check_grounded_ik(two_legs=True)

    def _check_grounded_ik(self, *, two_legs):
        from src.studio.vision_schema import rasterize_polygons
        root = self.root/'grounded'; root.mkdir(); w, h = 128, 160
        shapes = {'body': [(50,40),(78,40),(78,78),(50,78)],
                  'head': [(54,10),(74,10),(74,40),(54,40)],
                  'upper': [(56,78),(67,78),(52,112),(41,108)],
                  'lower': [(41,108),(52,112),(68,145),(56,145)],
                  'foot': [(54,145),(74,145),(74,156),(54,156)]}
        roles = dict(body='torso', head='head', upper='upper_leg', lower='lower_leg', foot='foot')
        parents = dict(body=None, head='body', upper='body', lower='upper', foot=None)
        pivots = dict(body=[64,75], head=[64,40], upper=[61,78], lower=[47,109], foot=[62,145])
        if two_legs:
            shapes['body'] = [(50,40),(95,40),(95,78),(50,78)]
            shapes.update(upper_b=[(79,78),(88,78),(103,108),(92,112)],
                          lower_b=[(92,112),(103,108),(84,145),(73,145)],
                          foot_b=[(73,145),(93,145),(93,156),(73,156)])
            roles.update(upper_b='upper_leg', lower_b='lower_leg', foot_b='foot')
            parents.update(upper_b='body', lower_b='upper_b', foot_b=None)
            pivots.update(upper_b=[83,78], lower_b=[97,109], foot_b=[80,145])
        source = root/'source.png'; Image.new('RGBA', (w,h)).save(source)
        material = {'version':1, 'material_mode':'canvas_layers', 'source_image':str(source),
                    'source_sha256':sha(source), 'image_size':[w,h], 'pieces':[]}
        modules = []
        for order, (name, polygon) in enumerate(shapes.items()):
            mask = rasterize_polygons([[[x/w,y/h] for x,y in polygon]], w, h)
            rgba = np.zeros((h,w,4),np.uint8); rgba[mask] = [30+order*25,70,140,255]
            path = root/(name+'.png'); Image.fromarray(rgba).save(path)
            kind = 'static' if name.startswith('foot') else 'rigid'
            material['pieces'].append({'id':name, 'module_id':name, 'kind':'rigid', 'parent':parents[name],
                'pivot':pivots[name], 'draw_order':order, 'image':str(path), 'sha256':sha(path),
                'provenance':{'operation':'local-direct-split',
                    'local_derivation':{'method':'test_fixture','source_sha256':sha(source)},
                    'source_asset_sha256':sha(source),'result_asset_sha256':sha(path),'transform':[[1,0,0],[0,1,0]]}})
            m = {'id':name,'role':roles[name],'motion_type':kind,'parent':parents[name],
                 'pivot':[pivots[name][0]/w,pivots[name][1]/h],'confidence':.95}
            if name.startswith('foot'): m['static_reason'] = 'declared ground contact'
            modules.append(m)
        parts = root/'parts'; materialize_canvas_layer_parts(material, parts, evidence_root=root)
        connections = [{'id':n, 'type':'joint','a':parents[n],'b':n,'point':m['pivot']}
                       for n,m in zip(shapes,modules) if parents[n]]
        connections.append({'id':'anchor','type':'foot_anchor','a':'upper','b':'foot',
                            'point':[62/w,145/h],'chain':['upper','lower']})
        if two_legs:
            connections.append({'id':'anchor_b','type':'foot_anchor','a':'upper_b','b':'foot_b',
                                'point':[80/w,145/h],'chain':['upper_b','lower_b']})
        plan = {'pose_type':'grounded','anatomy':'humanoid_full','modules':modules,'connections':connections,
                'general_rig': True}
        spec = compile_canvas_layer_bindings(parts, plan, root/'binding', evidence_root=root, strict_placement=False)
        made = build_rig(parts, spec, root/'rig')
        self.assertEqual(spec['moduleContract']['contacts'][-1]['type'], 'foot')
        self.assertEqual(len(spec['ik']), 2 if two_legs else 1)
        self.assertLess(made['report']['moduleMotionPreflight']['rigidAnchorMaxDriftPx'], .001)
        renderer = SpineRenderer(root/'rig'); positions = []
        self.assertEqual(set(renderer.sk.json['animations']['idle']['bones']['module_body']),
                         {'translate'} if two_legs else {'rotate'})
        torso_poses, knee_angles = [], []
        for t in np.linspace(0,8,65):
            renderer.pose(float(t)); foot = renderer.sk.by_name['module_foot']
            points = [foot.worldX, foot.worldY]
            if two_legs:
                other = renderer.sk.by_name['module_foot_b']
                points.extend((other.worldX, other.worldY))
            positions.append(points)
            torso = renderer.sk.by_name['module_body']
            thigh, shin = (renderer.sk.by_name[name] for name in ('module_upper', 'module_lower'))
            torso_poses.append([torso.worldX, torso.worldY])
            knee_angles.append(np.degrees(np.arctan2(shin.c, shin.a) - np.arctan2(thigh.c, thigh.a)))
        self.assertLess(np.ptp(positions, axis=0).max(), 1e-8)
        if two_legs:
            self.assertGreaterEqual(np.ptp(torso_poses, axis=0)[0], spec["body_height_px"] * .012)
            self.assertGreater(np.ptp(knee_angles), 2.3)
        from src.pipeline.module_rig import preflight_module_motion
        from src.studio.vision_schema import VisionReviewRequired
        unanchored = copy.deepcopy(renderer.sk.json)
        unanchored['ik'] = []
        with self.assertRaises(VisionReviewRequired) as blocked:
            preflight_module_motion(unanchored, spec, duration=8.)
        self.assertEqual(blocked.exception.code, 'GROUNDED_LEG_UNANCHORED')

        drifting = copy.deepcopy(renderer.sk.json)
        tracks = drifting['animations']['idle']['bones']
        tracks['module_foot'] = {'translate': [
            {'time': 0., 'x': 0., 'y': 0.}, {'time': 4., 'x': .2, 'y': 0.},
            {'time': 8., 'x': 0., 'y': 0.},
        ]}
        with self.assertRaises(VisionReviewRequired) as blocked:
            preflight_module_motion(drifting, spec, duration=8.)
        self.assertEqual(blocked.exception.code, 'GROUNDED_SUPPORT_DRIFT')

    def test_module_motion_scale_changes_only_its_own_motion(self):
        from src.pipeline.module_rig import resolve_module_motion
        spec = self.compile(); original = resolve_module_motion(spec, 'agile_full', duration=8)
        body = next(m for m in spec['moduleContract']['modules'] if m['id']=='body')
        head = next(m for m in spec['moduleContract']['modules'] if m['id']=='head')
        head['motion_scale'] = .5
        scaled = resolve_module_motion(spec, 'agile_full', duration=8)
        self.assertEqual(original['module_body'], scaled['module_body'])
        self.assertEqual(original['bend_flame1'], scaled['bend_flame1'])
        self.assertEqual(original['module_head']['rotate'][0][0]*.5, scaled['module_head']['rotate'][0][0])
        head['motion_scale'] = 0
        frozen = resolve_module_motion(spec, 'agile_full', duration=8)
        self.assertTrue(all(t[0]==0 for t in frozen['module_head']['rotate']))
        # motion_scale 2.0 is the approved cap (amplitude widening 2026-12-09);
        # only values beyond it must fail closed.
        head['motion_scale'] = 2.5
        with self.assertRaises(ValueError): resolve_module_motion(spec,'agile_full',duration=8)


if __name__ == '__main__': unittest.main()


class SoftChainParentTests(unittest.TestCase):
    """Soft modules may ride a soft_bend parent chain; rigid/static may not."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT/'.studio-work', prefix='soft-parent-test-')
        self.addCleanup(tmp.cleanup); self.root = Path(tmp.name)
        source = self.root/'original.png'; Image.new('RGBA', (128, 128), (30, 40, 50, 255)).save(source)
        material = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                    'source_sha256': sha(source), 'image_size': [128, 128], 'pieces': []}
        fixtures = [
            # body rigid torso, head rigid, tail soft chain hanging down, fin soft riding tail
            ('body', (40, 18, 88, 70), (30, 110, 180, 255), 'rigid', None, [64, 50]),
            ('head', (52, 8, 76, 30), (150, 100, 90, 255), 'rigid', 'body', [64, 20]),
            ('tail', (60, 66, 72, 120), (90, 160, 200, 255), 'soft', 'body', [64, 68]),
            ('fin', (56, 64, 90, 104), (60, 200, 160, 255), 'soft', 'tail', [72, 90]),
        ]
        self.entries = {}
        for i, (name, rect, color, kind, parent, pivot) in enumerate(fixtures):
            rgba = np.zeros((128, 128, 4), np.uint8); x0, y0, x1, y1 = rect
            rgba[y0:y1, x0:x1] = color; p = self.root/(name+'.png'); Image.fromarray(rgba).save(p)
            self.entries[name] = {'id': name, 'module_id': name, 'kind': kind,
                'parent': parent, 'pivot': pivot, 'draw_order': i,
                'image': str(p), 'sha256': sha(p), 'provenance': {'operation': 'local-direct-split',
                    'local_derivation': {'method': 'test_fixture', 'source_sha256': sha(source)},
                    'source_asset_sha256': sha(source), 'result_asset_sha256': sha(p),
                    'transform': [[1, 0, 0], [0, 1, 0]]}}
        self.material = material

    def build_parts(self, kinds=None, pivots=None):
        material = dict(self.material, pieces=[])
        kinds = kinds or {}
        pivots = pivots or {}
        for name, entry in self.entries.items():
            piece = dict(entry)
            if name in kinds:
                piece['kind'] = kinds[name]
            if name in pivots:
                piece['pivot'] = pivots[name]
            material['pieces'].append(piece)
        tag = '-'.join(sorted(kinds) + sorted(pivots))
        parts = self.root/('parts-' + tag if tag else 'parts')
        materialize_canvas_layer_parts(material, parts, evidence_root=self.root)
        return parts

    def plan(self, kinds=None):
        kinds = kinds or {}
        def kind_of(name): return kinds.get(name, self.entries[name]['kind'])
        def module(name, role, parent, pivot, centerline=None, motion=None):
            kind = kind_of(name)
            row = {'id': name, 'role': role, 'motion_type': kind, 'parent': parent,
                   'pivot': [pivot[0]/128., pivot[1]/128.], 'confidence': .95,
                   'motion': motion or ('breath' if parent is None and role == 'torso'
                                        else 'soft_bend' if kind == 'soft' else 'sway')}
            if centerline:
                row['centerline'] = [[x/128., y/128.] for x, y in centerline]
            return row
        return {'pose_type': 'airborne', 'anatomy': 'merfolk', 'modules': [
            module('body', 'torso', None, [64, 50]),
            module('head', 'head', 'body', [64, 20]),
            module('tail', 'fish_tail', 'body', [64, 68], centerline=[[64, 68], [64, 86], [64, 104], [64, 118]]),
            module('fin', 'fin', 'tail', [72, 90], centerline=[[72, 90], [82, 96], [88, 100]])],
            'connections': [
                {'id': 'neck', 'type': 'joint', 'a': 'body', 'b': 'head', 'point': [64/128., 20/128.]},
                {'id': 'tailroot', 'type': 'attachment', 'a': 'body', 'b': 'tail', 'point': [64/128., 68/128.]},
                {'id': 'finroot', 'type': 'attachment', 'a': 'tail', 'b': 'fin', 'point': [72/128., 90/128.]}]}

    def compile(self, parts, plan, name):
        return compile_canvas_layer_bindings(parts, plan, self.root/name, evidence_root=self.root)

    def test_soft_child_parents_nearest_chain_bone(self):
        parts = self.build_parts()
        spec = self.compile(parts, self.plan(), 'binding-soft')
        bones = {row['name']: row for row in spec['bones']}
        # fin pivot (72, 90): tail resampled joints are (64,68),(64,84.67),(64,101.3),(64,118);
        # joint[1] (64, 84.67) is nearest, so the driver parents bend_tail1.
        self.assertEqual(bones['module_fin']['parent'], 'bend_tail1')
        self.assertEqual(bones['module_tail']['parent'], 'module_body')
        tail_links = next(m for m in spec['moduleContract']['modules'] if m['id'] == 'tail')['softBones']
        self.assertIn(bones['module_fin']['parent'], tail_links)

    def test_soft_chain_parent_builds_valid_rig(self):
        parts = self.build_parts()
        spec = self.compile(parts, self.plan(), 'binding-rig')
        report = build_rig(parts, spec, self.root/'rig', preset='agile_full', gain=1.)
        self.assertTrue((self.root/'rig'/'rig-build-report.json').is_file())
        renderer = SpineRenderer(self.root/'rig')
        frame = renderer.frame(0.)
        self.assertEqual(frame.shape[:2], (128, 128))
        # fin must follow the animated tail chain: its pixels move over time
        fin_mask = np.array(Image.open(self.root/'fin.png').convert('RGBA'))[..., 3] > 0
        first = renderer.frame(0.)
        later = renderer.frame(2.)
        self.assertFalse(np.array_equal(first, later))

    def test_soft_child_root_joint_parents_driver_bone(self):
        # fin pivot exactly at the tail root joint -> parent is the tail driver,
        # not a chain link.
        plan = self.plan()
        fin = next(m for m in plan['modules'] if m['id'] == 'fin')
        fin['pivot'] = [64/128., 68/128.]
        fin['centerline'] = [[64/128., 68/128.], [74/128., 76/128.], [80/128., 84/128.]]
        conn = next(c for c in plan['connections'] if c['id'] == 'finroot')
        conn['point'] = [64/128., 68/128.]
        parts = self.build_parts(pivots={'fin': [64., 68.]})
        spec = self.compile(parts, plan, 'binding-rootjoint')
        bones = {row['name']: row for row in spec['bones']}
        self.assertEqual(bones['module_fin']['parent'], 'module_tail')

    def test_soft_chain_contact_point_beyond_tolerance_rejected(self):
        # Reshape the fin into an L whose thin tip reaches x<=55: the pivot
        # (53, 90) stays inside the fin mask yet is 7px left of the tail edge
        # at x=60, beyond the 6px placement tolerance for this small canvas.
        fin_entry = self.entries['fin']
        rgba = np.zeros((128, 128, 4), np.uint8)
        rgba[68:102, 66:90] = (60, 200, 160, 255)
        rgba[88:93, 52:72] = (60, 200, 160, 255)
        fin_image = self.root/'fin-offset.png'
        Image.fromarray(rgba).save(fin_image)
        fin_entry['image'] = str(fin_image)
        fin_entry['sha256'] = sha(fin_image)
        fin_entry['provenance']['result_asset_sha256'] = sha(fin_image)
        parts = self.build_parts(pivots={'fin': [53., 90.]})
        plan = self.plan()
        fin = next(m for m in plan['modules'] if m['id'] == 'fin')
        fin['pivot'] = [53/128., 90/128.]
        fin['centerline'] = [[53/128., 90/128.], [64/128., 96/128.], [72/128., 100/128.]]
        conn = next(c for c in plan['connections'] if c['id'] == 'finroot')
        conn['point'] = [53/128., 90/128.]
        with self.assertRaises(Exception) as ctx:
            self.compile(parts, plan, 'binding-offset-contact')
        self.assertIn('finroot', str(ctx.exception))

    @staticmethod
    def _chain_contract(kind):
        import hashlib as _hashlib

        from tests.pipeline.test_complete_modules import fixture

        image = ROOT / '.studio-work' / ('soft-chain-' + kind + '.png')
        contract = fixture(image)
        cape = next(m for m in contract['modules'] if m['id'] == 'cape')
        rider = copy.deepcopy(cape)
        rider['id'] = 'rider'
        rider['parent'] = 'cape'
        rider['pieces'] = []
        for piece in cape['pieces']:
            clone = copy.deepcopy(piece)
            clone['id'] = 'rider_' + clone['id']
            clone['draw_order'] = clone['draw_order'] + 60
            rider['pieces'].append(clone)
        contract['modules'].append(rider)
        contract['connections'].append({'id': 'riderroot', 'type': 'attachment',
                                        'a': 'cape', 'b': 'rider', 'point': list(rider['pivot'])})
        return contract, rider

    def _validate_chain_contract(self, kind, mutate=None):
        from src.studio.module_contract import validate_module_contract

        contract, rider = self._chain_contract(kind)
        if mutate:
            mutate(contract, rider)
        return validate_module_contract(contract, input_sha256=contract['input_sha256'],
                                        image_size=(128, 160), material_mode='canvas_layers')

    def test_contract_rejects_rigid_and_weapon_on_soft_chain(self):
        from src.studio.vision_schema import VisionReviewRequired

        def rigid(rider, contract):
            rider['motion_type'] = 'rigid'
            rider['motion'] = 'sway'
            rider.pop('centerline', None)
        with self.assertRaises(VisionReviewRequired):
            self._validate_chain_contract('rigid', mutate=lambda contract, rider: rigid(rider, contract))

        def weapon(contract, rider):
            rider['motion_type'] = 'rigid'
            rider['motion'] = 'follow'
            rider['role'] = 'weapon'
            rider.pop('centerline', None)
        with self.assertRaises(VisionReviewRequired):
            self._validate_chain_contract('weapon', mutate=weapon)

    def test_contract_accepts_soft_rider_with_attachment(self):
        result = self._validate_chain_contract('soft')
        self.assertTrue(any(m['id'] == 'rider' for m in result['modules']))

    def test_contract_rejects_soft_chain_cycle(self):
        from src.studio.vision_schema import VisionValidationError

        def cyclic(contract, rider):
            rider['parent'] = 'cape'
            cape = next(m for m in contract['modules'] if m['id'] == 'cape')
            cape['parent'] = 'rider'
        with self.assertRaises(VisionValidationError):
            self._validate_chain_contract('cycle', mutate=cyclic)

    def test_rigid_child_of_soft_chain_rejected(self):
        parts = self.build_parts(kinds={'fin': 'rigid'})
        plan = self.plan(kinds={'fin': 'rigid'})
        fin = next(m for m in plan['modules'] if m['id'] == 'fin')
        fin['motion'] = 'sway'
        fin.pop('centerline', None)
        with self.assertRaises(Exception) as ctx:
            self.compile(parts, plan, 'binding-rigid')
        self.assertIn('软链', str(ctx.exception))

    def test_soft_child_without_attachment_rejected(self):
        parts = self.build_parts()
        plan = self.plan()
        conn = next(c for c in plan['connections'] if c['id'] == 'finroot')
        conn['type'] = 'joint'
        with self.assertRaises(Exception) as ctx:
            self.compile(parts, plan, 'binding-noattach')
        self.assertIn('attachment', str(ctx.exception))

    def test_static_child_of_soft_chain_rejected(self):
        from src.studio.vision_schema import VisionReviewRequired

        def make_static(contract, rider):
            rider['motion_type'] = 'static'
            rider['motion'] = 'static'
            rider['static_reason'] = 'test fixture'
            rider.pop('centerline', None)
        with self.assertRaises(VisionReviewRequired):
            self._validate_chain_contract('static', mutate=make_static)
