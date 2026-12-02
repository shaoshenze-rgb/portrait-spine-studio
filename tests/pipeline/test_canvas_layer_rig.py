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

    def test_general_effect_stays_on_edge_and_pulses_in_native_render(self):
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
        timeline = renderer.sk.json['animations']['idle']['bones'][module['bone']]
        self.assertEqual(set(timeline), {'scale'})
        initial = renderer.frame(0, slot_names={'flame'})
        pulsed = renderer.frame(2, slot_names={'flame'})
        self.assertLess(pulsed[42, -1, 3], initial[42, -1, 3])
        self.assertGreater(pulsed[42, -1, 3], 0)
        np.testing.assert_array_equal(renderer.frame(8, slot_names={'flame'}), initial)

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
        source = root/'source.png'; Image.new('RGBA', (w,h)).save(source)
        material = {'version':1, 'material_mode':'canvas_layers', 'source_image':str(source),
                    'source_sha256':sha(source), 'image_size':[w,h], 'pieces':[]}
        modules = []
        for order, (name, polygon) in enumerate(shapes.items()):
            mask = rasterize_polygons([[[x/w,y/h] for x,y in polygon]], w, h)
            rgba = np.zeros((h,w,4),np.uint8); rgba[mask] = [30+order*35,70,140,255]
            path = root/(name+'.png'); Image.fromarray(rgba).save(path)
            kind = 'static' if name == 'foot' else 'rigid'
            material['pieces'].append({'id':name, 'module_id':name, 'kind':'rigid', 'parent':parents[name],
                'pivot':pivots[name], 'draw_order':order, 'image':str(path), 'sha256':sha(path),
                'provenance':{'operation':'local-direct-split',
                    'local_derivation':{'method':'test_fixture','source_sha256':sha(source)},
                    'source_asset_sha256':sha(source),'result_asset_sha256':sha(path),'transform':[[1,0,0],[0,1,0]]}})
            m = {'id':name,'role':roles[name],'motion_type':kind,'parent':parents[name],
                 'pivot':[pivots[name][0]/w,pivots[name][1]/h],'confidence':.95}
            if name == 'foot': m['static_reason'] = 'declared ground contact'
            modules.append(m)
        parts = root/'parts'; materialize_canvas_layer_parts(material, parts, evidence_root=root)
        connections = [{'id':n, 'type':'joint','a':parents[n],'b':n,'point':m['pivot']}
                       for n,m in zip(shapes,modules) if parents[n]]
        connections.append({'id':'anchor','type':'foot_anchor','a':'upper','b':'foot',
                            'point':[62/w,145/h],'chain':['upper','lower']})
        plan = {'pose_type':'grounded','anatomy':'humanoid_full','modules':modules,'connections':connections}
        spec = compile_canvas_layer_bindings(parts, plan, root/'binding', evidence_root=root, strict_placement=False)
        made = build_rig(parts, spec, root/'rig')
        self.assertEqual(spec['moduleContract']['contacts'][-1]['type'], 'foot')
        self.assertEqual(len(spec['ik']), 1)
        self.assertLess(made['report']['moduleMotionPreflight']['rigidAnchorMaxDriftPx'], .001)
        renderer = SpineRenderer(root/'rig'); positions = []
        for t in np.linspace(0,8,17):
            renderer.pose(float(t)); foot = renderer.sk.by_name['module_foot']
            positions.append([foot.worldX, foot.worldY])
        self.assertLess(np.ptp(positions, axis=0).max(), 1e-8)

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
        head['motion_scale'] = 2
        with self.assertRaises(ValueError): resolve_module_motion(spec,'agile_full',duration=8)


if __name__ == '__main__': unittest.main()
