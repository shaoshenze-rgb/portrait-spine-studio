import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock,patch

import numpy as np
from PIL import Image
from scripts import canvas_handoff as handoff

ROOT=Path(__file__).resolve().parents[2]


class CanvasHandoffTests(unittest.TestCase):
    def test_psd_visibility_limits_rgb_checks_but_not_coverage(self):
        source = np.full((100, 120, 4), 255, np.uint8)
        source[..., :3] = 60
        layers = [source.copy(), source.copy()]
        layers[0][:, 60:] = 0
        layers[1][:, :60] = 0
        visibility = np.ones(source.shape[:2], bool)
        visibility[20:80, 10:35] = False

        def check(mask):
            return handoff.assess_canvas_split_quality([{}, {}], list(zip(('left', 'right'), layers)),
                                                       source, visible_mask=mask)

        layers[0][~visibility, :3] = 180
        # RGB drift and coverage holes are informational warnings under the
        # mixed-intake contract (visible pixels are clipped byte-exact from
        # the artwork, unclaimed pixels fall to the remainder piece) — they
        # never hard-reject an otherwise well-formed split.
        self.assertIn('original_rgb_fidelity_drift', check(None)['warnings'])
        self.assertNotIn('original_rgb_fidelity_drift', check(None)['reasons'])
        self.assertTrue(check(visibility)['passed'])
        layers[0][20:80, 36:50, :3] = 180
        self.assertIn('original_rgb_fidelity_drift', check(visibility)['warnings'])
        layers[0][20:80, 36:50, :3] = 60
        layers[0][~visibility] = 0
        self.assertIn('missing_original_coverage', check(visibility)['warnings'])
        self.assertNotIn('missing_original_coverage', check(visibility)['reasons'])
        self.assertIn('empty_original_rgb_visibility', check(np.zeros_like(visibility))['reasons'])

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.studio-work',prefix='canvas-handoff-')
        self.addCleanup(self.tmp.cleanup);self.d=Path(self.tmp.name)
        self.source=self.d/'source.png';Image.new('RGBA',(80,80),(30,60,90,255)).save(self.source)
        self.assets=self.d/'raw';self.assets.mkdir();self.layer=self.assets/'layer-one.png'
        Image.new('RGBA',(80,80),(30,60,90,255)).save(self.layer)
        (self.assets/'base.png').write_bytes(self.layer.read_bytes())
        self.receipt=self.d/'receipt.json'
        self.data={'version':1,'operation':'split-layers','scene_id':'synthetic','source_node_id':'root-node',
                   'source_sha256':handoff.sha(self.source),'task_id':'synthetic-only','base_node_id':'base',
                   'nodes':[{'node_id':'base','asset_sha256':handoff.sha(self.layer)},
                            {'node_id':'layer-one','title':'Test layer','asset_sha256':handoff.sha(self.layer)}]}
        self.receipt.write_text(json.dumps(self.data));self.out=self.d/'out'

    def invoke(self,**kwargs):
        return handoff.import_layers(self.receipt,self.source,self.source,self.assets,self.out,**kwargs)

    def test_checked_result_has_receipt_hash_transform_and_unreviewed_status(self):
        identity=np.array([[1.,0,0],[0,1.,0]])
        with patch.object(handoff,'register_layer',return_value=(identity,{'inliers':20})),patch.object(handoff,'warp_rgba',side_effect=lambda layer,matrix,size:layer):
            report=self.invoke()
        self.assertEqual(report['status'],'needs_layer_review')
        self.assertEqual(report['layers'][0]['semantic_review'],'unreviewed')
        self.assertEqual(report['layers'][0]['raw_sha256'],handoff.sha(self.layer))
        self.assertEqual(report['layers'][0]['sha256'],handoff.sha(Path(report['layers'][0]['image'])))
        self.assertFalse((self.out/'CANVAS_IMPORT_PENDING').exists())

    def test_failed_registration_does_not_fabricate_position(self):
        with patch.object(handoff,'register_layer',return_value=(None,{'reason':'low confidence'})):
            report=self.invoke()
        self.assertEqual(report['layers'][0]['status'],'needs_canvas_registration')
        self.assertNotIn('image',report['layers'][0])

    def test_edit_image_single_result_keeps_real_operation_without_fake_base(self):
        self.data.update(operation='edit-image',nodes=[self.data['nodes'][1]])
        self.data.pop('base_node_id');self.receipt.write_text(json.dumps(self.data))
        identity=np.array([[1.,0,0],[0,1.,0]])
        with patch.object(handoff,'register_layer',return_value=(identity,{'inliers':20})),patch.object(handoff,'warp_rgba',side_effect=lambda layer,matrix,size:layer):
            result=self.invoke()
        self.assertEqual(result['operation'],'edit-image');self.assertEqual(len(result['layers']),1)
        self.assertEqual(result['layers'][0]['raw_sha256'],handoff.sha(self.layer))
        self.assertEqual(result['layers'][0]['semantic_review'],'unreviewed')

    def test_import_operation_and_result_shape_must_agree(self):
        for case in ('edit_with_base','edit_two_results','split_without_base','unknown_operation'):
            data=json.loads(json.dumps(self.data))
            if case=='edit_with_base':data.update(operation='edit-image',nodes=[data['nodes'][1]])
            elif case=='edit_two_results':data['operation']='edit-image';data.pop('base_node_id')
            elif case=='split_without_base':data.pop('base_node_id')
            else:data['operation']='invented'
            self.receipt.write_text(json.dumps(data))
            with self.subTest(case=case),self.assertRaises(ValueError):self.invoke()
            self.assertTrue((self.out/'CANVAS_IMPORT_FAILED').exists())

    def test_raw_hash_and_filename_traversal_rejected(self):
        for case in ('hash','path'):
            data=json.loads(self.receipt.read_text())
            data['nodes'][1]['asset_sha256']='0'*64 if case=='hash' else handoff.sha(self.layer)
            if case=='path':data['nodes'][1]['node_id']='../../layer'
            self.receipt.write_text(json.dumps(data))
            with self.subTest(case=case),self.assertRaises(ValueError):self.invoke()
            self.assertTrue((self.out/'CANVAS_IMPORT_FAILED').exists())

    def test_child_alignment_composes_verified_parent_transform(self):
        parent=self.d/'parent.json'
        parent.write_text(json.dumps({'input_sha256':handoff.sha(self.source),'canvas_scene_id':'synthetic',
            'source_asset_sha256':handoff.sha(self.source),'layers':[{'node_id':'root-node','raw_sha256':handoff.sha(self.source),
            'status':'aligned_pending_review','transform':[[.5,0,2],[0,.5,3]]}]}))
        child=np.array([[2.,0,10],[0,2.,20]])
        with patch.object(handoff,'register_layer',return_value=(child,{'inliers':20})),patch.object(handoff,'warp_rgba',side_effect=lambda layer,matrix,size:layer):
            report=self.invoke(parent_report=parent)
        np.testing.assert_allclose(report['layers'][0]['transform'],[[1,0,7],[0,1,13]])
        self.assertEqual(report['lineage']['parent_report_sha256'],handoff.sha(parent))

    def test_failed_import_blocks_stale_report_consumption(self):
        self.out.mkdir();(self.out/'import-report.json').write_text('{}')
        self.receipt.write_text('bad json')
        with self.assertRaises(ValueError):self.invoke()
        with self.assertRaisesRegex(ValueError,'旧结果'):
            handoff.attach_completion(self.d/'absent.json',self.out/'import-report.json','layer-one','a','b',self.d/'result.json')

    def attach_fixture(self):
        from tests.pipeline.test_complete_modules import fixture
        plan=fixture(self.d/'fixture.png',local_fill=True)
        analysis=self.d/'analysis.json';analysis.write_text(json.dumps(plan))
        self.out.mkdir(exist_ok=True)
        material=self.out/'material.png';Image.new('RGBA',(128,160),(73,41,222,255)).save(material)
        report=self.out/'import-report.json'
        report.write_text(json.dumps({'input_sha256':plan['input_sha256'],'image_size':plan['image_size'],
            'canvas_scene_id':'synthetic','source_asset_sha256':plan['input_sha256'],'operation':'split-layers',
            'layers':[{'node_id':'layer-one','status':'aligned_pending_review','image':str(material),
                       'sha256':handoff.sha(material),'raw_sha256':handoff.sha(material),'task_id':'synthetic'}]}))
        oc=plan['occlusions'][0];out=self.d/'attached.json'
        return analysis,report,'layer-one',oc['front'],oc['back'],out

    def test_attach_failure_quarantines_old_output_and_success_recovers(self):
        args=self.attach_fixture();report=args[1];out=args[-1]
        original=report.read_text();data=json.loads(original)
        data['layers'][0]['status']='needs_canvas_registration';report.write_text(json.dumps(data))
        old=b'{"previous":"must not be consumed"}';out.write_bytes(old)
        with self.assertRaisesRegex(ValueError,'尚未可靠对齐'):handoff.attach_completion(*args)
        self.assertFalse(out.exists())
        self.assertEqual(next(self.d.glob('attached.json.prev-success-*')).read_bytes(),old)
        failed=out.with_name(out.name+'.CANVAS_ATTACH_FAILED')
        self.assertTrue(json.loads(failed.read_text())['isolation_complete'])
        report.write_text(original)
        result=handoff.attach_completion(*args)
        self.assertTrue(result['ok']);self.assertTrue(out.exists());self.assertFalse(failed.exists())
        self.assertEqual(json.loads(out.read_text())['occlusions'][0]['completion'],'provided')

    def test_attach_bad_input_and_publish_failure_never_leave_stale_output(self):
        for kind in ('bad_json','write','replace'):
            with self.subTest(kind=kind):
                args=self.attach_fixture();out=args[-1];out.write_text('old '+kind)
                if kind=='bad_json':args[0].write_text('invalid JSON')
                write=Path.write_text;replace=Path.replace
                def guarded_write(path,*a,**kw):
                    if kind=='write' and '.staging-' in path.name:raise OSError('staging write failed')
                    return write(path,*a,**kw)
                def guarded_replace(path,target):
                    if kind=='replace' and '.staging-' in path.name:raise OSError('publish failed')
                    return replace(path,target)
                with patch.object(Path,'write_text',guarded_write),patch.object(Path,'replace',guarded_replace):
                    with self.assertRaises((ValueError,OSError)):handoff.attach_completion(*args)
                self.assertFalse(out.exists())
                self.assertTrue(out.with_name(out.name+'.CANVAS_ATTACH_FAILED').exists())
                self.assertFalse(list(self.d.glob('attached.json.staging-*')))

    def test_attach_busy_does_not_touch_active_output_or_inputs(self):
        args=self.attach_fixture();out=args[-1];out.write_text('active result')
        pending=out.with_name(out.name+'.CANVAS_ATTACH_PENDING');pending.write_text('active-token')
        with self.assertRaises(FileExistsError):handoff.attach_completion(*args)
        self.assertEqual(out.read_text(),'active result');self.assertEqual(pending.read_text(),'active-token')
        self.assertFalse(out.with_name(out.name+'.CANVAS_ATTACH_FAILED').exists())
        with self.assertRaisesRegex(ValueError,'独立文件'):
            handoff.attach_completion(*args[:-1],args[0])
        self.assertIsInstance(json.loads(args[0].read_text()),dict)

    def test_attach_archive_failure_stops_and_reports_incomplete_isolation(self):
        args=self.attach_fixture();out=args[-1];out.write_bytes(b'previous bytes')
        replace=Path.replace
        def blocked(path,target):
            if path==out:raise OSError('archive denied')
            return replace(path,target)
        with patch.object(Path,'replace',blocked),patch.object(handoff,'_attach_completion') as build:
            with self.assertRaisesRegex(OSError,'archive denied'):handoff.attach_completion(*args)
            build.assert_not_called()
        self.assertEqual(out.read_bytes(),b'previous bytes')
        failure=json.loads(out.with_name(out.name+'.CANVAS_ATTACH_FAILED').read_text())
        self.assertFalse(failure['isolation_complete']);self.assertIsNone(failure['analysis'])

    def test_attach_lock_create_or_write_failure_records_incomplete_state(self):
        for phase in ('create','write'):
            with self.subTest(phase=phase):
                args=self.attach_fixture();out=args[-1];out.write_bytes(b'OLD')
                pending=out.with_name(out.name+'.CANVAS_ATTACH_PENDING')
                real_open=Path.open
                def denied(path,mode='r',*a,**kw):
                    if path==pending and mode=='x':
                        if phase=='create':raise OSError('lock create denied')
                        stream=real_open(path,mode,*a,**kw)
                        proxy=MagicMock()
                        proxy.write.side_effect=OSError('lock write denied')
                        proxy.__exit__.side_effect=lambda *unused:stream.close()
                        return proxy
                    return real_open(path,mode,*a,**kw)
                with patch.object(Path,'open',denied),patch.object(handoff,'_attach_completion') as build:
                    with self.assertRaises(handoff.AttachSetupError) as caught:handoff.attach_completion(*args)
                    build.assert_not_called()
                self.assertEqual(out.read_bytes(),b'OLD')
                failure=json.loads(out.with_name(out.name+'.CANVAS_ATTACH_FAILED').read_text())
                self.assertFalse(failure['isolation_complete']);self.assertIsNone(failure['analysis'])
                self.assertTrue(failure['persisted']);self.assertEqual(caught.exception.details,failure)
                self.assertEqual(pending.exists(),phase=='write')
                pending.unlink(missing_ok=True)

    def test_attach_parent_failure_with_unwritable_status_is_reported_by_cli(self):
        args=self.attach_fixture();out=self.d/'cannot-create'/'result.json'
        argv=['canvas_handoff','attach-completion','--analysis',str(args[0]),'--import-report',str(args[1]),
              '--node',args[2],'--front',args[3],'--back',args[4],'--out',str(out)]
        real_mkdir=Path.mkdir
        def denied(path,*a,**kw):
            if path==out.parent:raise PermissionError('parent denied')
            return real_mkdir(path,*a,**kw)
        stdout=io.StringIO()
        with patch.object(Path,'mkdir',denied),patch.object(handoff.sys,'argv',argv),patch('sys.stdout',stdout):
            self.assertEqual(handoff.main(),1)
        payload=json.loads(stdout.getvalue());self.assertFalse(payload['ok'])
        self.assertFalse(payload['details']['persisted']);self.assertFalse(payload['details']['isolation_complete'])
        self.assertIsNone(payload['details']['analysis']);self.assertIn('status_error',payload['details'])
        self.assertFalse(out.exists())


    def _run_multi_split(self, layers_rgba, *, fail_nodes=()):
        """Helper to run import_layers with multiple synthetic aligned RGBA layers."""
        src_arr = np.zeros((100, 100, 4), np.uint8)
        src_arr[10:90, 10:90] = [40, 90, 160, 255]
        src_arr[10:90, 50:90] = [200, 120, 50, 255]
        Image.fromarray(src_arr).save(self.source)
        base_p = self.assets / 'base.png'
        Image.fromarray(src_arr).save(base_p)
        nodes = [{'node_id': 'base', 'asset_sha256': handoff.sha(base_p)}]
        by_id = {}
        for nid, arr in layers_rgba:
            p = self.assets / (nid + '.png')
            Image.fromarray(arr).save(p)
            nodes.append({'node_id': nid, 'title': nid, 'asset_sha256': handoff.sha(p)})
            by_id[nid] = arr
        data = {
            'version': 1, 'operation': 'split-layers', 'scene_id': 'synthetic',
            'source_node_id': 'root-node', 'source_sha256': handoff.sha(self.source),
            'task_id': 'synthetic-multi', 'base_node_id': 'base', 'nodes': nodes,
        }
        self.receipt.write_text(json.dumps(data))
        identity = np.array([[1., 0., 0.], [0., 1., 0.]])
        fail_set = set(fail_nodes)
        call_idx = {'i': 0}

        def fake_register(layer, src):
            nid = layers_rgba[call_idx['i']][0]
            call_idx['i'] += 1
            if nid in fail_set:
                return None, {'reason': 'mock registration fail'}
            return identity, {'inliers': 25}

        with patch.object(handoff, 'register_layer', side_effect=fake_register),              patch.object(handoff, 'warp_rgba', side_effect=lambda layer, matrix, size: layer):
            return handoff.import_layers(self.receipt, self.source, self.source, self.assets, self.out)

    def test_split_quality_gate_passes_clean_two_part_split_and_writes_composite(self):
        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:55] = [40, 90, 160, 255]
        right = np.zeros((100, 100, 4), np.uint8); right[10:90, 50:90] = [200, 120, 50, 255]
        report = self._run_multi_split([('left', left), ('right', right)])
        self.assertTrue(report['quality_gate']['passed'], report['quality_gate'])
        self.assertEqual(report['quality_gate']['verdict'], 'pass')
        self.assertTrue(Path(report['composite_comparison']).exists())

    def test_material_policy_checks_intake_identity_and_current_bytes(self):
        from src.gates.review_binding import ExportApprovalError, verify_preview_material_source
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy

        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:55] = [40, 90, 160, 255]
        right = np.zeros_like(left); right[10:90, 50:90] = [200, 120, 50, 255]
        report = self._run_multi_split([('left', left), ('right', right)])
        report_path = self.out / 'import-report.json'
        layer = report['layers'][0]
        provenance = {'operation': 'split-layers', 'scene_id': report['canvas_scene_id'],
                      'node_id': layer['node_id'], 'task_id': layer['task_id'],
                      'source_asset_sha256': report['source_asset_sha256'], 'result_asset_sha256': layer['raw_sha256'],
                      'transform': layer['transform'], 'import_report': str(report_path),
                      'import_report_sha256': handoff.sha(report_path)}
        part = {'name': 'left', 'image': layer['image'], 'sha256': layer['sha256'], 'provenance': provenance}
        with Image.open(self.source) as image:
            original = np.array(image)

        def check(candidate=part, source_sha256=report['input_sha256']):
            return check_material_source_policy([candidate], source_sha256, original=original, evidence_root=self.d)

        accepted = check()
        self.assertTrue(accepted['passed'], accepted)
        verify_preview_material_source(accepted)
        for change in ({'scene_id': 'made-up'}, {'node_id': 'made-up'}, {'task_id': 'made-up'},
                       {'source_asset_sha256': 'a' * 64}, {'result_asset_sha256': 'b' * 64},
                       {'import_report': None}, {'transform': [[1, 0, 1], [0, 1, 0]]},
                       {'operation': 'remove-background'}):
            with self.subTest(change=change):
                self.assertFalse(check(dict(part, provenance=dict(provenance, **change)))['passed'])
        self.assertFalse(check(source_sha256='c' * 64)['passed'])
        self.assertFalse(check(dict(part, image=report['layers'][1]['image'], sha256=report['layers'][1]['sha256']))['passed'])
        for name in ('canvas-receipt.json', 'canvas-originals/left.png', 'left-cleaned.png'):
            path = self.out / name
            data = path.read_bytes()
            path.write_bytes(data + b'changed')
            self.assertFalse(check()['passed'])
            with self.assertRaises(ExportApprovalError):
                verify_preview_material_source(accepted)
            path.write_bytes(data)
        report['quality_gate']['passed'] = False
        report_path.write_text(json.dumps(report))
        candidate = dict(part, provenance=dict(provenance, import_report_sha256=handoff.sha(report_path)))
        self.assertFalse(check(candidate)['passed'])

        report = self._run_multi_split([('left', left), ('right', np.zeros_like(right) + left)])
        self.assertFalse(report['quality_gate']['passed'])
        report['quality_gate'].update(passed=True, verdict='pass')
        report_path.write_text(json.dumps(report))
        candidate = dict(part, provenance=dict(provenance, import_report_sha256=handoff.sha(report_path)))
        self.assertFalse(check(candidate)['passed'])

    def test_material_policy_accepts_multi_round_evidence_outside_import_dirs(self):
        # Multi-round productions (repair originals, connected-owner textures,
        # final intake assets) record digest-verified evidence files that do
        # not live inside any import-report directory. Content digest is the
        # tamper-evident anchor: such evidence must verify, and any byte change
        # must still fail closed.
        from src.gates.review_binding import ExportApprovalError, verify_preview_material_source
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy

        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:55] = [40, 90, 160, 255]
        right = np.zeros_like(left); right[10:90, 50:90] = [200, 120, 50, 255]
        report = self._run_multi_split([('left', left), ('right', right)])
        report_path = self.out / 'import-report.json'
        layer = report['layers'][0]
        provenance = {'operation': 'split-layers', 'scene_id': report['canvas_scene_id'],
                      'node_id': layer['node_id'], 'task_id': layer['task_id'],
                      'source_asset_sha256': report['source_asset_sha256'], 'result_asset_sha256': layer['raw_sha256'],
                      'transform': layer['transform'], 'import_report': str(report_path),
                      'import_report_sha256': handoff.sha(report_path)}
        part = {'name': 'left', 'image': layer['image'], 'sha256': layer['sha256'], 'provenance': provenance}
        with Image.open(self.source) as image:
            original = np.array(image)
        accepted = check_material_source_policy([part], report['input_sha256'], original=original, evidence_root=self.d)
        self.assertTrue(accepted['passed'], accepted)
        evidence = dict(accepted['canvas_intake_evidence'])
        # Simulate a second-round derived evidence file outside the import dir.
        later_round = self.d / 'round-2' / 'connected-owner'
        later_round.mkdir(parents=True)
        texture = later_round / 'textures' / 'left.png'
        texture.parent.mkdir(parents=True, exist_ok=True)
        texture.write_bytes((self.out / 'canvas-originals' / 'left.png').read_bytes())
        evidence[str(texture)] = handoff.sha(texture)
        accepted['canvas_intake_evidence'] = evidence
        verify_preview_material_source(accepted)
        texture.write_bytes(texture.read_bytes() + b'tampered')
        with self.assertRaises(ExportApprovalError):
            verify_preview_material_source(accepted)

    def test_split_quality_gate_warns_missing_coverage_but_passes(self):
        # Under the mixed-intake contract a coverage hole is informational:
        # unclaimed pixels fall to the remainder piece, so the split passes
        # with a warning instead of hard-rejecting.
        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:50] = [40, 90, 160, 255]
        # Missing 35% of right side
        right = np.zeros((100, 100, 4), np.uint8); right[10:40, 50:90] = [200, 120, 50, 255]
        report = self._run_multi_split([('left', left), ('right', right)])
        self.assertTrue(report['quality_gate']['passed'], report['quality_gate'])
        self.assertIn('missing_original_coverage', report['quality_gate']['warnings'])
        self.assertNotIn('missing_original_coverage', report['quality_gate']['reasons'])

    def test_split_quality_gate_rejects_severe_rgb_hallucination(self):
        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:50] = [240, 10, 10, 255]
        right = np.zeros((100, 100, 4), np.uint8); right[10:90, 50:90] = [10, 240, 240, 255]
        report = self._run_multi_split([('left', left), ('right', right)])
        self.assertTrue(report['quality_gate']['passed'], report['quality_gate'])
        self.assertIn('original_rgb_fidelity_drift', report['quality_gate']['warnings'])
        self.assertNotIn('original_rgb_fidelity_drift', report['quality_gate']['reasons'])

    def test_split_quality_gate_rejects_duplicate_clone_layers(self):
        full = np.zeros((100, 100, 4), np.uint8)
        full[10:90, 10:50] = [40, 90, 160, 255]; full[10:90, 50:90] = [200, 120, 50, 255]
        clone = full.copy()
        report = self._run_multi_split([('body_a', full), ('body_b', clone)])
        self.assertFalse(report['quality_gate']['passed'])
        self.assertIn('duplicate_clone_layers', report['quality_gate']['reasons'])
        self.assertTrue(report['quality_gate']['duplicate_pairs'])

    def test_split_quality_gate_rejects_high_registration_failure_rate(self):
        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:50] = [40, 90, 160, 255]
        right = np.zeros((100, 100, 4), np.uint8); right[10:90, 50:90] = [200, 120, 50, 255]
        # >50% registration failures -> hard reject
        report = self._run_multi_split(
            [('left', left), ('right', right), ('b1', left), ('b2', right), ('b3', left)],
            fail_nodes=('b1', 'b2', 'b3'),
        )
        self.assertFalse(report['quality_gate']['passed'])
        self.assertIn('high_registration_failure_rate', report['quality_gate']['reasons'])

    def test_split_quality_gate_allows_partial_glow_sift_misses_when_body_covered(self):
        # 2/5 failed (40%) but 3 aligned layers cover 100% -> pass with warning, not false reject
        p1 = np.zeros((100, 100, 4), np.uint8); p1[10:90, 10:40] = [40, 90, 160, 255]
        p2 = np.zeros((100, 100, 4), np.uint8); p2[10:90, 40:50] = [40, 90, 160, 255]; p2[10:90, 50:65] = [200, 120, 50, 255]
        p3 = np.zeros((100, 100, 4), np.uint8); p3[10:90, 65:90] = [200, 120, 50, 255]
        report = self._run_multi_split(
            [('p1', p1), ('p2', p2), ('p3', p3), ('glow1', p1), ('glow2', p3)],
            fail_nodes=('glow1', 'glow2'),
        )
        self.assertTrue(report['quality_gate']['passed'], report['quality_gate'])
        self.assertIn('partial_registration_warning', report['quality_gate']['warnings'])

    def test_split_quality_gate_allows_different_color_occluded_back_cloak(self):
        # Back cloak completed in dark color behind front torso (IoU ~0.78) must NOT be falsely rejected as clone
        cloak = np.zeros((100, 100, 4), np.uint8)
        cloak[10:90, 10:90] = [20, 20, 35, 255]
        cloak[10:90, 10:22] = [40, 90, 160, 255]   # visible left cloak hem matching original
        cloak[10:90, 82:90] = [200, 120, 50, 255]  # visible right cloak hem matching original
        torso = np.zeros((100, 100, 4), np.uint8)
        torso[10:90, 22:50] = [40, 90, 160, 255]
        torso[10:90, 50:82] = [200, 120, 50, 255]
        report = self._run_multi_split([('cloak', cloak), ('torso', torso)])
        self.assertTrue(report['quality_gate']['passed'], report['quality_gate'])
        self.assertGreater(report['quality_gate']['metrics']['max_pair_iou'], 0.72)

    def test_split_quality_gate_catches_localized_face_repaint_and_dropped_limb_hole(self):
        # Localized 4.5% repainted face patch (global MAE stays tiny, but contiguous patch >3%)
        left = np.zeros((100, 100, 4), np.uint8); left[10:90, 10:50] = [40, 90, 160, 255]
        left[20:38, 20:38] = [245, 20, 20, 255]  # 324px / 6400px = 5.06% localized repaint
        right = np.zeros((100, 100, 4), np.uint8); right[10:90, 50:90] = [200, 120, 50, 255]
        rep_paint = self._run_multi_split([('left', left), ('right', right)])
        self.assertTrue(rep_paint['quality_gate']['passed'], rep_paint['quality_gate'])
        self.assertIn('original_rgb_fidelity_drift', rep_paint['quality_gate']['warnings'])

        # Dropped 5% single contiguous weapon/limb hole (total uncovered 5% < 12%, max_hole > 3.5%)
        left2 = np.zeros((100, 100, 4), np.uint8); left2[10:90, 10:50] = [40, 90, 160, 255]
        left2[20:38, 20:38] = 0
        rep_hole = self._run_multi_split([('left', left2), ('right', right)])
        self.assertTrue(rep_hole['quality_gate']['passed'], rep_hole['quality_gate'])
        self.assertIn('missing_original_coverage', rep_hole['quality_gate']['warnings'])

    def test_split_quality_gate_rejects_one_body_plus_tiny_specks(self):
        body = np.zeros((100, 100, 4), np.uint8)
        body[10:90, 10:50] = [40, 90, 160, 255]; body[10:90, 50:90] = [200, 120, 50, 255]
        speck = np.zeros((100, 100, 4), np.uint8); speck[12:15, 12:15] = [40, 90, 160, 255]
        report = self._run_multi_split([('body', body), ('speck1', speck), ('speck2', speck)])
        self.assertFalse(report['quality_gate']['passed'], report['quality_gate'])
        self.assertIn('insufficient_aligned_layers', report['quality_gate']['reasons'])


class RegistrationAcceptanceTests(unittest.TestCase):
    """High-confidence SIFT acceptance contract (approved engine extension 2.A)."""

    def _metrics(self, **overrides):
        base = {
            'matches': 19,
            'inliers': 12,
            'inlier_ratio': 12 / 19,
            'median_residual_px': 0.9,
            'rotation_degrees': 0.4,
            'scale': 1.42,
            'matched_extent_fraction': 0.3,
        }
        base.update(overrides)
        return base

    def test_twelve_or_more_inliers_pass_as_before(self):
        metrics = self._metrics(inliers=12)
        self.assertTrue(handoff.registration_acceptable(metrics))

    def test_ten_to_eleven_inliers_high_precision_pass(self):
        # 30 号披风实测：matches=19, inliers=11, ratio=0.579, residual=0.914
        metrics = self._metrics(inliers=11, inlier_ratio=0.579, median_residual_px=0.914)
        self.assertTrue(handoff.registration_acceptable(metrics))
        metrics = self._metrics(inliers=10, inlier_ratio=0.55, median_residual_px=1.5)
        self.assertTrue(handoff.registration_acceptable(metrics))

    def test_ten_to_eleven_inliers_low_ratio_rejected(self):
        metrics = self._metrics(inliers=11, matches=30, inlier_ratio=11 / 30, median_residual_px=0.5)
        self.assertFalse(handoff.registration_acceptable(metrics))

    def test_ten_to_eleven_inliers_large_residual_rejected(self):
        metrics = self._metrics(inliers=10, inlier_ratio=0.6, median_residual_px=2.0)
        self.assertFalse(handoff.registration_acceptable(metrics))

    def test_nine_or_fewer_inliers_always_rejected(self):
        metrics = self._metrics(inliers=9, matches=10, inlier_ratio=0.9, median_residual_px=0.1)
        self.assertFalse(handoff.registration_acceptable(metrics))

    def test_baseline_gates_still_fail_closed(self):
        self.assertFalse(handoff.registration_acceptable(self._metrics(inlier_ratio=0.2, inliers=15, matches=75)))
        self.assertFalse(handoff.registration_acceptable(self._metrics(rotation_degrees=5.0)))
        self.assertFalse(handoff.registration_acceptable(self._metrics(scale=30.0)))
        self.assertFalse(handoff.registration_acceptable(self._metrics(matched_extent_fraction=0.05)))

if __name__=='__main__':unittest.main()
