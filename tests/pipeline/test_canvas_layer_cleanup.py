import unittest
import numpy as np
from src.pipeline.canvas_layer_cleanup import clean_layer,cleanup_layers,check_missing_original_regions,dilate

class CanvasCleanupTests(unittest.TestCase):
    def test_general_cleanup_keeps_original_translucent_details(self):
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import cleanup_layers

        original = np.zeros((40, 40, 4), dtype=np.uint8)
        original[12:28, 12:28] = (24, 30, 48, 255)
        original[11, 12:28] = (220, 220, 220, 100)
        original[7, 7] = (240, 170, 30, 3)
        layer = original.copy()
        layer[2, 2] = (60, 60, 60, 100)
        layers = [{'id': 'body', 'role': 'torso', 'draw_order': 0, 'rgba': layer}]
        _, _, composite = cleanup_layers(layers, original, preserve_source_pixels=True)
        np.testing.assert_array_equal(composite, np.asarray(Image.fromarray(original)))

    def test_general_cleanup_removes_hidden_fringe_and_preserves_visible_art(self):
        from PIL import Image
        from src.gates.contact_motion import compare_premultiplied_rgba as diff, premultiply_rgba as pm

        back = np.zeros((32, 36, 4), dtype=np.uint8)
        back[10:26, 5:30] = (4, 16, 32, 255)
        back[9, 5:30] = (255, 255, 255, 220)
        back[8, 7] = (230, 230, 230, 3)
        front = np.zeros_like(back)
        front[7:12, 5:15] = (80, 32, 16, 255)
        original = np.asarray(Image.alpha_composite(Image.fromarray(back), Image.fromarray(front)))
        layers = [{'id': 'rear', 'role': 'torso', 'draw_order': 0, 'rgba': back},
                  {'id': 'front', 'role': 'head', 'draw_order': 1, 'rgba': front}]

        _, _, old_composite = cleanup_layers(layers, original)
        self.assertGreater(diff(pm(original), pm(old_composite))['maxRGBA'], 190)
        cleaned, report, composite = cleanup_layers(layers, original, preserve_source_pixels=True)
        self.assertEqual(diff(pm(original), pm(composite))['maxRGBA'], 0)
        np.testing.assert_array_equal(cleaned[0]['rgba'][9, 7], (4, 16, 32, 220))
        np.testing.assert_array_equal(cleaned[0]['rgba'][8, 7], (0, 0, 0, 0))
        np.testing.assert_array_equal(cleaned[0]['rgba'][9, 21], back[9, 21])
        self.assertGreater(report['layers']['rear']['defringed_pixels'], 0)

    def test_general_cleanup_routes_contributing_residue_for_adjustment(self):
        from PIL import Image
        from src.gates.human_preview import general_rig_review_gates
        rear = np.zeros((24, 24, 4), dtype=np.uint8)
        rear[10:20, 5:19] = (25, 40, 55, 255)
        rear[9, 5:19] = (220, 220, 220, 180)
        front = np.zeros_like(rear)
        front[9, 5:19] = (100, 30, 45, 128)
        original = np.asarray(Image.alpha_composite(Image.fromarray(rear), Image.fromarray(front)))
        layers = [{'id': 'rear', 'role': 'torso', 'draw_order': 0, 'rgba': rear},
                  {'id': 'front', 'role': 'head', 'draw_order': 1, 'rgba': front}]
        cleaned, report, composite = cleanup_layers(layers, original, preserve_source_pixels=True)
        np.testing.assert_array_equal(cleaned[0]['rgba'], rear)
        np.testing.assert_array_equal(composite, original)
        self.assertTrue(any(w['code'] == 'visible_layer_residue' and w['layer'] == 'rear'
                            for w in report['warnings']))
        diagnostics = {'cleanup': report, 'dynamic_checks': {'new_gap': {'area_px': 0},
                       'rigid_max_singular_deviation': 0}}
        self.assertIs(general_rig_review_gates(diagnostics, grip_failures=[])['one_object_per_part'], False)

    def test_general_repairs_visible_pinholes_and_leaves_large_holes_for_canvas(self):
        from src.pipeline.canvas_layer_cleanup import repair_small_layer_holes

        original = np.zeros((24, 24, 4), np.uint8)
        original[2:22, 2:22] = (20, 60, 100, 255)
        rgba = original.copy()
        rgba[4, 4] = 0
        rgba[8:13, 8:13] = 0
        rgba[20, 20] = 0
        original[20, 20] = 0
        layer = {'id': 'body', 'rgba': rgba, 'role': 'torso', 'enabled': True}
        repairs = repair_small_layer_holes([layer], original)
        self.assertEqual({entry['action'] for entry in repairs}, {'original_pixels', 'canvas_patch_review'})
        np.testing.assert_array_equal(rgba[4, 4], original[4, 4])
        self.assertFalse(rgba[8:13, 8:13, 3].any())
        self.assertEqual(rgba[20, 20, 3], 0)

    def test_outside_and_background_holes_removed_hidden_interior_kept(self):
        original=np.zeros((80,80,4),np.uint8);original[10:70,10:70]=[20,30,40,255];original[30:40,30:40]=0
        layer=np.full_like(original,255);clean,stats=clean_layer(layer,original)
        self.assertTrue((clean[~dilate(original[...,3]>8)]==0).all())
        np.testing.assert_array_equal(clean[20:25,20:25],layer[20:25,20:25])
        self.assertEqual(stats['outside_ratio_after'],0);self.assertGreater(stats['removed_outside_pixels'],0)
    def test_white_fringe_replaced_with_local_interior_color_without_alpha_change(self):
        original=np.full((20,20,4),255,np.uint8);layer=np.zeros_like(original)
        layer[5:15,5:15]=[25,40,55,255];layer[4,5:15]=[220,220,220,100];layer[0,0]=[255,255,255,2]
        clean,stats=clean_layer(layer,original)
        self.assertEqual(clean[4,8,3],100);self.assertLess(clean[4,8,0],50);self.assertEqual(clean[0,0,3],0)
        self.assertGreater(stats['defringed_pixels'],0)
    def test_muddy_effect_omit_reveals_hand(self):
        original=np.zeros((50,50,4),np.uint8);original[10:40,10:40]=[40,80,110,255]
        flame=np.full_like(original,[240,70,0,255])
        layers=[{'id':'hand','rgba':original,'role':'hand','draw_order':0},
                {'id':'effect','rgba':flame,'role':'effect_group','draw_order':1,'effect_mode':'omit'}]
        _,report,composite=cleanup_layers(layers,original)
        np.testing.assert_array_equal(composite[20,20],original[20,20])
        self.assertEqual(report['warnings'][0]['code'],'MUDDY_EFFECT_LAYER_DETECTED')

    def test_verified_psd_effect_overlap_is_exempt_but_outside_never_is(self):
        def fixture():
            original=np.zeros((50,50,4),np.uint8);original[10:40,10:40]=[40,80,110,255]
            flame=np.zeros_like(original);flame[10:40,10:40]=[240,70,0,255]
            return original,[{'id':'body','rgba':original.copy(),'role':'torso','draw_order':0},
                             {'id':'ring','rgba':flame.copy(),'role':'effect_group','draw_order':1}]
        def muddy(report):
            return [w for w in report['warnings'] if w['code']=='MUDDY_EFFECT_LAYER_DETECTED']

        original,layers=fixture()
        _,report,_=cleanup_layers([{**layer,'rgba':layer['rgba'].copy()} for layer in layers],original,
                                 verified_psd_layer_ids={'ring'})
        self.assertEqual(muddy(report),[])

        _,report,_=cleanup_layers([{**layer,'rgba':layer['rgba'].copy()} for layer in layers],original)
        self.assertEqual(len(muddy(report)),1)
        _,report,_=cleanup_layers([{**layer,'rgba':layer['rgba'].copy()} for layer in layers],original,
                                 verified_psd_layer_ids={'other'})
        self.assertEqual(len(muddy(report)),1)

        original,layers=fixture()
        layers[1]['rgba'][:, 0:8]=[240,70,0,255]
        _,report,_=cleanup_layers([{**layer,'rgba':layer['rgba'].copy()} for layer in layers],original,
                                 verified_psd_layer_ids={'ring'})
        self.assertEqual(len(muddy(report)),1)

    def test_original_extract_uses_source_pixels_and_missing_component_threshold(self):
        original=np.zeros((60,60,4),np.uint8);original[5:30,5:30]=[250,120,15,255];original[35:55,35:55]=[80,90,110,255]
        clean,_=clean_layer(np.full_like(original,255),original,effect_mode='original_extract')
        np.testing.assert_array_equal(clean[10,10],original[10,10]);self.assertEqual(clean[40,40,3],0)
        regions=check_missing_original_regions(original,clean)
        self.assertEqual(regions,[{'area_px':400,'bbox':[35,35,55,55]}])
        full=np.full((32,32,4),255,np.uint8)
        self.assertEqual(check_missing_original_regions(full,np.zeros_like(full))[0]['area_px'],1024)

    def test_same_source_copy_warns_but_derived_underlap_does_not(self):
        from src.pipeline.local_body_split import BodyLayer,split_local_body
        original=np.full((80,80,4),[45,61,138,255],np.uint8)
        original[:,40:]=[229,144,56,255]
        front=np.zeros_like(original);front[:,40:]=original[:,40:]
        lower=original.copy();lower[:,48:]=0
        provenance={'local_derivation':{'parent_aligned_sha256':'abc'}}
        layers=[{'id':'lower','rgba':lower,'draw_order':0,'kind':'rigid','provenance':provenance},
                {'id':'front','rgba':front,'draw_order':1,'kind':'rigid','provenance':provenance}]
        _,report,_=cleanup_layers(layers,original)
        self.assertEqual(report['warnings'][0]['code'],'local_layer_pixel_bleed')
        self.assertEqual(report['warnings'][0]['layers'],['lower','front'])
        self.assertEqual(report['warnings'][0]['duplicate_pixels'],640)
        masks=[BodyLayer('lower',lower[...,3]>0,0),BodyLayer('front',front[...,3]>0,1)]
        split=split_local_body(original,masks,padding_px=8)
        self.assertEqual(split.stats['layers']['lower']['padding_px'],80)
        layers[0]['rgba']=split.rgba['lower']
        _,report,_=cleanup_layers(layers,original)
        self.assertEqual(report['warnings'],[])

    def test_prepare_scans_soft_layer_not_generated_by_splitter_even_without_cleanup(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import inspect_canvas_parts_warnings,prepare_canvas_parts
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
        root_dir=Path(__file__).resolve().parents[2]/'.studio-work'
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            root=Path(tmp)
            original=np.full((75,120,4),255,np.uint8)
            source=root/'original.png';Image.fromarray(original).save(source)
            soft=np.zeros_like(original);soft[5:35,5:27]=255;soft[5:35,69:96]=255
            original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            pieces=[]
            for index,(name,kind,rgba) in enumerate([('coat','soft',soft),('body','rigid',original)]):
                path=root/(name+'.png');Image.fromarray(rgba).save(path)
                pieces.append({'id':name,'module_id':name,'kind':kind,'parent':None,'pivot':[15,15],
                               'draw_order':index,'image':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                               'provenance':{'operation':'local-direct-split',
                                             'local_derivation':{'method':'test_fixture','source_sha256':original_hash},
                                             'source_asset_sha256':original_hash,'result_asset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                             'transform':[[1,0,0],[0,1,0]]}})
            parts=root/'base'
            materialize_canvas_layer_parts({'version':1,'material_mode':'canvas_layers','image_size':[120,75],
               'source_image':str(source),'source_sha256':original_hash,'pieces':pieces},parts,evidence_root=root)
            plan={'modules':[{'id':'coat','role':'cloth'},{'id':'body','role':'torso'}]}
            _,_,report=prepare_canvas_parts(parts,plan,root/'prepared',evidence_root=root,cleanup=False)
            warnings=report['warnings']
            self.assertEqual(warnings,inspect_canvas_parts_warnings(parts,evidence_root=root)['warnings'])
            self.assertEqual(warnings,json.loads((root/'prepared/cleanup-report.json').read_text())['warnings'])
            self.assertEqual(warnings[0]['code'],'separated_soft_islands')
            self.assertEqual([island['pixels'] for island in warnings[0]['islands']],[660,810])

    def test_scattered_effect_particles_never_flagged_but_soft_fins_still_flagged(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import prepare_canvas_parts
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
        root_dir=Path(__file__).resolve().parents[2]/'.studio-work'

        def build_and_prepare(root,role):
            original=np.full((75,120,4),255,np.uint8)
            source=root/'original.png';Image.fromarray(original).save(source)
            original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            soft=np.zeros_like(original);soft[5:35,5:27]=255;soft[5:35,69:96]=255
            pieces=[]
            for index,(name,kind,rgba) in enumerate([('spray','soft',soft),('body','rigid',original)]):
                path=root/(name+'.png');Image.fromarray(rgba).save(path)
                pieces.append({'id':name,'module_id':name,'kind':kind,'parent':None,'pivot':[15,15],
                               'draw_order':index,'image':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                               'provenance':{'operation':'local-direct-split',
                                             'local_derivation':{'method':'test_fixture','source_sha256':original_hash},
                                             'source_asset_sha256':original_hash,'result_asset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                             'transform':[[1,0,0],[0,1,0]]}})
            parts=root/'base'
            materialize_canvas_layer_parts({'version':1,'material_mode':'canvas_layers','image_size':[120,75],
               'source_image':str(source),'source_sha256':original_hash,'pieces':pieces},parts,evidence_root=root)
            plan={'modules':[{'id':'spray','role':role},{'id':'body','role':'torso'}]}
            _,_,report=prepare_canvas_parts(parts,plan,root/'prepared',evidence_root=root,cleanup=False)
            return report['warnings']

        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            warnings=build_and_prepare(Path(tmp),'effect_group')
            self.assertNotIn('separated_soft_islands',[w['code'] for w in warnings])
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            warnings=build_and_prepare(Path(tmp),'fin')
            islands=[w for w in warnings if w['code']=='separated_soft_islands']
            self.assertEqual(len(islands),1)
            self.assertEqual(islands[0]['layer'],'spray')

    def test_inspect_warnings_entrypoint_honors_plan_roles_for_effect_groups(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import inspect_canvas_parts_warnings
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
        root_dir=Path(__file__).resolve().parents[2]/'.studio-work'

        def build(root):
            original=np.full((75,120,4),255,np.uint8)
            source=root/'original.png';Image.fromarray(original).save(source)
            original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            soft=np.zeros_like(original);soft[5:35,5:27]=255;soft[5:35,69:96]=255
            pieces=[]
            for index,(name,kind,rgba) in enumerate([('spray','soft',soft),('body','rigid',original)]):
                path=root/(name+'.png');Image.fromarray(rgba).save(path)
                pieces.append({'id':name,'module_id':name,'kind':kind,'parent':None,'pivot':[15,15],
                               'draw_order':index,'image':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                               'provenance':{'operation':'local-direct-split',
                                             'local_derivation':{'method':'test_fixture','source_sha256':original_hash},
                                             'source_asset_sha256':original_hash,'result_asset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                             'transform':[[1,0,0],[0,1,0]]}})
            parts=root/'base'
            materialize_canvas_layer_parts({'version':1,'material_mode':'canvas_layers','image_size':[120,75],
               'source_image':str(source),'source_sha256':original_hash,'pieces':pieces},parts,evidence_root=root)
            return parts

        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            root=Path(tmp);parts=build(root)
            plan={'modules':[{'id':'spray','role':'effect_group'},{'id':'body','role':'torso'}]}
            report=inspect_canvas_parts_warnings(parts,evidence_root=root,plan=plan)
            self.assertNotIn('separated_soft_islands',[w['code'] for w in report['warnings']])
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            root=Path(tmp);parts=build(root)
            plan={'modules':[{'id':'spray','role':'fin'},{'id':'body','role':'torso'}]}
            report=inspect_canvas_parts_warnings(parts,evidence_root=root,plan=plan)
            islands=[w for w in report['warnings'] if w['code']=='separated_soft_islands']
            self.assertEqual(len(islands),1)
            self.assertEqual(islands[0]['layer'],'spray')
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            # Backward compatibility: no plan means no role injection, the
            # conservative default still flags scattered soft islands.
            root=Path(tmp);parts=build(root)
            report=inspect_canvas_parts_warnings(parts,evidence_root=root)
            self.assertIn('separated_soft_islands',[w['code'] for w in report['warnings']])

    def test_forged_psd_artist_split_label_never_exempts_muddy_effect(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import prepare_canvas_parts
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
        root_dir=Path(__file__).resolve().parents[2]/'.studio-work'
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            root=Path(tmp)
            original=np.zeros((50,50,4),np.uint8);original[10:40,10:40]=[40,80,110,255]
            source=root/'original.png';Image.fromarray(original).save(source)
            original_hash=hashlib.sha256(source.read_bytes()).hexdigest()
            body=np.zeros_like(original);body[10:40,10:40]=[40,80,110,255]
            flame=np.zeros_like(original);flame[10:40,10:40]=[240,70,0,255]

            def provenance(path,method):
                result=hashlib.sha256(path.read_bytes()).hexdigest()
                return {'operation':'local-direct-split',
                        'local_derivation':{'method':method,'source_sha256':original_hash},
                        'source_asset_sha256':original_hash,'result_asset_sha256':result,
                        'transform':[[1,0,0],[0,1,0]]}

            pieces=[]
            for index,(name,kind,rgba,method) in enumerate([
                    ('body','rigid',body,'psd_artist_layer_split'),
                    ('ring','rigid',flame,'psd_artist_layer_split')]):
                path=root/(name+'.png');Image.fromarray(rgba).save(path)
                pieces.append({'id':name,'module_id':name,'kind':kind,'parent':None,'pivot':[15,15],
                               'draw_order':index,'image':str(path),
                               'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                               'provenance':provenance(path,method)})
            parts=root/'base'
            materialize_canvas_layer_parts({'version':1,'material_mode':'canvas_layers','image_size':[50,50],
               'source_image':str(source),'source_sha256':original_hash,'pieces':pieces},parts,evidence_root=root)
            plan={'modules':[{'id':'body','role':'torso'},{'id':'ring','role':'effect_group'}]}
            _,_,report=prepare_canvas_parts(parts,plan,root/'prepared',evidence_root=root)
            policy=report['material_source_policy']
            self.assertTrue(policy['passed'],policy)
            self.assertEqual(policy['psd_layers'],['body','ring'])
            self.assertEqual(policy['verified_psd_native_layers'],[])
            muddy=[w for w in report['warnings'] if w['code']=='MUDDY_EFFECT_LAYER_DETECTED']
            self.assertEqual([w['layer'] for w in muddy],['ring'])

    def test_same_named_forged_split_and_failed_native_replay_fail_closed(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy
        root_dir=Path(__file__).resolve().parents[2]/'.studio-work'
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            root=Path(tmp)
            layer=root/'ring.png'
            Image.fromarray(np.zeros((8,8,4),np.uint8)).save(layer)
            layer_sha=hashlib.sha256(layer.read_bytes()).hexdigest()
            source_sha='ab'*32
            forged={'operation':'local-direct-split',
                    'local_derivation':{'method':'psd_artist_layer_split','source_sha256':source_sha},
                    'source_asset_sha256':source_sha,'result_asset_sha256':layer_sha,
                    'transform':[[1,0,0],[0,1,0]]}
            fake_native={'operation':'psd-native-layer','psd_layer':{'index':0,'path':'Root / Native'},
                         'source_asset_sha256':source_sha,'result_asset_sha256':layer_sha}
            entries=[{'name':'ring','canvasLayer':{'image':str(layer),'sha256':layer_sha,'provenance':forged}},
                     {'name':'ring','canvasLayer':{'image':str(layer),'sha256':layer_sha,'provenance':fake_native}}]
            original=np.zeros((8,8,4),np.uint8)
            result=check_material_source_policy(entries,source_sha,original=original,evidence_root=root)
            self.assertEqual(result['psd_layers'],['ring'])
            self.assertEqual(result['verified_psd_native_layers'],[])
            self.assertFalse(result['passed'])

class OriginalBodyRecoveryTests(unittest.TestCase):
    def fixture(self):
        original=np.zeros((100,150,4),np.uint8)
        original[10:90,10:100]=[40,70,110,255]
        arm=original.copy();arm[30:60,40:60]=0
        return original,[{'id':'arm','rgba':arm,'role':'arm','draw_order':0,'enabled':True}]

    def test_600px_elbow_is_restored_with_exact_original_material(self):
        from src.pipeline.canvas_layer_cleanup import recover_missing_body_from_original
        original,layers=self.fixture();before=layers[0]['rgba'].copy()
        restored,report,composite=recover_missing_body_from_original(layers,original)
        self.assertEqual(report['recovered_region_count'],1)
        self.assertEqual(report['recovered_pixel_count'],600)
        self.assertEqual(report['recovered_regions'][0]['target_layer'],'arm')
        self.assertEqual(report['missing_original_regions'],[])
        np.testing.assert_array_equal(restored[0]['rgba'][30:60,40:60],original[30:60,40:60])
        np.testing.assert_array_equal(layers[0]['rgba'],before)
        self.assertTrue((composite[original[...,3]==0]==0).all())

    def test_omitted_effect_outskirts_stay_hidden_but_overlap_cannot_erase_elbow(self):
        from src.pipeline.canvas_layer_cleanup import recover_missing_body_from_original
        original,layers=self.fixture();original[30:60,115:140]=[250,110,10,255]
        effect=np.zeros_like(original);effect[30:60,115:140]=original[30:60,115:140]
        effect[30:60,40:60]=[240,80,0,255]
        layers.append({'id':'flame','role':'effect_group','rgba':effect,'draw_order':1,'effect_mode':'omit','enabled':False})
        _,report,composite=recover_missing_body_from_original(layers,original)
        self.assertEqual(report['recovered_pixel_count'],600)
        self.assertEqual(report['ignored_omitted_effect_pixels'],750)
        self.assertEqual(report['missing_original_regions'],[])
        self.assertTrue((composite[30:60,115:140]==0).all())
        np.testing.assert_array_equal(composite[30:60,40:60],original[30:60,40:60])

    def test_explicit_ignore_and_no_legal_parent_never_invent_body_material(self):
        from src.pipeline.canvas_layer_cleanup import recover_missing_body_from_original
        original,layers=self.fixture();ignore=np.zeros(original.shape[:2],bool);ignore[30:60,40:60]=True
        _,report,composite=recover_missing_body_from_original(layers,original,ignore_mask=ignore)
        self.assertEqual(report['recovered_pixel_count'],0);self.assertEqual(composite[40,50,3],0)
        layers[0]['role']='weapon'
        _,report,composite=recover_missing_body_from_original(layers,original)
        self.assertEqual(report['recovered_region_count'],0)
        self.assertEqual(report['unresolved_recovery_regions'][0]['reason'],'no_enabled_body_layer')

    def test_small_gaps_below_200px_are_not_promoted_to_repairs(self):
        from src.pipeline.canvas_layer_cleanup import recover_missing_body_from_original
        original,layers=self.fixture();layers[0]['rgba']=original.copy();layers[0]['rgba'][30:40,40:59]=0
        _,report,_=recover_missing_body_from_original(layers,original)
        self.assertEqual(report['recovered_region_count'],0)

    def test_feather_overlap_preserves_fractional_alpha_without_byte_overflow(self):
        from src.pipeline.canvas_layer_cleanup import recover_missing_body_from_original
        original,layers=self.fixture()
        original[30:60,60]=[40,70,110,180]
        # alpha 180 belongs to core; a non-core translucent edge is feathered.
        original[30:60,60,3]=170;layers[0]['rgba'][30:60,60]=0
        restored,report,_=recover_missing_body_from_original(layers,original)
        self.assertEqual(report['recovered_pixel_count'],600)
        self.assertEqual(int(restored[0]['rgba'][45,60,3]),113)

    def test_interior_omitted_effect_tendril_is_removed_while_body_elbow_is_recovered(self):
        from src.pipeline.canvas_layer_cleanup import recover_missing_body_from_original
        original,layers=self.fixture()
        # Add an extended limb so convex hull encloses y=70..95, x=40..70
        layers[0]['rgba'][80:100,10:90]=[50,60,70,255]
        original[80:100,10:90]=[50,60,70,255]
        # Pure fiery tendril INSIDE body convex hull (must be excluded when flame is omitted)
        layers[0]['rgba'][62:78,40:70]=0
        original[62:78,40:70]=[230,85,15,255]
        # Outer flame pixels outside convex hull to define effect chromatic signature
        original[30:60,115:140]=[235,80,12,255]
        effect=np.zeros_like(original)
        effect[30:60,115:140]=[235,80,12,255]
        effect[62:78,40:70]=[230,85,15,255]
        effect[30:60,40:60]=[240,80,0,255]  # overlaps neutral blue-gray missing elbow!
        layers.append({'id':'flame','role':'effect_group','rgba':effect,'draw_order':1,'effect_mode':'omit','enabled':False})
        _,report,composite=recover_missing_body_from_original(layers,original)
        # Neutral elbow (600px) IS recovered; fiery interior tendril (480px) is NOT recovered!
        self.assertEqual(report['recovered_pixel_count'],600)
        self.assertTrue((composite[62:78,40:70,3]==0).all())
        np.testing.assert_array_equal(composite[30:60,40:60],original[30:60,40:60])


class CanvasQualityDefenseTests(unittest.TestCase):
    def test_duplicate_canvas_silhouette_and_rgb_drift_are_detected(self):
        from src.pipeline.canvas_layer_cleanup import check_original_fidelity, inspect_local_layer_warnings
        orig = np.full((80, 80, 4), [40, 90, 180, 255], np.uint8)
        dup_a = {'id': 'body_a', 'rgba': orig.copy(), 'draw_order': 0, 'kind': 'rigid', 'role': 'torso',
                 'provenance': {'operation': 'split-layers'}}
        dup_b = {'id': 'body_b', 'rgba': orig.copy(), 'draw_order': 1, 'kind': 'rigid', 'role': 'torso',
                 'provenance': {'operation': 'split-layers'}}
        warnings = inspect_local_layer_warnings([dup_a, dup_b], orig)
        self.assertTrue(any(w['code'] == 'duplicate_layer_silhouette' for w in warnings), warnings)

        drifted = np.full((80, 80, 4), [230, 30, 30, 255], np.uint8)
        fid = check_original_fidelity(orig, drifted, layers=[{'rgba': drifted, 'enabled': True}])
        self.assertTrue(fid['drifted'], fid)

        clean_fid = check_original_fidelity(orig, orig.copy(), layers=[{'rgba': orig.copy(), 'enabled': True}])
        self.assertFalse(clean_fid['drifted'], clean_fid)

    def test_studio_traffic_light_blocks_rgb_drift_and_duplicate_silhouette(self):
        from pathlib import Path
        import tempfile
        from src.studio.server import StudioJobManager
        root_dir = Path(__file__).resolve().parents[2] / '.studio-work'
        with tempfile.TemporaryDirectory(dir=root_dir) as tmp:
            mgr = StudioJobManager(Path(tmp))
            base_job = {
                'status': 'canvas_preview',
                'canvas_mode': True,
                'canvas_checks': {'files_complete': True, 'loop_seam': True,
                                  'original_coverage': True, 'rigid_no_stretch': True, 'material_source_valid': True},
                'canvas_diagnostics': {
                    'exposure_stress': {'status': 'pass'},
                    'cleanup': {'recovered_pixel_count': 0, 'recovered_region_count': 0,
                                'material_source_policy': {'passed': True, 'canvas_layers': [], 'canvas_intake_evidence': {}}},
                    'cleanup_warnings': [],
                },
            }
            light, _ = mgr._compute_item_traffic_light({'status': 'done'}, base_job)
            self.assertEqual(light, 'green')
            for code in ('canvas_original_rgb_drift', 'duplicate_layer_silhouette'):
                bad_job = dict(base_job)
                bad_job['canvas_diagnostics'] = {
                    **base_job['canvas_diagnostics'],
                    'cleanup_warnings': [{'code': code}],
                }
                light, msg = mgr._compute_item_traffic_light({'status': 'done'}, bad_job)
                self.assertEqual(light, 'red', (code, msg))

    def test_local_source_without_canvas_receipt_and_legacy_warning(self):
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy
        from src.studio.server import StudioJobManager

        source, result = 'a' * 64, 'b' * 64
        local = {'name': 'head', 'sha256': result, 'provenance': {
            'operation': 'local-direct-split', 'source_asset_sha256': source, 'result_asset_sha256': result,
            'transform': [[1, 0, 0], [0, 1, 0]],
            'local_derivation': {'method': 'edge_refined_seed_mask', 'parent_aligned_sha256': source},
        }}
        accepted = check_material_source_policy([local], source)
        self.assertTrue(accepted['passed'], accepted)
        self.assertEqual(accepted['local_layers'], ['head'])
        for corrupted in ({'sha256': 'c' * 64}, {'provenance': {}}, {'provenance': dict(local['provenance'], source_asset_sha256='c' * 64)}):
            report = check_material_source_policy([dict(local, **corrupted)], source)
            self.assertFalse(report['passed'])
            self.assertEqual(report['invalid_layers'], ['head'])

        diagnostics = {'exposure_stress': {'status': 'pass'},
                       'cleanup_warnings': [{'code': 'unjustified_canvas_bypass'}]}
        job = {'status': 'canvas_preview', 'canvas_mode': True, 'canvas_checks': {'files_complete': True},
               'canvas_diagnostics': diagnostics}
        traffic = StudioJobManager._compute_item_traffic_light
        self.assertEqual(traffic(None, {'status': 'preview_ready'}, job)[0], 'yellow')
        job['canvas_checks']['material_source_valid'] = True
        diagnostics['cleanup'] = {'material_source_policy': accepted}
        self.assertEqual(traffic(None, {'status': 'preview_ready'}, job)[0], 'green')
        diagnostics['cleanup'] = {'material_source_policy': {'passed': False, 'invalid_layers': ['head']}}
        self.assertEqual(traffic(None, {'status': 'preview_ready'}, job)[0], 'red')

    def test_optional_canvas_still_requires_readable_authorized_assets(self):
        from src.pipeline.canvas_layer_cleanup import assess_canvas_readiness

        self.assertEqual(assess_canvas_readiness({'ok': False, 'errorCode': 'PANEL_CLOSED'})['status'], 'panel_unavailable')
        unavailable = {'mediaStates': {'n1': {'state': 'unavailable'}}}
        def handshake(allowed):
            return {'handshake': {'attempts': [{'op': 'open', 'outcome': 'ok' if allowed else 'unauthorized',
                                               'authorizedReadonly': allowed}]}}
        self.assertEqual(assess_canvas_readiness({'ok': True}, unavailable, handshake(False))['status'], 'auth_blocked_stop')
        self.assertEqual(assess_canvas_readiness({'ok': True}, unavailable, handshake(True))['status'], 'stale_node_retry_fresh')
        available = {'mediaStates': {'n1': {'state': 'available'}}}
        self.assertEqual(assess_canvas_readiness({'ok': True}, available, handshake(True))['status'], 'ready')
