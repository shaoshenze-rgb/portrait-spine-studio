import hashlib
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from PIL import Image
from src.gates.preview_diagnostics import (
    _followed_rest_holes, _hole_records, _interior_transparency,
    inspect_dynamic, inspect_exposure_stress,
)
from src.gates.human_preview import general_rig_review_gates
from src.pipeline.local_hidden_backing import fill_opaque_backing, read_hidden_backing_masks


class DynamicChecksTests(unittest.TestCase):
    def test_backing_is_bounded_by_demand_and_opaque_occlusion_and_preserves_rest(self):
        rear = np.zeros((80, 100, 4), np.uint8)
        rear[10:70, 8:48] = (128, 100, 80, 255)
        rear[10:70, 47] = (0, 0, 0, 255)
        front = np.zeros_like(rear)
        front[7:73, 45:80] = (80, 60, 45, 255)
        front[27:30, 60:64, 3] = 128
        demand = np.zeros(rear.shape[:2], dtype=bool)
        demand[22:37, 48:91] = True
        result, patch_mask = fill_opaque_backing(rear, front[..., 3] == 255, demand, 3)
        self.assertTrue(patch_mask[23, 50])
        self.assertFalse(patch_mask[28, 61])
        self.assertFalse(patch_mask[:, 78:].any())
        self.assertFalse(patch_mask[:19].any())
        self.assertGreater(result[patch_mask, 0].min(), 100)
        np.testing.assert_array_equal(result[~patch_mask], rear[~patch_mask])
        np.testing.assert_array_equal(
            np.array(Image.alpha_composite(Image.fromarray(rear), Image.fromarray(front))),
            np.array(Image.alpha_composite(Image.fromarray(result), Image.fromarray(front))),
        )

    def test_filled_flat_backing_passes_but_transparent_gap_or_hard_edge_fails(self):
        baseline = np.zeros((120, 120, 4), np.uint8)
        baseline[10:110, 10:110] = (100, 90, 80, 255)
        generated = np.zeros((120,120), dtype=bool)
        generated[35:80, 53:67] = True
        parts = [{'name':'left', 'moduleId':'left','bbox':[10,10,50,100],'image':'left.png','drawOrder':0},
                 {'name':'right','moduleId':'right','bbox':[60,10,50,100],'image':'right.png','drawOrder':1}]
        modules = [{'id':'left','role':'torso'}, {'id':'right','role':'upper_arm'}]

        class Renderer:
            def __init__(self, value):
                self.frame_value = baseline.copy()
                self.frame_value[generated] = value

            def frame(self, time, gain=1., *, slot_names=None):
                return self.frame_value if time else baseline

        directory = Path(__file__).resolve().parents[2]/'.studio-work'
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            for part in parts:
                Image.new('RGBA',(50,100),(100,90,80,255)).save(Path(tmp)/part['image'])
            with patch('src.pipeline.local_hidden_backing.read_hidden_backing_masks', return_value=[('bone',generated,set())]), \
                 patch('src.pipeline.local_hidden_backing.slot_canvas_motion', return_value=np.eye(3)):
                for color, status, kind in [((100,90,80,255),'pass',None),
                                            ((10,10,10,255),'fail','hard_backing_edge'),
                                            ((0,0,0,0),'fail','transparent_gap')]:
                    with self.subTest(kind=kind):
                        report,_ = inspect_exposure_stress(Renderer(color), tmp, {'parts':parts}, modules,
                                                           [0.,.5], threshold=20, gains=(1.,))
                        self.assertEqual(report['status'],status)
                        regions = [region['kind'] for frame in report['levels']['1.0x']['frames'] for region in frame['regions']]
                        self.assertEqual(set(regions),{kind} if kind else set())

    def test_backing_evidence_rejects_effects_and_changed_visible_art(self):
        directory = Path(__file__).resolve().parents[2]/'.studio-work'
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            root = Path(tmp)

            def save(name, array):
                path = root/(name+'.png')
                Image.fromarray(array).save(path)
                return str(path), hashlib.sha256(path.read_bytes()).hexdigest()

            native = np.zeros((80,100,4),np.uint8); native[8:70,8:53]=(60,80,100,255)
            front = np.zeros_like(native); front[5:74,49:85]=(100,50,80,255)
            demand = np.zeros(native.shape[:2],bool); demand[20:55,56:64]=True
            result, mask = fill_opaque_backing(native, front[...,3] == 255, demand, 3)
            baseline_file, baseline_sha = save('native', native)
            mask_file, mask_sha = save('mask', mask.astype(np.uint8)*255)
            demand_file, demand_sha = save('demand', demand.astype(np.uint8)*255)
            front_path, front_sha = save('front',front)
            result_path, result_sha = save('backed',result)
            provenance = {'operation':'local-direct-split', 'local_derivation': {'hidden_backing': {
                'mask':mask_file, 'sha256':mask_sha, 'demand':demand_file,'demand_sha256':demand_sha,
                'baseline_image':baseline_file,'baseline_layer_sha256':baseline_sha,'margin_px':3}}}
            layer = {'image':result_path, 'sha256':result_sha, 'provenance':provenance}
            parts = {'canvas':[100,80], 'originalSource':baseline_file, 'parts':[
                {'name':'rear','moduleId':'rear','drawOrder':0,'canvasLayer':layer},
                {'name':'front','moduleId':'front','drawOrder':1,'canvasLayer':{'image':front_path,'sha256':front_sha}}]}
            modules = [{'id':'rear','shape':'rigid','role':'torso','bone':'rear'}, {'id':'front','role':'upper_arm'}]
            self.assertEqual(len(read_hidden_backing_masks(root,parts,modules)),1)
            modules[0]['role']='effect_group'
            with self.assertRaisesRegex(ValueError,'effects cannot be filled'):
                read_hidden_backing_masks(root,parts,modules)
            modules[0]['role']='torso'
            result[10,10,0]=70
            layer['image'],layer['sha256']=save('changed',result)
            with self.assertRaisesRegex(ValueError,'mask does not match'):
                read_hidden_backing_masks(root,parts,modules)

    def test_silhouette_motion_is_not_an_internal_hole(self):
        class Renderer:
            build_report={'moduleContract':{'modules':[]}}
            def pose(self,t):pass
        base=np.zeros((96,96,4),np.uint8);base[16:80,16:80]=255
        moved=np.zeros_like(base);moved[16:80,24:88]=255
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            report=inspect_dynamic(Renderer(),{0.:base,.5:moved},base,tmp)
            self.assertEqual(report['new_gap']['area_px'],0)
            hole=base.copy();hole[36:60,36:60]=0
            report=inspect_dynamic(Renderer(),{0.:base,.5:hole},base,tmp)
            self.assertGreater(report['new_gap']['area_px'],0)
            self.assertEqual(report['new_gap']['time'],.5)

    def test_comoving_rigid_hole_is_exempt_but_a_tear_between_its_layers_is_not(self):
        top = np.zeros((176, 200, 4), np.uint8)
        top[30:78, 32:168] = 255
        top[58:78, 74:126] = 0
        bottom = np.zeros_like(top)
        bottom[78:146, 32:168] = 255
        bottom[78:111, 74:126] = 0
        # Rigid side rails keep a real tear enclosed when the top moves alone.
        rails = np.zeros_like(top)
        rails[34:142, 32:48] = 255
        rails[34:142, 152:168] = 255

        class Renderer:
            origin_x = origin_y = 0
            _canvas_sx = _canvas_sy = 1

            def __init__(self, tear):
                self.tear = tear
                self.shifts = {}
                self.layers = {'top': top, 'bottom': bottom, 'rails': rails}
                modules = [{'id': n, 'bone': n, 'shape': 'rigid'} for n in self.layers]
                self.build_report = {'moduleContract': {'modules': modules}}
                self.sk = SimpleNamespace(
                    slots=[{'name': n, 'bone': n, 'attachment': n} for n in self.layers],
                    attachments={n: {n: {'type': 'region'}} for n in self.layers},
                    by_name={n: SimpleNamespace(matrix=lambda name=n: self.matrix(name)) for n in self.layers},
                )

            def matrix(self, name):
                return np.array([[1, 0, 0], [0, 1, self.shifts[name]]], dtype=float)

            def pose(self, time, gain=1.):
                self.shifts = {n: int(20 * bool(time) * (n == 'top' or not self.tear))
                               for n in self.layers}

            def frame(self, time, *, slot_names=None):
                self.pose(time)
                result = np.zeros_like(top)
                for name in self.layers if slot_names is None else slot_names:
                    shift = self.shifts[name]
                    result |= np.roll(self.layers[name], -shift, axis=0)
                return result

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            for tear in (False, True):
                with self.subTest(tear=tear):
                    renderer = Renderer(tear)
                    frames = {t: renderer.frame(t) for t in (0., .5)}
                    report = inspect_dynamic(renderer, frames, frames[0.], tmp)
                    diagnostics = {'dynamic_checks': report, 'cleanup': {}}
                    gap = general_rig_review_gates(diagnostics, grip_failures=[])['no_gaps']
                    if tear:
                        self.assertGreater(report['new_gap']['area_px'], 0)
                        self.assertIs(gap, False)
                    else:
                        self.assertEqual(report['new_gap']['area_px'], 0)
                        self.assertIsNone(gap)

    def test_exterior_air_can_be_enclosed_but_a_crack_into_solid_art_remains(self):
        class Renderer:
            build_report = {'moduleContract': {'modules': []}}

            def pose(self, time):
                pass

        base = np.zeros((176, 200, 4), np.uint8)
        base[20:156, 20:180] = 255
        base[20:96, 80:120] = 0
        enclosed = base.copy()
        enclosed[20:38, 80:120] = 255
        torn = enclosed.copy()
        torn[50:82, 120:147] = 0
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            report = inspect_dynamic(Renderer(), {0.: base, .5: enclosed}, base, tmp)
            self.assertEqual(report['new_gap']['area_px'], 0)
            report = inspect_dynamic(Renderer(), {0.: base, .5: torn}, base, tmp)
            self.assertGreater(report['new_gap']['area_px'], 0)
            self.assertIs(general_rig_review_gates(
                {'dynamic_checks': report, 'cleanup': {}}, grip_failures=[])['no_gaps'], False)

    def test_preexisting_enclosed_hole_that_moves_is_not_a_new_gap(self):
        class Renderer:
            build_report = {'moduleContract': {'modules': []}}

            def pose(self, time):
                pass

        base = np.zeros((176, 200, 4), np.uint8)
        base[20:156, 20:180] = 255
        base[60:110, 80:120] = 0  # authored enclosed slit inside the solid art
        moved = np.zeros_like(base)
        moved[20:156, 34:194] = 255
        moved[60:110, 94:134] = 0  # same slit, carried with the texture
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            report = inspect_dynamic(Renderer(), {0.: base, .5: moved}, base, tmp)
            self.assertEqual(report['new_gap']['area_px'], 0)
            self.assertIs(general_rig_review_gates(
                {'dynamic_checks': report, 'cleanup': {}}, grip_failures=[])['no_gaps'], None)

    def test_new_tear_into_solid_art_is_still_reported_beside_followed_holes(self):
        class Renderer:
            build_report = {'moduleContract': {'modules': []}}

            def pose(self, time):
                pass

        base = np.zeros((176, 200, 4), np.uint8)
        base[20:156, 20:180] = 255
        base[60:110, 80:120] = 0  # authored enclosed slit inside the solid art
        torn = np.zeros_like(base)
        torn[20:156, 34:194] = 255
        torn[60:110, 94:134] = 0  # same slit, carried with the texture
        torn[120:150, 60:90] = 0   # plus a brand-new tear ripped into solid art
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            report = inspect_dynamic(Renderer(), {0.: base, .5: torn}, base, tmp)
            self.assertGreater(report['new_gap']['area_px'], 0)
            self.assertIs(general_rig_review_gates(
                {'dynamic_checks': report, 'cleanup': {}}, grip_failures=[])['no_gaps'], False)

    def test_scans_both_soft_and_local_rigid_edges_without_role_or_coordinates(self):
        class Renderer:
            build_report={'moduleContract':{'modules':[]}}
            def pose(self,time): pass
        base=np.zeros((180,180,4),np.uint8)
        moved=base.copy()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            root=Path(tmp)
            parts=[]
            for index,(name,kind,local,x,y,color) in enumerate([
                ('silk','soft',False,12,15,(210,70,30,255)),('shoe','rigid',False,42,15,(30,56,150,255)),
                ('inner','rigid',True,92,105,(70,200,50,255)),('outer','rigid',True,122,105,(200,66,56,255)),
                ('hidden','soft',True,42,15,(46,225,8,255))]):
                image=np.full((36,30,4),color,np.uint8)
                Image.fromarray(image).save(root/(name+'.png'))
                parts.append({'name':name,'kind':kind,'enabled':name!='hidden','drawOrder':index,'bbox':[x,y,30,36],
                    'image':name+'.png','canvasLayer':{'provenance':{'local_derivation':{}} if local else {}}})
                if name!='hidden':
                    base[y:y+36,x:x+30]=image
                    offset=4 if name in ('silk','inner') else 0
                    moved[y:y+36,x-offset:x+30-offset]=image
            report=inspect_dynamic(Renderer(),{0.:base,.5:moved,1.:base},base,root,parts_dir=root,material={'parts':parts})
            by_pair={tuple(row['pair']):row for row in report['material_seams']}
            self.assertEqual(by_pair['silk','shoe']['basis'],['soft_layer'])
            self.assertEqual(by_pair['inner','outer']['basis'],['local_split'])
            self.assertTrue(all(row['time']==.5 for row in by_pair.values()))
            self.assertTrue(all(row['bbox'][0] < row['bbox'][2] < 180 for row in by_pair.values()))
            self.assertTrue((root/'seam-worst-crops.jpg').is_file())

    def test_stress_flags_an_open_contact_notch_at_150_percent(self):
        base=np.zeros((110,110,4),np.uint8);base[12:100,12:98]=255
        sheared=base.copy();sheared[12:64,49:58]=0
        calls=[]
        class Renderer:
            def frame(self,time,gain=1.,*,slot_names=None):
                calls.append((gain,slot_names))
                return sheared if time and gain>1 else base
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.studio-work') as tmp:
            directory=Path(tmp)
            items=[]
            for order,(name,role,x) in enumerate([('fabric','cape',12),('leg','lower_leg',55),('staff','weapon',75)]):
                Image.fromarray(np.full((88,43,4),255,np.uint8)).save(directory/(name+'.png'))
                items.append({'name':name,'moduleId':name,'bbox':[x,12,43,88],'image':name+'.png',
                              'enabled':True,'drawOrder':order,'kind':'soft' if name=='fabric' else 'rigid'})
            report,worst=inspect_exposure_stress(Renderer(),directory,{'parts':items},
                [{'id':'fabric','role':'cape'},{'id':'leg','role':'lower_leg'},{'id':'staff','role':'weapon'}],[0.,.5],threshold=120)
        self.assertEqual(report['levels']['1.0x']['peak_exposure_px'],0)
        self.assertGreater(report['levels']['1.5x']['largest_region_px'],120)
        self.assertEqual(report['warnings'][0]['code'],'max_slider_exposure')
        self.assertEqual(set(worst[0]['layers']),{'fabric','leg'})
        self.assertTrue(all('staff' not in names for _,names in calls))

    def test_stress_ignores_pure_outer_silhouette_translation_while_catching_notch(self):
        base = np.zeros((160, 160, 4), np.uint8)
        base[20:140, 20:110] = 255
        # Entire solid body translates 20px right: zero cracks, zero internal gaps!
        shifted = np.zeros_like(base)
        shifted[20:140, 40:130] = 255
        class Renderer:
            def frame(self, time, gain=1., *, slot_names=None):
                return shifted if time else base
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.studio-work') as tmp:
            directory = Path(tmp)
            items = []
            for order, (name, role, x) in enumerate([('thigh', 'upper_leg', 20), ('shin', 'lower_leg', 65)]):
                Image.fromarray(np.full((120, 45, 4), 255, np.uint8)).save(directory / (name + '.png'))
                items.append({'name': name, 'moduleId': name, 'bbox': [x, 20, 45, 120], 'image': name + '.png',
                              'enabled': True, 'drawOrder': order, 'kind': 'rigid'})
            report, _worst = inspect_exposure_stress(
                Renderer(), directory, {'parts': items},
                [{'id': 'thigh', 'role': 'upper_leg'}, {'id': 'shin', 'role': 'lower_leg'}],
                [0., .5], threshold=120,
            )
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['levels']['1.0x']['peak_exposure_px'], 0)
        self.assertEqual(report['levels']['1.5x']['peak_exposure_px'], 0)

    def test_stress_ignores_a_preexisting_transparent_hole_that_moves_with_the_texture(self):
        base = np.zeros((160, 160, 4), np.uint8)
        base[20:140, 20:120] = 255
        base[68:88, 68:88] = 0
        shifted = np.zeros_like(base)
        shifted[20:140, 28:128] = 255
        shifted[68:88, 76:96] = 0

        class Renderer:
            def frame(self, time, gain=1., *, slot_names=None):
                return shifted if time else base

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.studio-work') as tmp:
            directory = Path(tmp)
            items = []
            for order, (name, x) in enumerate([('upper', 20), ('lower', 80)]):
                Image.fromarray(np.full((120, 40, 4), 255, np.uint8)).save(directory / (name + '.png'))
                items.append({'name': name, 'moduleId': name, 'bbox': [x, 20, 40, 120], 'image': name + '.png',
                              'enabled': True, 'drawOrder': order, 'kind': 'rigid'})
            report, _worst = inspect_exposure_stress(
                Renderer(), directory, {'parts': items},
                [{'id': 'upper', 'role': 'upper_leg'}, {'id': 'lower', 'role': 'lower_leg'}],
                [0., .5], threshold=1,
            )
        self.assertEqual(report['status'], 'pass')
        self.assertEqual(report['levels']['1.0x']['peak_exposure_px'], 0)
        self.assertEqual(report['levels']['1.5x']['peak_exposure_px'], 0)

    def test_stress_still_flags_a_new_crack_near_a_preexisting_hole(self):
        base = np.zeros((160, 160, 4), np.uint8)
        base[20:140, 20:120] = 255
        base[68:88, 68:88] = 0
        cracked = base.copy()
        cracked[58:78, 76:96] = 0

        class Renderer:
            def frame(self, time, gain=1., *, slot_names=None):
                return cracked if time else base

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.studio-work') as tmp:
            directory = Path(tmp)
            items = []
            for order, (name, x) in enumerate([('upper', 20), ('lower', 80)]):
                Image.fromarray(np.full((120, 40, 4), 255, np.uint8)).save(directory / (name + '.png'))
                items.append({'name': name, 'moduleId': name, 'bbox': [x, 20, 40, 120], 'image': name + '.png',
                              'enabled': True, 'drawOrder': order, 'kind': 'rigid'})
            report, _worst = inspect_exposure_stress(
                Renderer(), directory, {'parts': items},
                [{'id': 'upper', 'role': 'upper_leg'}, {'id': 'lower', 'role': 'lower_leg'}],
                [0., .5], threshold=1,
            )
        self.assertEqual(report['status'], 'fail')
        self.assertGreater(report['levels']['1.0x']['largest_region_px'], 1)

    def test_rotated_original_hole_does_not_exempt_an_adjacent_tear(self):
        original = np.full((150, 160), 255, np.uint8)
        original[50:62, 41:101] = 0
        original[86:98, 41:101] = 0
        moved = np.asarray(Image.fromarray(original).rotate(9, fillcolor=255)).copy()
        moved[56:76, 82:102] = 0
        records = _hole_records(*_interior_transparency(original))
        holes, labels = _interior_transparency(moved)
        matched = _followed_rest_holes(records, holes, labels, max_shift=40)
        self.assertGreater(int(matched[75:].sum()), 650)
        self.assertGreater(int((holes & ~matched)[57:76, 82:102].sum()), 300)

    def test_stress_anchor_registration_ignores_translated_original_hole_but_catches_real_crack(self):
        from types import SimpleNamespace

        # 200x200 solid body with an ORIGINAL 24x24 artwork hole inside the torso [70:94, 70:94].
        base = np.zeros((200, 200, 4), np.uint8)
        base[30:170, 30:150] = 255
        base[70:94, 70:94] = 0

        # At t=0.5, the entire anchor bone translates rigidly (+16px right, +10px down).
        shifted = np.zeros_like(base)
        shifted[40:180, 46:166] = 255
        shifted[80:104, 86:110] = 0

        # Same translation PLUS a genuine 22x22 newly torn crack between torso and arm!
        cracked = shifted.copy()
        cracked[110:132, 118:140] = 0

        class AnchorRenderer:
            def __init__(self, frame_t):
                self._frame_t = frame_t
                self.origin_x = 100.0
                self.origin_y = 100.0
                self._canvas_sx = 1.0
                self._canvas_sy = 1.0
                self._bone = SimpleNamespace(a=1.0, b=0.0, c=0.0, d=1.0, worldX=0.0, worldY=0.0)
                self.sk = SimpleNamespace(by_name={'module_torso': self._bone})

            def pose(self, time, gain=1.0):
                if time > 0:
                    # Spine Y is up, canvas Y is down: +10px down => worldY = -10
                    self._bone.worldX = 16.0
                    self._bone.worldY = -10.0
                else:
                    self._bone.worldX = 0.0
                    self._bone.worldY = 0.0

            def frame(self, time, gain=1.0, *, slot_names=None):
                self.pose(time, gain=gain)
                return self._frame_t if time > 0 else base

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.studio-work') as tmp:
            directory = Path(tmp)
            items = []
            for order, (name, role, x, w) in enumerate([('torso', 'torso', 30, 80), ('arm', 'arm', 110, 40)]):
                arr = np.full((140, w, 4), 255, np.uint8)
                Image.fromarray(arr).save(directory / (name + '.png'))
                items.append({
                    'name': name, 'moduleId': name, 'bbox': [x, 30, w, 140], 'image': name + '.png',
                    'enabled': True, 'drawOrder': order, 'kind': 'rigid',
                })
            modules = [
                {'id': 'torso', 'role': 'torso', 'parent': None, 'bone': 'module_torso'},
                {'id': 'arm', 'role': 'arm', 'parent': 'torso', 'bone': 'module_arm'},
            ]
            # 1) Pure rigid body translation of an original artwork hole MUST pass with 0 exposure!
            clean_rep, _ = inspect_exposure_stress(
                AnchorRenderer(shifted), directory, {'parts': items}, modules, [0., .5], threshold=120
            )
            self.assertTrue(clean_rep['anchor_registered'])
            self.assertEqual(clean_rep['status'], 'pass')
            self.assertEqual(clean_rep['levels']['1.5x']['largest_region_px'], 0)

            # 2) Real newly torn crack during the SAME rigid translation MUST STILL FAIL!
            bad_rep, _ = inspect_exposure_stress(
                AnchorRenderer(cracked), directory, {'parts': items}, modules, [0., .5], threshold=120
            )
            self.assertEqual(bad_rep['status'], 'fail')
            self.assertGreater(bad_rep['levels']['1.5x']['largest_region_px'], 300)

    def test_stress_filters_one_sided_vacated_air_while_catching_two_sided_seam_notch(self):
        from types import SimpleNamespace

        # Two overlapping soft strips at x=50..110 (left strip x=50..85, right strip x=75..110)
        # with a solid body bar at y=20..40 above them.
        h, w = 160, 180
        base_a = np.zeros((h, w, 4), np.uint8)
        base_b = np.zeros((h, w, 4), np.uint8)
        base_a[20:130, 50:85] = 255
        base_b[20:130, 75:110] = 255

        # Case 1 (one-sided vacated air): BOTH strips sway right (+24px and +50px),
        # leaving vacated exterior air on the left that ONLY strip_a borders (strip_b is far away!).
        sway_a = np.zeros_like(base_a); sway_a[20:130, 74:109] = 255
        sway_b = np.zeros_like(base_b); sway_b[20:130, 125:160] = 255
        sway_a[20:42, 40:130] = 255  # top bridge so closed_pose could bridge exterior wedge

        # Case 2 (real two-sided tear): strip_a stays left [50:74], strip_b moves right [94:129]
        # creating an open notch x=74..94 bordered on BOTH sides by strip_a and strip_b!
        tear_a = np.zeros_like(base_a); tear_a[20:130, 50:74] = 255
        tear_b = np.zeros_like(base_b); tear_b[20:130, 94:129] = 255

        class TwoLayerRenderer:
            def __init__(self, pa, pb):
                self.pa, self.pb = pa, pb
                self.origin_x, self.origin_y = w / 2.0, h / 2.0
                self._canvas_sx, self._canvas_sy = 1.0, 1.0
                self._bone = SimpleNamespace(a=1.0, b=0.0, c=0.0, d=1.0, worldX=0.0, worldY=0.0)
                self.sk = SimpleNamespace(by_name={'root': self._bone})

            def pose(self, time, gain=1.0):
                pass

            def frame(self, time, gain=1.0, *, slot_names=None):
                slots = set(slot_names) if slot_names is not None else {'strip_a', 'strip_b'}
                out = np.zeros((h, w, 4), np.uint8)
                src_a = base_a if time == 0 else self.pa
                src_b = base_b if time == 0 else self.pb
                if 'strip_a' in slots:
                    out = np.maximum(out, src_a)
                if 'strip_b' in slots:
                    out = np.maximum(out, src_b)
                return out

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.studio-work') as tmp:
            directory = Path(tmp)
            items = []
            for order, (name, x) in enumerate([('strip_a', 50), ('strip_b', 75)]):
                Image.fromarray(np.full((110, 35, 4), 255, np.uint8)).save(directory / (name + '.png'))
                items.append({
                    'name': name, 'moduleId': name, 'bbox': [x, 20, 35, 110], 'image': name + '.png',
                    'enabled': True, 'drawOrder': order, 'kind': 'soft',
                })
            modules = [
                {'id': 'strip_a', 'role': 'cloth', 'parent': None, 'bone': 'root'},
                {'id': 'strip_b', 'role': 'cloth', 'parent': 'strip_a', 'bone': 'root'},
            ]
            # 1) One-sided vacated exterior air MUST NOT fail!
            sway_rep, _ = inspect_exposure_stress(
                TwoLayerRenderer(sway_a, sway_b), directory, {'parts': items}, modules, [0., .5], threshold=120
            )
            self.assertEqual(sway_rep['status'], 'pass')

            # 2) Real two-sided tear between strip_a and strip_b MUST FAIL!
            tear_rep, _ = inspect_exposure_stress(
                TwoLayerRenderer(tear_a, tear_b), directory, {'parts': items}, modules, [0., .5], threshold=120
            )
            self.assertEqual(tear_rep['status'], 'fail')
            self.assertGreater(tear_rep['levels']['1.5x']['largest_region_px'], 120)

    def test_stress_flags_a_small_expansion_of_a_preexisting_hole(self):
        base = np.zeros((1000, 1000, 4), np.uint8)
        base[100:900, 100:800] = 255
        base[400:500, 400:500] = 0
        expanded = base.copy()
        expanded[398:500, 420:520] = 0

        class Renderer:
            def frame(self, time, gain=1., *, slot_names=None):
                return expanded if time else base

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.studio-work') as tmp:
            directory = Path(tmp)
            items = []
            for order, (name, x) in enumerate([('upper', 100), ('lower', 500)]):
                Image.fromarray(np.full((800, 400, 4), 255, np.uint8)).save(directory / (name + '.png'))
                items.append({'name': name, 'moduleId': name, 'bbox': [x, 100, 400, 800], 'image': name + '.png',
                              'enabled': True, 'drawOrder': order, 'kind': 'rigid'})
            report, _worst = inspect_exposure_stress(
                Renderer(), directory, {'parts': items},
                [{'id': 'upper', 'role': 'upper_leg'}, {'id': 'lower', 'role': 'lower_leg'}],
                [0., .5], threshold=120,
            )
        self.assertEqual(report['status'], 'fail')
        self.assertGreater(report['levels']['1.0x']['largest_region_px'], 120)

    def test_anchor_unwarper_prefers_body_over_leading_floating_prop_or_vfx(self):
        from types import SimpleNamespace
        from src.gates.preview_diagnostics import _build_anchor_unwarper

        def fake_bone(wx=0.0, wy=0.0):
            return SimpleNamespace(a=1.0, b=0.0, c=0.0, d=1.0, worldX=wx, worldY=wy)

        sk = SimpleNamespace(by_name={
            "module_orb": fake_bone(10.0, 20.0),
            "module_vortex": fake_bone(-15.0, 30.0),
            "module_foot": fake_bone(0.0, 0.0),
            "module_torso": fake_bone(0.0, 5.0),
        })
        ren = SimpleNamespace(
            sk=sk,
            pose=lambda _t, gain=1.0: None,
            origin_x=100.0, origin_y=100.0,
            _canvas_sx=1.0, _canvas_sy=1.0,
        )
        modules = [
            {"id": "orb", "role": "prop", "parent": None, "bone": "module_orb"},
            {"id": "vortex", "role": "effect_group", "parent": None, "bone": "module_vortex"},
            {"id": "foot", "role": "foot", "parent": None, "bone": "module_foot"},
            {"id": "torso", "role": "torso", "parent": None, "bone": "module_torso"},
        ]
        anchor_bone, _ = _build_anchor_unwarper(ren, modules)
        self.assertEqual(anchor_bone, "module_torso")
