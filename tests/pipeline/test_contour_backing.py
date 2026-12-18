"""Resolution-adaptive local backing limit."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
from src.pipeline.contour_backing import (_enclosed_hole_pixels, local_backing_limit_px,
                                          measure_motion_exposure, prepare_contour_backing,
                                          MAX_LOCAL_WIDTH_PX, MAX_LOCAL_WIDTH_CAP_PX)

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seam_manifest(root, size):
    """Body rear sheet with a 1px gap; head front band overlapping the gap."""
    width, height = size
    scale = width / 64
    def box(rect):
        return [int(round(v * scale)) for v in rect]
    source = root / f'source-{width}.png'
    Image.new('RGBA', (width, height), (30, 40, 50, 255)).save(source)
    manifest = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                'source_sha256': sha(source), 'image_size': list(size), 'pieces': []}
    body_rect, head_rect = box((6, 6, 30, 58)), box((24, 6, 58, 58))
    seam_x = int(round(24 * scale))
    pieces = [
        ('body', body_rect, (23, 61, 109, 255), 'rigid', 0),
        ('head', head_rect, (150, 100, 90, 255), 'rigid', 1),
    ]
    for name, rect, color, kind, order in pieces:
        x0, y0, x1, y1 = rect
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[y0:y1, x0:x1] = color
        if name == 'body':
            # Antialias seam inside the front overlap zone: donors left of
            # the seam, exposed targets at the seam columns. Real normalised
            # seams keep semiopaque antialias pixels — solid-alpha
            # normalisation only sweeps isolated semitransparent pixels and
            # never produces a hard-zero cut through continuous material,
            # so the seam here is modelled with its true AA gradient.
            rgba[y0:y1, seam_x - 2:seam_x] = (23, 61, 109, 64)
        path = root / f'{name}-{width}.png'
        Image.fromarray(rgba).save(path)
        manifest['pieces'].append({'id': name, 'module_id': name, 'kind': kind,
            'parent': None if order == 0 else 'body', 'pivot': [x0 + 10, y0 + 10],
            'draw_order': order, 'image': str(path), 'sha256': sha(path),
            'provenance': {'operation': 'local-direct-split',
                'local_derivation': {'method': 'test_fixture', 'source_sha256': sha(source)},
                'source_asset_sha256': sha(source), 'result_asset_sha256': sha(path),
                'transform': [[1, 0, 0], [0, 1, 0]]}})
    return manifest


class AdaptiveBackingLimitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='adaptive-backing-test-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def materialize(self, size, tag):
        manifest = seam_manifest(self.root, size)
        parts = self.root / f'parts-{tag}'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        return parts

    def test_limit_scales_with_resolution_and_stays_capped(self):
        self.assertEqual(local_backing_limit_px((64, 64)), MAX_LOCAL_WIDTH_PX)
        self.assertEqual(local_backing_limit_px((1333, 1333)), MAX_LOCAL_WIDTH_PX)
        self.assertEqual(local_backing_limit_px((2000, 2000)), 24)
        self.assertEqual(local_backing_limit_px((2667, 2667)), MAX_LOCAL_WIDTH_CAP_PX)
        self.assertEqual(local_backing_limit_px((8192, 8192)), MAX_LOCAL_WIDTH_CAP_PX)

    def test_small_canvas_keeps_hard_16px_bound(self):
        parts = self.materialize((64, 64), 'small')
        # 64px canvas -> local hint 16. Width 17 is a yellow displacement
        # note, not a hole, so it must not enter needs_review.
        report_dir = self.root / 'small-16'
        _, report = prepare_contour_backing(parts, {'head': 15.0, 'body': 0.0}, report_dir,
                                            evidence_root=self.root)
        self.assertEqual(report['limit_px'], MAX_LOCAL_WIDTH_PX)
        self.assertEqual(report['needs_review'], [])
        self.assertEqual(len(report['displacement_warnings']), 1)
        self.assertEqual(report['displacement_warnings'][0]['required_width_px'], 17)
        self.assertFalse(report['patches'])

    def test_large_canvas_extends_backing_within_32px(self):
        parts = self.materialize((4096, 4096), 'large')
        _, report = prepare_contour_backing(parts, {'head': 22.0, 'body': 0.0},
                                            self.root / 'large-24', evidence_root=self.root)
        self.assertEqual(report['limit_px'], MAX_LOCAL_WIDTH_CAP_PX)
        self.assertFalse(report['needs_review'])
        self.assertTrue(report['patches'])
        self.assertEqual(report['material_delta']['maxRGBA'], 0)
        # width 35 > cap must still be rejected on the same 4K canvas.
        _, wide = prepare_contour_backing(parts, {'head': 33.0, 'body': 0.0},
                                          self.root / 'large-35', evidence_root=self.root)
        self.assertEqual(wide['needs_review'], [])
        self.assertEqual(wide['displacement_warnings'][0]['required_width_px'], 35)

    def test_moving_rear_is_not_grown(self):
        parts = self.materialize((64, 64), 'mover')
        _, report = prepare_contour_backing(parts, {'body': 40.0, 'head': 0.0},
                                            self.root / 'mover', evidence_root=self.root)
        self.assertFalse(report['patches'])
        self.assertEqual(report['needs_review'], [])
        self.assertEqual(report['displacement_warnings'][0]['reason'],
                         'moving_piece_is_not_the_backing_target')
        self.assertEqual(report['displacement_warnings'][0]['front'], 'body')
        self.assertEqual(report['displacement_warnings'][0]['rear'], 'head')


class MotionExposureTests(unittest.TestCase):
    def test_fast_hole_counter_matches_the_canonical_predicate(self):
        from src.gates.audit import count_enclosed_holes
        rng = np.random.default_rng(7)
        for _ in range(5):
            alpha = np.where(rng.random((96, 80)) < .55, 0, 255).astype(np.uint8)
            frame = np.zeros((96, 80, 4), np.uint8)
            frame[..., 3] = alpha
            rest = np.where(rng.random((96, 80)) < .8, 255, 0).astype(np.uint8)
            self.assertEqual(_enclosed_hole_pixels(frame, rest), count_enclosed_holes(frame, rest))

    def test_enclosed_hole_fails_and_covered_swing_passes(self):
        solid = np.zeros((8, 8, 4), np.uint8)
        solid[..., 3] = 255
        torn = solid.copy()
        torn[3:5, 3:5, 3] = 0

        class Whole:
            def frame(self, _time):
                return solid

        class Torn:
            def frame(self, time):
                return torn if time else solid

        self.assertTrue(measure_motion_exposure(Whole(), 1, 1)['passed'])
        exposed = measure_motion_exposure(Torn(), 1, 1)
        self.assertFalse(exposed['passed'])
        self.assertGreater(exposed['enclosed_holes_max'], 0)




class FlushContinuousSeamBackingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='flush-backing-test-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def materialize(self, rear_rgb=(120, 32, 28), front_rgb=(124, 35, 30), tag='continuous'):
        size = (180, 120)
        width, height = size
        source = self.root / f'source-{tag}.png'
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[:, :] = [0, 0, 0, 0]
        rgba[:, 10:90] = [*rear_rgb, 255]
        rgba[:, 90:170] = [*front_rgb, 255]
        Image.fromarray(rgba).save(source)
        manifest = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                    'source_sha256': sha(source), 'image_size': list(size), 'pieces': []}
        rear = np.zeros((height, width, 4), np.uint8)
        rear[:, 10:90] = [*rear_rgb, 255]
        front = np.zeros((height, width, 4), np.uint8)
        front[:, 90:170] = [*front_rgb, 255]
        rows = [
            ('body_core', rear, 'rigid', 0, None),
            ('hair_mass', front, 'soft', 1, 'body_core'),
        ]
        for name, arr, kind, order, parent in rows:
            path = self.root / f'{name}-{tag}.png'
            Image.fromarray(arr).save(path)
            manifest['pieces'].append({'id': name, 'module_id': name, 'kind': kind,
                'parent': parent, 'pivot': [90, 60], 'draw_order': order,
                'image': str(path), 'sha256': sha(path),
                'provenance': {'operation': 'local-direct-split',
                    'local_derivation': {'method': 'test_fixture', 'source_sha256': sha(source)},
                    'source_asset_sha256': sha(source), 'result_asset_sha256': sha(path),
                    'transform': [[1, 0, 0], [0, 1, 0]]}})
        parts = self.root / f'parts-{tag}'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        return parts

    def test_continuous_flush_seam_generates_hidden_backing_without_rest_delta(self):
        parts = self.materialize()
        revised, report = prepare_contour_backing(
            parts, {'hair_mass': 18.0, 'body_core': 0.0}, self.root / 'contoured',
            evidence_root=self.root)
        flush = [row for row in report['patches'] if row.get('backing_kind') == 'flush_continuous_seam']
        self.assertTrue(flush, report)
        self.assertEqual(flush[0]['front'], 'hair_mass')
        self.assertEqual(flush[0]['rear'], 'body_core')
        self.assertLess(flush[0]['continuity']['median_delta'], 42.0)
        self.assertEqual(report['material_delta']['maxRGBA'], 0)
        material = json.loads((revised / 'parts.json').read_text())
        body = next(row for row in material['parts'] if row['name'] == 'body_core')
        img = np.asarray(Image.open(body['canvasLayer']['image']).convert('RGBA'))
        self.assertGreater(int(((img[..., 3] > 0) & (np.indices(img.shape[:2])[1] >= 90)).sum()), 0)

    def test_discontinuous_object_boundary_never_generates_flush_backing(self):
        parts = self.materialize(rear_rgb=(20, 30, 120), front_rgb=(210, 200, 190), tag='discrete')
        _, report = prepare_contour_backing(
            parts, {'hair_mass': 18.0, 'body_core': 0.0}, self.root / 'contoured-discrete',
            evidence_root=self.root)
        self.assertFalse([row for row in report['patches'] if row.get('backing_kind') == 'flush_continuous_seam'])


if __name__ == '__main__':
    unittest.main()


class InpaintNarrowBandFillTests(unittest.TestCase):
    """Narrow-band membrane smoothing over nearest-donor backing fills."""

    def fixture(self):
        """64x64 region: opaque donor mass x in [0,20), transparent elsewhere.

        The donor mass carries a hard vertical stripe at x == 14 so a naive
        nearest-donor fill stretches the stripe across the whole band.
        """
        from src.pipeline.contour_backing import inpaint_narrow_band_fill

        def fill_fn(region, patch, donor_fill, width):
            donors = region[..., 3] >= 240
            out, _ = inpaint_narrow_band_fill(region, patch, donor_fill, width,
                                              donor_mask=donors)
            return out

        region = np.zeros((64, 64, 4), np.uint8)
        region[:, :20, 0] = 120
        region[:, :20, 1] = 120
        region[:, :20, 2] = 120
        region[24:30, 19, :3] = (240, 40, 40)  # red run on the seam edge column
        region[:, :20, 3] = 255
        patch = np.zeros((64, 64), bool)
        patch[:, 20:36] = True  # 16px wide backing band
        return fill_fn, region, patch

    def make_hard_fill(self, region, patch):
        """Reference: pure nearest-donor fill without smoothing."""
        from scipy.ndimage import distance_transform_edt
        donors = region[..., 3] >= 240
        _, indices = distance_transform_edt(~donors, return_indices=True)
        py, px = np.nonzero(patch)
        fill = region[indices[0][py, px], indices[1][py, px]].copy()
        hard = np.zeros_like(region)
        hard[patch] = fill
        return hard

    def test_deep_band_gradient_is_attenuated_versus_hard_fill(self):
        smooth_fn, region, patch = self.fixture()
        hard = self.make_hard_fill(region, patch)
        donor_fill = hard.copy()
        # The hard fill stretches the red seam-edge run across the whole band:
        # confirm the artifact exists in the reference before testing removal.
        self.assertGreater(int(hard[27, 33, 0]), 200)
        smooth = smooth_fn(region, patch, donor_fill, width=16)
        # Deep band: vertical gradient inside the band (the stripe borders).
        deep = np.s_[20:40, 28:34]
        def grad_energy(img):
            rgb = img[..., :3].astype(np.float32)
            gy = np.abs(np.diff(rgb, axis=0))
            return float(gy[deep[0], :].mean()) if False else float(np.abs(
                np.diff(rgb[deep], axis=0)).mean())
        self.assertLess(grad_energy(smooth), grad_energy(hard) * 0.7)
        # The red streak must not reach the deep end of the band at full strength.
        self.assertLess(int(smooth[27, 33, 0]), int(hard[27, 33, 0]) - 40)

    def test_edge_pixels_keep_donor_bytes(self):
        smooth_fn, region, patch = self.fixture()
        hard = self.make_hard_fill(region, patch)
        smooth = smooth_fn(region, patch, hard.copy(), width=16)
        # Columns 20-21 are within 2px of the donor mass: byte-identical continuation.
        np.testing.assert_array_equal(smooth[:, 20:22], hard[:, 20:22])

    def test_alpha_bytes_are_never_modified(self):
        smooth_fn, region, patch = self.fixture()
        hard = self.make_hard_fill(region, patch)
        smooth = smooth_fn(region, patch, hard.copy(), width=16)
        np.testing.assert_array_equal(smooth[..., 3], hard[..., 3])

    def test_nothing_written_outside_patch(self):
        smooth_fn, region, patch = self.fixture()
        hard = self.make_hard_fill(region, patch)
        smooth = smooth_fn(region, patch, hard.copy(), width=16)
        outside = ~patch
        self.assertEqual(int(smooth[outside].sum()), 0)

    def test_empty_patch_is_passthrough(self):
        smooth_fn, region, _ = self.fixture()
        patch = np.zeros((64, 64), bool)
        donor_fill = np.zeros_like(region)
        out = smooth_fn(region, patch, donor_fill, width=16)
        np.testing.assert_array_equal(out, donor_fill)

    def test_no_donors_is_passthrough(self):
        smooth_fn, region, patch = self.fixture()
        blank = np.zeros_like(region)  # fully transparent region: no donors
        hard = self.make_hard_fill(region, patch)
        out = smooth_fn(blank, patch, hard.copy(), width=16)
        np.testing.assert_array_equal(out, hard)

    def test_uniform_donor_edge_stays_smoothly_continuous(self):
        """Uniform donor edge: the band must stay a flat continuation of the
        donor colour at every depth — no darkening from empty initialisation,
        no artificial interior structure."""
        from src.pipeline.contour_backing import inpaint_narrow_band_fill
        region = np.zeros((64, 64, 4), np.uint8)
        region[:, :20, :3] = 120
        region[:, :20, 3] = 255
        patch = np.zeros((64, 64), bool)
        patch[:, 20:36] = True
        hard = self.make_hard_fill(region, patch)
        smooth, _ = inpaint_narrow_band_fill(region, patch, hard.copy(), width=16,
                                             donor_mask=region[..., 3] >= 240)
        band = smooth[4:60, 20:34, :3].astype(np.float32)
        # Every band pixel stays within a small tolerance of the donor colour.
        self.assertLess(float(np.abs(band - 120).max()), 6.0)



class KinematicEligibilityTests(unittest.TestCase):
    """Rigid anatomical-neighbour backing eligibility filter."""

    def make_part(self, name, kind='rigid', module=None, parent=None, pivot=(10., 10.), order=0):
        return {'name': name, 'moduleId': module or name, 'kind': kind, 'parent': parent,
                'pivot': list(pivot), 'drawOrder': order}

    def test_direct_parent_child_rigid_pair_is_eligible(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        rear = self.make_part('torso', parent='legs', pivot=(100., 500.))
        front = self.make_part('arm', parent='torso', pivot=(230., 220.))
        self.assertTrue(_kinematic_backing_eligible(rear, front))

    def test_parentless_floater_never_backed_even_against_root(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        floater = self.make_part('crystal_wing', module='crystal_wing', parent=None, pivot=(50., 50.))
        root_part = self.make_part('legs', module='legs', parent=None, pivot=(100., 900.))
        torso = self.make_part('torso', module='torso', parent='legs', pivot=(100., 500.))
        self.assertFalse(_kinematic_backing_eligible(floater, torso))
        self.assertFalse(_kinematic_backing_eligible(floater, root_part))
        # The chain root itself stays seam-eligible against its own child:
        # legs/torso is the waist seam, not open air.
        self.assertTrue(_kinematic_backing_eligible(root_part, torso))
        self.assertTrue(_kinematic_backing_eligible(torso, root_part))

    def test_two_parentless_floaters_are_not_neighbours(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        wing = self.make_part('wing', module='wing', parent=None, pivot=(50., 50.))
        echo = self.make_part('echo', module='echo', parent=None, pivot=(90., 60.))
        self.assertFalse(_kinematic_backing_eligible(wing, echo))

    def test_chain_root_child_pair_is_eligible(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        legs = self.make_part('legs', module='legs', parent=None, pivot=(100., 900.))
        torso = self.make_part('torso', module='torso', parent='legs', pivot=(100., 500.))
        self.assertTrue(_kinematic_backing_eligible(legs, torso))
        self.assertTrue(_kinematic_backing_eligible(torso, legs))

    def test_sibling_rigid_pair_is_eligible(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        rear = self.make_part('arm_l', module='arm_l', parent='torso', pivot=(100., 220.))
        front = self.make_part('arm_r', module='arm_r', parent='torso', pivot=(230., 220.))
        self.assertTrue(_kinematic_backing_eligible(rear, front))

    def test_same_module_pair_is_eligible(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        rear = self.make_part('torso', module='torso', parent=None, pivot=(100., 500.))
        front = self.make_part('tattoo', module='torso', parent=None, pivot=(100., 500.), order=1)
        self.assertTrue(_kinematic_backing_eligible(rear, front))

    def test_unrelated_rigid_pair_is_skipped(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        rear = self.make_part('wing', module='wing', parent=None, pivot=(50., 50.))
        front = self.make_part('arm', module='arm', parent='torso', pivot=(230., 220.))
        self.assertFalse(_kinematic_backing_eligible(rear, front))

    def test_soft_or_effect_pair_is_never_backed(self):
        from src.pipeline.contour_backing import _kinematic_backing_eligible
        soft = self.make_part('cape', kind='soft', module='cape', parent='torso', pivot=(100., 900.))
        rigid = self.make_part('arm', parent='torso', pivot=(230., 220.))
        self.assertFalse(_kinematic_backing_eligible(soft, rigid))
        self.assertFalse(_kinematic_backing_eligible(rigid, soft))

    def test_soft_soft_neighbours_are_never_backed(self):
        from src.pipeline.contour_backing import _backing_eligible
        skirt = self.make_part('skirt_left', kind='soft', module='skirt', parent='torso', pivot=(100., 900.))
        sash = self.make_part('belt_sash_l', kind='soft', module='belt', parent='torso', pivot=(120., 900.))
        # Soft chains deform non-rigidly: even direct anatomical neighbours
        # shear apart beyond the backing envelope — never backed.
        self.assertFalse(_backing_eligible(skirt, sash))
        self.assertFalse(_backing_eligible(sash, skirt))

    def test_rigid_rear_behind_soft_front_is_backed_when_anatomically_linked(self):
        """Rigid-rear/soft-front seams must be backed: the backing rides the
        rigid rear and only covers the cloth's relative slide. Without it the
        cloth's rest overlap zone exposes raw air the moment the cloth sways
        (the wide motion cracks measured on cape/coat cloth over torso/legs)."""
        from src.pipeline.contour_backing import _backing_eligible
        torso_piece = self.make_part('body_core', module='torso', parent='legs', pivot=(100., 500.))
        coat_piece = self.make_part('coat_tail', kind='soft', module='coat', parent='torso', pivot=(230., 300.))
        # coat_tail module parents to torso; torso piece is its rigid rear.
        self.assertTrue(_backing_eligible(torso_piece, coat_piece))
        # A rigid kinematic chain root (legs) is linked through the child:
        legs_piece = self.make_part('legs', module='legs', parent=None, pivot=(100., 900.))
        torso_child = self.make_part('body_core', module='torso', parent='legs', pivot=(100., 500.), order=1)
        self.assertTrue(_backing_eligible(legs_piece, torso_child))

    def test_soft_rear_never_backed_regardless_of_front(self):
        from src.pipeline.contour_backing import _backing_eligible
        soft = self.make_part('veil_flap', kind='soft', module='veil', parent='head', pivot=(100., 200.))
        rigid = self.make_part('arm', parent='torso', pivot=(230., 220.))
        # Backing painted on a soft rear shears against its own surface.
        self.assertFalse(_backing_eligible(soft, rigid))
        self.assertFalse(_backing_eligible(soft, soft))

    def test_unlinked_rigid_rear_soft_front_never_backed(self):
        from src.pipeline.contour_backing import _backing_eligible
        floater = self.make_part('crystal_wing', module='crystal_wing', parent=None, pivot=(50., 50.))
        cloth = self.make_part('coat_tail', kind='soft', module='coat', parent='torso', pivot=(230., 300.))
        # Independent floaters share no anatomical seam with soft cloth.
        self.assertFalse(_backing_eligible(floater, cloth))


class ContractModuleKinematicTests(unittest.TestCase):
    """module_parent_map(contract_modules) -> _kinematic_connected coverage.

    Part rows alone can never connect modules with no visible pieces of
    their own (pure joint modules such as legs), and multi-hop ancestry
    through the contract chain is the only path for cloth hanging over a
    non-parent base module. These tests exercise the transitive walk with
    a real contract map rather than the anatomical-neighbour fallback."""

    def make_part(self, name, kind='rigid', module=None, parent=None, pivot=(10., 10.), order=0):
        return {'name': name, 'moduleId': module or name, 'kind': kind, 'parent': parent,
                'pivot': list(pivot), 'drawOrder': order,
                'canvasLayer': {'provenance': {'operation': 'local-direct-split'}}}

    def contract(self):
        # legs (root, no visible pieces of its own) <- torso <- {coat, belt}
        return [{'id': 'legs', 'parent': None},
                {'id': 'torso', 'parent': 'legs'},
                {'id': 'coat', 'parent': 'torso'},
                {'id': 'belt', 'parent': 'torso'},
                {'id': 'crystal_wing', 'parent': None},
                {'id': 'drift_fx', 'parent': None}]

    def test_module_parent_map_prefers_contract_over_part_rows(self):
        from src.pipeline.contour_backing import module_parent_map
        parts = [self.make_part('body_core', module='torso', parent='legs'),
                 self.make_part('coat_tail', module='coat', parent='torso')]
        parents = module_parent_map(parts, self.contract())
        # legs has no part rows yet its identity as the chain root survives.
        self.assertIsNone(parents['legs'])
        self.assertEqual(parents['torso'], 'legs')
        self.assertEqual(parents['coat'], 'torso')
        self.assertEqual(parents['belt'], 'torso')
        # part rows fill gaps the contract does not cover.
        self.assertEqual(parents.get('coat'), 'torso')

    def test_multi_hop_cloth_over_non_parent_base_is_connected(self):
        """coat_tail (coat->torso->legs) over legs: neither parents the
        other directly — only the transitive contract chain connects them."""
        from src.pipeline.contour_backing import _backing_eligible, _kinematic_connected, module_parent_map
        legs = self.make_part('legs_shadow_piece', module='legs', parent=None, pivot=(100., 900.))
        cloth = self.make_part('coat_tail', kind='soft', module='coat', parent='torso', pivot=(120., 900.))
        parents = module_parent_map([legs, cloth], self.contract())
        self.assertTrue(_kinematic_connected(legs, cloth, parents))
        self.assertTrue(_backing_eligible(legs, cloth, parents))

    def test_sibling_modules_connected_through_shared_chain(self):
        """belt (belt->torso->legs) over coat (coat->torso->legs) share the
        torso ancestor — connected even though neither is the other's parent
        and their part-row parents differ."""
        from src.pipeline.contour_backing import _kinematic_connected, module_parent_map
        coat_piece = self.make_part('coat_tail', module='coat', parent='torso', pivot=(100., 800.))
        belt_piece = self.make_part('belt_sash', kind='soft', module='belt', parent='torso', pivot=(110., 800.))
        parents = module_parent_map([coat_piece, belt_piece], self.contract())
        self.assertTrue(_kinematic_connected(coat_piece, belt_piece, parents))

    def test_independent_roots_never_connected_even_with_contract(self):
        """Two parentless roots (crystal_wing, drift_fx) and any figure
        chain member never connect, even when the contract lists them all —
        no shared ancestor exists."""
        from src.pipeline.contour_backing import _backing_eligible, _kinematic_connected, module_parent_map
        wing = self.make_part('crystal_wing', module='crystal_wing', parent=None, pivot=(50., 50.))
        fx = self.make_part('drift_fx', module='drift_fx', parent=None, pivot=(90., 60.))
        cloth = self.make_part('coat_tail', kind='soft', module='coat', parent='torso', pivot=(230., 300.))
        legs = self.make_part('legs_piece', module='legs', parent=None, pivot=(100., 900.))
        parts = [wing, fx, cloth, legs]
        parents = module_parent_map(parts, self.contract())
        for rear, front in [(wing, cloth), (fx, cloth), (wing, fx), (wing, legs)]:
            self.assertFalse(_kinematic_connected(rear, front, parents))
            self.assertFalse(_backing_eligible(rear, front, parents))

    def test_missing_parent_rows_fall_back_to_contract_identity(self):
        """A part row with parent=None must not shadow the contract's
        authoritative parent for the same module."""
        from src.pipeline.contour_backing import module_parent_map
        # contract first — part rows only fill gaps, never overwrite.
        contract_first = module_parent_map(
            [self.make_part('coat_tail', module='coat', parent=None)], self.contract())
        self.assertEqual(contract_first['coat'], 'torso')
