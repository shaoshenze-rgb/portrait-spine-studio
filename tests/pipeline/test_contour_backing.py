"""Resolution-adaptive local backing limit."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
from src.pipeline.contour_backing import (local_backing_limit_px, prepare_contour_backing,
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
        self.assertEqual(local_backing_limit_px((2000, 2000)), MAX_LOCAL_WIDTH_PX)
        self.assertEqual(local_backing_limit_px((3000, 2000)), 36)
        self.assertEqual(local_backing_limit_px((4096, 4096)), MAX_LOCAL_WIDTH_CAP_PX)
        self.assertEqual(local_backing_limit_px((8192, 8192)), MAX_LOCAL_WIDTH_CAP_PX)

    def test_small_canvas_keeps_hard_24px_bound(self):
        parts = self.materialize((64, 64), 'small')
        # 64px canvas -> limit 24; width 25 must stay in needs_review.
        report_dir = self.root / 'small-24'
        _, report = prepare_contour_backing(parts, {'head': 23.0, 'body': 0.0}, report_dir,
                                            evidence_root=self.root)
        self.assertEqual(report['limit_px'], MAX_LOCAL_WIDTH_PX)
        self.assertEqual(len(report['needs_review']), 1)
        self.assertEqual(report['needs_review'][0]['required_width_px'], 25)
        self.assertFalse(report['patches'])

    def test_large_canvas_extends_backing_within_48px(self):
        parts = self.materialize((4096, 4096), 'large')
        _, report = prepare_contour_backing(parts, {'head': 34.0, 'body': 0.0},
                                            self.root / 'large-36', evidence_root=self.root)
        self.assertEqual(report['limit_px'], MAX_LOCAL_WIDTH_CAP_PX)
        self.assertFalse(report['needs_review'])
        self.assertTrue(report['patches'])
        self.assertEqual(report['material_delta']['maxRGBA'], 0)
        # width 51 > cap must still be rejected on the same 4K canvas.
        _, wide = prepare_contour_backing(parts, {'head': 49.0, 'body': 0.0},
                                          self.root / 'large-51', evidence_root=self.root)
        self.assertEqual(len(wide['needs_review']), 1)
        self.assertEqual(wide['needs_review'][0]['required_width_px'], 51)


if __name__ == '__main__':
    unittest.main()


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

    def test_mixed_rigid_soft_neighbours_are_never_backed(self):
        from src.pipeline.contour_backing import _backing_eligible
        soft = self.make_part('veil_flap', kind='soft', module='veil', parent='head', pivot=(100., 200.))
        rigid = self.make_part('arm', parent='torso', pivot=(230., 220.))
        self.assertFalse(_backing_eligible(soft, rigid))
        self.assertFalse(_backing_eligible(rigid, soft))
