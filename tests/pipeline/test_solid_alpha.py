from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba
from src.pipeline.canvas_layer_parts import _sha
from src.pipeline.contour_backing import extend_under_contour
from src.pipeline.solid_alpha import normalize_solid_interior_alpha, verify_solid_alpha, write_normalization


class SolidAlphaTests(unittest.TestCase):
    def test_core_only_and_idempotent(self):
        raw = np.zeros((13, 23, 4), np.uint8)
        raw[..., :3] = [101, 95, 23]
        raw[1:12, 1:22, 3] = 170
        raw[2:11, 2:21, 3] = 255
        raw[5, 4:19, 3] = np.arange(240, 255)
        raw[2, 6, 3] = 248
        normalized = normalize_solid_interior_alpha(raw)
        expected = raw.copy()
        expected[5, 4:19, 3] = 255
        np.testing.assert_array_equal(normalized, expected)
        np.testing.assert_array_equal(normalize_solid_interior_alpha(normalized), expected)

    def test_rehashed_non_deterministic_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'normalized.png'
            raw = np.full((15, 15, 4), 255, np.uint8)
            raw[7, 7, 3] = 249
            normalized = normalize_solid_interior_alpha(raw)
            record = write_normalization(raw, normalized, 'a'*64, path)
            np.testing.assert_array_equal(verify_solid_alpha(raw, 'a'*64, record, root=folder), normalized)
            for index, value in (((0, 0, 0), 5), ((7, 7, 3), 254)):
                with self.subTest(index=index):
                    changed = normalized.copy()
                    changed[index] = value
                    Image.fromarray(changed).save(path)
                    with self.assertRaisesRegex(ValueError, 'does not reproduce'):
                        verify_solid_alpha(raw, 'a'*64, dict(record, normalized_source_sha256=_sha(path)),
                                           root=folder)

    def test_contour_backing_copies_interior_fill_not_black_outline(self):
        # Region: 2px black outline wrapping a colored fill interior.
        rear = np.zeros((20, 30, 4), np.uint8)
        rear[4:16, 2:12] = [10, 10, 10, 255]  # black shell
        rear[6:14, 4:10] = [200, 120, 40, 255]  # colored interior fill
        front = np.zeros((20, 30, 4), np.uint8)
        front[2:18, 12:28] = [80, 80, 160, 255]  # front covering area to the right
        width = 8
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], width)
        self.assertTrue(patch.any())
        filled = out[patch]
        # Pixels close to the contour must carry the interior fill colour,
        # never the black outline that a verbatim nearest-donor copy smears.
        blacks = ((filled[:, 0] < 60) & (filled[:, 1] < 60) & (filled[:, 2] < 60)).sum()
        colored = ((filled[:, 0] > 150) & (filled[:, 1] > 80)).sum()
        self.assertEqual(int(blacks), 0)
        self.assertGreater(int(colored), int(patch.sum()) // 2)

    def test_contour_backing_thin_stroke_keeps_true_colour(self):
        # 2px-wide pure black stroke: eroded interior is empty, so the backing
        # must fall back to the true nearest donor instead of dropping pixels.
        rear = np.zeros((16, 26, 4), np.uint8)
        rear[4:14, 4:6] = [12, 12, 12, 255]  # 2px black stroke
        front = np.zeros((16, 26, 4), np.uint8)
        front[2:15, 8:24] = [200, 200, 200, 255]
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any())
        filled = out[patch]
        blacks = ((filled[:, 0] < 60) & (filled[:, 1] < 60) & (filled[:, 2] < 60)).sum()
        self.assertEqual(int(blacks), int(patch.sum()))

    def test_contour_backing_black_stroke_never_borrows_foreign_bright_piece(self):
        # A 2px black stroke of one part is the nearest donor for backing
        # pixels, while a separate thick bright piece sits close by. The
        # stroke backing must keep the stroke's own black: sampling the
        # bright interior of the neighbouring independent piece would be a
        # cross-part colour leak.
        rear = np.zeros((30, 30, 4), np.uint8)
        rear[4:16, 12:14] = [12, 12, 12, 255]  # vertical 2px black stroke
        rear[2:18, 20:29] = [200, 120, 40, 255]  # separate bright thick piece
        front = np.zeros((30, 30, 4), np.uint8)
        front[2:18, 14:28] = [90, 90, 160, 255]
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any())
        # Pixels hugging the stroke (x 14-15, well inside the front alpha and
        # nearer to the stroke than to the bright piece) must stay black.
        stroke_side = patch.copy()
        stroke_side[:, 16:] = False
        stroke_side[:, :14] = False
        self.assertTrue(stroke_side.any())
        filled = out[stroke_side]
        blacks = ((filled[:, 0] < 60) & (filled[:, 1] < 60) & (filled[:, 2] < 60)).sum()
        self.assertEqual(int(blacks), int(stroke_side.sum()))

    def test_contour_backing_wide_dark_shading_is_not_treated_as_outline(self):
        # A wide dark mass (depth well beyond the 1-2px linework band) is
        # shading, not an outline: its backing must keep the dark colour even
        # when a lighter interior exists deeper inside the same component.
        rear = np.zeros((24, 40, 4), np.uint8)
        rear[2:22, 2:14] = [30, 28, 30, 255]  # wide dark shell, depth ~6
        rear[10:14, 6:10] = [190, 130, 60, 255]  # small bright core deep inside
        front = np.zeros((24, 40, 4), np.uint8)
        front[2:22, 14:38] = [90, 90, 160, 255]
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any())
        filled = out[patch]
        darks = ((filled[:, 0] < 96) & (filled[:, 1] < 96) & (filled[:, 2] < 96)).sum()
        self.assertEqual(int(darks), int(patch.sum()))

    def test_contour_backing_equidistant_donors_pick_consistent_coordinate(self):
        # Donors of different colours at different distances: every backing
        # pixel must copy the colour of its exact euclidean nearest donor,
        # never a blend, a farther donor, or a foreign colour. Repeated calls
        # must be deterministic.
        rear = np.zeros((22, 30, 4), np.uint8)
        rear[4:18, 2:8] = [10, 10, 10, 255]  # black outline shell, left
        rear[6:16, 4:7] = [200, 120, 40, 255]  # bright interior, left
        rear[4:18, 14:20] = [180, 140, 60, 255]  # solid bright block, right
        front = np.zeros((22, 30, 4), np.uint8)
        front[2:20, 8:14] = [90, 90, 160, 255]
        expected = rear.copy()
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any())
        # Exact expectation per pixel, computed with the reference euclidean
        # coordinate transform: nearest donor wins, interior replacement is
        # only correct when that donor is black outline inside the depth band.
        from scipy.ndimage import distance_transform_edt
        import cv2
        donors = rear[..., 3] == 255
        indices = distance_transform_edt(~donors, return_indices=True)[1]
        depth = cv2.distanceTransform(donors.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        interior = depth >= 3
        py, px = np.nonzero(patch)
        for y, x in zip(py.tolist(), px.tolist()):
            dy, dx = int(indices[0][y, x]), int(indices[1][y, x])
            donor_colour = tuple(int(v) for v in rear[dy, dx][:3])
            got = tuple(int(v) for v in out[y, x][:3])
            is_black = all(v < 96 for v in donor_colour)
            if is_black and depth[dy, dx] <= 2.0 and interior.any():
                inner_idx = distance_transform_edt(~interior, return_indices=True)[1]
                iy, ix = int(inner_idx[0][y, x]), int(inner_idx[1][y, x])
                comp = cv2.connectedComponents(donors.astype(np.uint8), connectivity=8)[1]
                same = comp[dy, dx] == comp[iy, ix]
                inner_colour = tuple(int(v) for v in rear[iy, ix][:3])
                lighter = not all(v < 96 for v in inner_colour)
                inner_dist = distance_transform_edt(~interior)[y, x]
                donor_dist = distance_transform_edt(~donors)[y, x]
                if same and lighter and inner_dist <= donor_dist + 2 + 4.0:
                    self.assertEqual(got, inner_colour,
                                     f'({x},{y}) interior replacement colour mismatch')
                    continue
            self.assertEqual(got, donor_colour,
                             f'({x},{y}) must copy exact nearest donor colour')
        # Right corridor pixels must come from the right bright block, left
        # corridor pixels from the outlined piece — never crossed over.
        right = patch.copy()
        right[:, :11] = False
        self.assertTrue(right.any(), 'right corridor patch pixels missing')
        left = patch.copy()
        left[:, 11:] = False
        self.assertTrue(left.any(), 'left corridor patch pixels missing')
        right_colours = {tuple(int(v) for v in row[:3]) for row in out[right]}
        self.assertEqual(right_colours, {(180, 140, 60)})
        # Determinism: identical input must produce byte-identical output.
        second = rear.copy()
        extend_under_contour(second, front[..., 3], 6)
        np.testing.assert_array_equal(out, second)

    def test_contour_backing_closes_interior_alpha_pinholes_without_static_drift(self):
        front = np.zeros((18, 24, 4), np.uint8)
        rear = np.zeros_like(front)
        front[2:16, 8:22] = [81, 43, 52, 255]
        rear[2:16, 2:8] = [17, 41, 94, 255]
        front[6:11, 10, 3] = np.arange(249, 254)
        raw = np.asarray(Image.alpha_composite(Image.fromarray(rear), Image.fromarray(front)))
        probe = rear.copy()
        before = extend_under_contour(probe, front[..., 3], 4)
        self.assertFalse(before[6:11, 10].any())

        normalized = normalize_solid_interior_alpha(raw)
        front[front[..., 3] != 0, 3] = normalized[front[..., 3] != 0, 3]
        after = extend_under_contour(rear, front[..., 3], 4)
        self.assertTrue(after[6:11, 10].all())
        composite = Image.alpha_composite(Image.fromarray(rear), Image.fromarray(front))
        self.assertEqual(compare_premultiplied_rgba(premultiply_rgba(composite),
            premultiply_rgba(normalized))['maxRGBA'], 0)
