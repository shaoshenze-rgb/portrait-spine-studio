from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba
from src.pipeline.canvas_layer_parts import _sha
from src.pipeline.contour_backing import extend_under_contour
from src.pipeline.solid_alpha import normalize_solid_interior_alpha, verify_solid_alpha, write_normalization
from src.pipeline.solid_alpha import apply_contour_clip, contour_clip_record, write_contour_mask


class ContourClipTests(unittest.TestCase):
    def _raw(self):
        raw = np.full((20, 30, 4), 0, np.uint8)
        raw[..., :3] = [90, 60, 30]
        raw[..., 3] = 255
        return raw

    def test_clip_is_alpha_only_and_binary(self):
        raw = self._raw()
        mask = np.zeros((20, 30), np.uint8)
        mask[:, :15] = 255
        out = apply_contour_clip(raw, mask)
        np.testing.assert_array_equal(out[..., :3], raw[..., :3])
        self.assertTrue((out[:, :15, 3] == 255).all())
        self.assertTrue((out[:, 15:, 3] == 0).all())

    def test_verify_replays_clip_and_rejects_mask_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            raw = self._raw()
            mask = np.zeros((20, 30), np.uint8)
            mask[:, 2:28] = 255
            mask_sha = write_contour_mask(mask, folder / 'contour-mask.png')
            normalized = apply_contour_clip(normalize_solid_interior_alpha(raw), mask)
            contour = contour_clip_record(folder / 'contour-mask.png', mask_sha, (30, 20),
                                          int(np.count_nonzero(
                                              normalize_solid_interior_alpha(raw)[..., 3] != normalized[..., 3])))
            record = write_normalization(raw, normalized, 'a' * 64, folder / 'normalized.png',
                                         contour=contour)
            np.testing.assert_array_equal(
                verify_solid_alpha(raw, 'a' * 64, record, root=folder), normalized)
            # A wider mask (or any other substitution) must fail closed.
            wider = np.zeros((20, 30), np.uint8)
            wider[:, 1:29] = 255
            write_contour_mask(wider, folder / 'contour-mask.png')
            # A substituted mask no longer matches the recorded digest: the
            # evidence reader itself rejects it before any comparison runs.
            with self.assertRaisesRegex(ValueError, 'Canvas材质字节或摘要变化'):
                verify_solid_alpha(raw, 'a' * 64, record, root=folder)

    def test_verify_rejects_forged_clipped_pixel_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            raw = self._raw()
            mask = np.zeros((20, 30), np.uint8)
            mask[:, 2:28] = 255
            mask_sha = write_contour_mask(mask, folder / 'contour-mask.png')
            normalized = apply_contour_clip(normalize_solid_interior_alpha(raw), mask)
            contour = contour_clip_record(folder / 'contour-mask.png', mask_sha, (30, 20), 0)
            record = write_normalization(raw, normalized, 'a' * 64, folder / 'normalized.png',
                                         contour=contour)
            with self.assertRaisesRegex(ValueError, 'Contour normalization'):
                verify_solid_alpha(raw, 'a' * 64, record, root=folder)

    def test_records_without_contour_verify_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            raw = self._raw()
            normalized = normalize_solid_interior_alpha(raw)
            record = write_normalization(raw, normalized, 'a' * 64, folder / 'normalized.png')
            self.assertNotIn('contour', record)
            np.testing.assert_array_equal(
                verify_solid_alpha(raw, 'a' * 64, record, root=folder), normalized)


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
        # Inpainting propagates the whole donor surface along the band, so
        # byte-exact isolation per pixel no longer applies. What must still
        # hold: within the stroke's own rows the backing hugs the stroke and
        # stays dark (the stroke dominates every boundary there), and no
        # pixel may take the foreign piece's bright colour outright — only
        # convex continuations between valid rear donors are legitimate.
        stroke_rows = patch.copy()
        stroke_rows[:, 16:] = False
        stroke_rows[:, :14] = False
        stroke_rows[:4, :] = False
        stroke_rows[16:, :] = False
        self.assertTrue(stroke_rows.any())
        filled = out[stroke_rows]
        dark = ((filled[:, 0] < 96) & (filled[:, 1] < 96) & (filled[:, 2] < 96)).sum()
        self.assertEqual(int(dark), int(stroke_rows.sum()),
                         'backing within the stroke rows must stay dark like the stroke')
        # The right mouth of the band borders the bright block directly, so
        # bright continuation there is legitimate. The leak this fixture
        # guards is backwards: bright colour must never reach back into the
        # stroke-adjacent columns within the stroke rows.
        stroke_adjacent = patch.copy()
        stroke_adjacent[:, 16:] = False
        stroke_adjacent[:, :14] = False
        stroke_adjacent[:4, :] = False
        stroke_adjacent[16:, :] = False
        filled_adjacent = out[stroke_adjacent]
        bright_leak = ((filled_adjacent[:, 0] > 150) & (filled_adjacent[:, 1] > 80)).sum()
        self.assertEqual(int(bright_leak), 0,
                         'foreign bright colour must never leak back beside the stroke')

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
        # Donors of different colours at different distances. Inpainting
        # propagates the donor surface along the band instead of copying one
        # texel per pixel, so byte-exactness survives only at the seam edge
        # (within 2px of the donor mass); deeper bytes must stay inside the
        # donor palette as convex continuations, never foreign colours, and
        # repeated calls must be deterministic.
        rear = np.zeros((22, 30, 4), np.uint8)
        rear[4:18, 2:8] = [10, 10, 10, 255]  # black outline shell, left
        rear[6:16, 4:7] = [200, 120, 40, 255]  # bright interior, left
        rear[4:18, 14:20] = [180, 140, 60, 255]  # solid bright block, right
        front = np.zeros((22, 30, 4), np.uint8)
        front[2:20, 8:14] = [90, 90, 160, 255]
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any())
        import cv2
        from scipy.ndimage import distance_transform_edt
        donors = rear[..., 3] == 255
        distance = distance_transform_edt(~donors)

        # Seam edge (within 2px of the donor mass): byte-exact continuation
        # of the verbatim donor fill, including interior replacement.
        depth = cv2.distanceTransform(donors.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        interior = depth >= 3
        edge = patch & (distance <= 2.0)
        self.assertTrue(edge.any())
        indices = distance_transform_edt(~donors, return_indices=True)[1]
        for y, x in zip(*np.nonzero(edge)):
            dy, dx = int(indices[0][y, x]), int(indices[1][y, x])
            donor_colour = tuple(int(v) for v in rear[dy, dx][:3])
            got = tuple(int(v) for v in out[y, x][:3])
            is_black = all(v < 96 for v in donor_colour)
            expected_colour = donor_colour
            if is_black and depth[dy, dx] <= 2.0 and interior.any():
                inner_idx = distance_transform_edt(~interior, return_indices=True)[1]
                iy, ix = int(inner_idx[0][y, x]), int(inner_idx[1][y, x])
                comp = cv2.connectedComponents(donors.astype(np.uint8), connectivity=8)[1]
                same = comp[dy, dx] == comp[iy, ix]
                inner_colour = tuple(int(v) for v in rear[iy, ix][:3])
                lighter = not all(v < 96 for v in inner_colour)
                inner_dist = distance_transform_edt(~interior)[y, x]
                donor_dist = distance[y, x]
                if same and lighter and inner_dist <= donor_dist + 2 + 4.0:
                    expected_colour = inner_colour
            self.assertEqual(got, expected_colour,
                             f'({x},{y}) seam edge must keep verbatim donor bytes')

        # Deep band: colours must stay within the convex hull of the donor
        # palette — every channel inside the donor extrema, never foreign.
        palette = np.unique(rear[donors][:, :3].reshape(-1, 3), axis=0)
        deep = patch & (distance > 2.0)
        if deep.any():
            lo = palette.min(axis=0)
            hi = palette.max(axis=0)
            filled = out[deep][:, :3].astype(np.int16)
            within = np.all((filled >= lo - 1) & (filled <= hi + 1), axis=1)
            self.assertTrue(bool(within.all()),
                            'deep backing must stay convex inside the donor palette')
            # The dark outline must never dominate: interior fill rules mean
            # the backing is brighter than the pure shell almost everywhere.
            blacks = np.all(filled < 60, axis=1).sum()
            self.assertLess(int(blacks), int(deep.sum()) // 2)

        # Right corridor keeps the bright block's palette family (warm), and
        # never the pure outline black of the other piece.
        right = patch.copy()
        right[:, :11] = False
        self.assertTrue(right.any(), 'right corridor patch pixels missing')
        filled_right = out[right][:, :3].astype(np.int16)
        pure_black = np.all(filled_right < 30, axis=1).sum()
        self.assertEqual(int(pure_black), 0,
                         'right corridor must never show the foreign outline black')
        # Determinism: identical input must produce byte-identical output.
        second = rear.copy()
        extend_under_contour(second, front[..., 3], 6)
        np.testing.assert_array_equal(out, second)


    def test_contour_backing_never_extends_occluded_pass_through_layer(self):
        # A rear layer (weapon shaft) already passes BEHIND the opaque front
        # with interior air gaps between its strands (shaft + chain behind a
        # boot). The hidden rear pixels inside the front must never seed
        # backing: growing them fills interior air gaps with blobs that peek
        # out during motion. Only the visible seam edge may expand.
        rear = np.zeros((40, 60, 4), np.uint8)
        front = np.zeros((40, 60, 4), np.uint8)
        # Opaque boot front occupying the middle.
        front[4:36, 20:50] = [90, 90, 160, 255]
        # Two thin rear strands (shaft x24-25, chain x38-39) fully occluded
        # where they pass behind the boot, visible only outside the boot
        # silhouette on the left entry side... no: strands run vertical, so
        # visibility is limited to the top/bottom edges outside the boot.
        rear[0:4, 23:27] = [160, 60, 60, 255]    # shaft visible above the boot
        rear[36:40, 23:27] = [160, 60, 60, 255]  # shaft visible below the boot
        rear[4:36, 23:27] = [160, 60, 60, 255]   # shaft hidden inside the boot
        rear[0:4, 37:41] = [60, 60, 160, 255]    # chain visible above
        rear[36:40, 37:41] = [60, 60, 160, 255]  # chain visible below
        rear[4:36, 37:41] = [60, 60, 160, 255]   # chain hidden inside
        import cv2
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 8)
        # Interior air gaps deep inside the opaque front — beyond the width
        # budget of any genuinely visible seam edge — must stay empty. The
        # hidden rear pixels passing behind the boot never seed backing, so
        # the blob that nearest-hidden-donor expansion used to paint into the
        # air corridor is impossible.
        depth = cv2.distanceTransform((front[..., 3] == 255).astype(np.uint8),
                                      cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        deep = patch & (depth > 8)
        self.assertEqual(int(deep.sum()), 0,
                         f'interior air gaps beyond the seam width budget must stay empty, got {int(deep.sum())}px')
        # The deep air corridor between the hidden strands in particular.
        corridor = patch[12:28, 28:37]
        self.assertFalse(corridor.any(),
                         f'occluded interior air corridor must stay empty, got {int(corridor.sum())}px')

    def test_contour_backing_independent_hidden_block_near_seam_never_merges(self):
        # A genuine butt seam sits next to an independent, fully occluded
        # rear block parked only 2px inside the opaque front. Dilation-based
        # superblock merging would glue the foreign block onto the seam mass
        # (they are within 4px) and let it seed backing deep inside the
        # front. The hidden block must keep its own connected-component
        # identity: it is not the terminating continuation of the seam, so
        # interior air far from the visible seam edge stays empty.
        rear = np.zeros((30, 60, 4), np.uint8)
        front = np.zeros((30, 60, 4), np.uint8)
        front[2:28, 16:58] = [90, 90, 160, 255]
        # Genuine seam: visible strip ends exactly at the front contour.
        rear[6:18, 4:16] = [200, 120, 40, 255]
        # Independent fully hidden foreign block parked flush against the
        # front contour (x18 is 2px inside the edge), separated from the
        # seam mass by only 2px of true transparent air and exactly matching
        # the seam's y range (100% projection overlap) — a 10px-thick block,
        # so thickness or end-face coverage heuristics could never keep it
        # donorless. Only strict material continuity at alpha > 0 (never
        # bridging alpha == 0 air) separates it from a genuine slit-split
        # continuation.
        rear[6:18, 18:28] = [60, 160, 60, 255]
        import cv2
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any(), 'the genuine seam itself must still back')
        depth = cv2.distanceTransform((front[..., 3] == 255).astype(np.uint8),
                                      cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Beyond the seam's own width budget only the hidden foreign block
        # could reach: it must never seed backing.
        deep = patch & (depth > 6)
        self.assertEqual(int(deep.sum()), 0,
                         f'independent hidden block must not seed backing, got {int(deep.sum())}px')
        # Nothing filled with the foreign block's green anywhere.
        filled = out[patch]
        green = ((filled[:, 1] > 120) & (filled[:, 0] < 120)).sum()
        self.assertEqual(int(green), 0, 'foreign hidden block colour must never appear in backing')

    def test_contour_backing_u_shape_pass_through_never_extends(self):
        # Pass-through piece whose two emergences connect around the outside
        # of the front silhouette (U-shaped externals): visible connectivity
        # tests cannot tell it apart from a terminating underlap, because
        # everything outside is one component — which even mouths the contour
        # as a valid flush seam at the entry. The hidden interior span still
        # re-emerges at the exit, and must never seed backing.
        rear = np.zeros((40, 70, 4), np.uint8)
        front = np.zeros((40, 70, 4), np.uint8)
        front[8:26, 20:50] = [90, 90, 160, 255]
        colour = [160, 60, 60, 255]
        # Valid flush seam entry: the piece runs flat along the bottom contour.
        rear[26:30, 24:40] = colour
        # Hidden interior span diving into the front at the left end of the
        # seam mouth and running straight up through the interior.
        rear[8:28, 24:34] = colour
        # Exit emergence above the front.
        rear[0:6, 24:34] = colour
        # U-shaped external connection around the left side, outside the
        # front silhouette: both emergences are ONE connected component.
        rear[0:2, 12:34] = colour
        rear[0:30, 12:14] = colour
        rear[28:30, 12:24] = colour
        import cv2
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        # Interior air beyond the seam mouth's own width budget must stay
        # empty: only the hidden pass-through span could ever reach it.
        depth = cv2.distanceTransform((front[..., 3] == 255).astype(np.uint8),
                                      cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        deep = patch & (depth > 8)
        self.assertEqual(int(deep.sum()), 0,
                         f'U-shaped pass-through must not seed interior backing, got {int(deep.sum())}px')
        # The corridor right of the hidden span, high up inside the front, is
        # more than one backing width away from every visible piece (the seam
        # approach at the bottom and both emergences), so only a pass-through
        # hidden donor could ever fill it.
        corridor = patch[14:20, 38:43]
        self.assertFalse(corridor.any(),
                         f'interior air corridor beside the hidden span must stay empty, got {int(corridor.sum())}px')

    def test_contour_backing_terminating_underlap_still_extends(self):
        # Positive control for the pass-through filter: the same flush seam
        # entry and the same 10px-wide hidden span, but the material
        # terminates inside the front without ever re-emerging. Its hidden
        # continuation is a legitimate underlap and must keep seeding backing.
        rear = np.zeros((40, 70, 4), np.uint8)
        front = np.zeros((40, 70, 4), np.uint8)
        front[8:26, 20:50] = [90, 90, 160, 255]
        colour = [160, 60, 60, 255]
        rear[26:30, 24:40] = colour  # valid flush seam entry along the bottom edge
        rear[8:28, 24:34] = colour   # terminating hidden continuation (10px wide)
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        # Air right next to the hidden continuation (within the width budget
        # of the terminating end) must receive backing — same probe corridor
        # as the pass-through negative test.
        near = patch[14:20, 38:43]
        self.assertTrue(near.any(), 'terminating underlap backing must not regress')

    def test_contour_backing_diagonal_crossing_corner_does_not_seed(self):
        # Rotation invariance of the tangential contact measurement: a thin
        # strip crossing the front contour diagonally at 45 degrees touches
        # the boundary only across its own strip width, exactly like the
        # perpendicular crossing, and must never seed backing.
        import cv2
        rear = np.zeros((40, 50, 4), np.uint8)
        front = np.zeros((40, 50, 4), np.uint8)
        front[6:34, 16:46] = [90, 90, 160, 255]
        # 45-degree strip ~4px wide diving under the left contour edge.
        strip = np.zeros((40, 50), np.uint8)
        pts = np.array([[0, 30], [0, 34], [22, 12], [22, 8]], np.int32)
        cv2.fillPoly(strip, [pts], 255)
        rear[..., 3] = strip
        rear[..., 0] = 200; rear[..., 1] = 80; rear[..., 2] = 80
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 8)
        self.assertFalse(patch.any(),
                         f'diagonal crossing corner must not seed backing at all, got {int(patch.sum())}px')

    def test_contour_backing_isolated_crossing_corner_does_not_seed(self):
        # A thin independent rear sliver that just dives under the front
        # contour: its visible contact with the front edge is a tiny corner
        # below the contiguous-run threshold, so it must never seed backing.
        rear = np.zeros((30, 40, 4), np.uint8)
        front = np.zeros((30, 40, 4), np.uint8)
        front[4:26, 16:38] = [90, 90, 160, 255]
        # Thin sliver diving perpendicularly under the front contour: it
        # ends a couple of pixels inside the opaque front, so its visible
        # seam contact is only its own width (2px) — far below the
        # contiguous-run threshold. Such isolated crossing corner points
        # (a weapon shaft or chain passing behind the body) must never seed
        # backing expansions.
        rear[15:17, 6:18] = [200, 80, 80, 255]
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 8)
        self.assertFalse(patch.any(),
                         'isolated crossing corner must not seed backing at all')

    def test_contour_backing_true_seam_still_backs(self):
        # Genuine butt seam: the rear arm ends exactly at the torso contour.
        # Backing must still extend under the front within the width budget.
        rear = np.zeros((20, 30, 4), np.uint8)
        rear[4:16, 2:12] = [200, 120, 40, 255]
        front = np.zeros((20, 30, 4), np.uint8)
        front[4:16, 12:28] = [80, 80, 160, 255]
        out = rear.copy()
        patch = extend_under_contour(out, front[..., 3], 6)
        self.assertTrue(patch.any(), 'true seam backing must not regress')
        self.assertTrue(patch[5, 13], 'backing should begin right at the seam edge')
        # Colours come from the visible seam edge mass.
        filled = out[patch]
        skin = ((filled[:, 0] > 150) & (filled[:, 1] > 80)).sum()
        self.assertEqual(int(skin), int(patch.sum()))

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
