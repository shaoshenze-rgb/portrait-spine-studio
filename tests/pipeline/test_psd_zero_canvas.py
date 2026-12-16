"""Generic zero-canvas PSD intake preparation."""
import json
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.psd_zero_canvas import (anatomy_partition, detect_hidden_layers,
                                          even_work_size, load_spec, premultiply_resize,
                                          polygon_mask, ECHO_MIN_COVERED_RATIO)

ROOT = Path(__file__).resolve().parents[2]


class FakeLeaf:
    def __init__(self, name, rgba, left=0, top=0, visible=True):
        self.name = name
        self._rgba = np.asarray(rgba, dtype=np.uint8)
        self.left = left
        self.top = top
        self.visible = visible
        self.kind = 'pixel'
        self.blend_mode = 'normal'
        self.clipping = False

    def is_group(self):
        return False

    def topil(self):
        from PIL import Image
        return Image.fromarray(self._rgba)


def canvas(w, h, pixels=None):
    arr = np.zeros((h, w, 4), np.uint8)
    if pixels is not None:
        arr[:] = pixels
    return arr


class FakePsd:
    def __init__(self, w, h, top_level):
        self.width = w
        self.height = h
        self._top = top_level

    def __iter__(self):
        return iter(self._top)

    def descendants(self):
        return list(self._top)


class EvenWorkSizeTests(unittest.TestCase):
    def test_even_and_capped(self):
        w, h = even_work_size(8000, 7338)
        self.assertEqual((w % 2, h % 2), (0, 0))
        self.assertLessEqual(max(w, h), 4096)
        self.assertAlmostEqual(w / h, 8000 / 7338, places=1)

    def test_small_psd_unscaled(self):
        w, h = even_work_size(1000, 801)
        self.assertEqual((w, h), (1000, 800))


class HiddenLayerDetectionTests(unittest.TestCase):
    def make_figure(self):
        # figure: opaque torso block
        fig = np.zeros((100, 100, 4), np.uint8)
        fig[20:80, 20:80] = [200, 100, 80, 255]
        return fig

    def test_flat_background_detected(self):
        bg = canvas(100, 100, [30, 40, 50, 255])
        fig = self.make_figure()
        bg_leaf = FakeLeaf('background', bg)
        fig_leaf = FakeLeaf('body', fig)
        psd = FakePsd(100, 100, [bg_leaf, fig_leaf])
        hidden = detect_hidden_layers(psd, [bg_leaf, fig_leaf])
        reasons = {h['index']: h['reason'] for h in hidden}
        self.assertEqual(reasons.get(0), 'flat_background')
        self.assertNotIn(1, reasons)

    def test_echo_silhouette_detected_and_real_part_kept(self):
        # echo: a copy of the figure sitting at the bottom, fully covered.
        fig = self.make_figure()
        echo = fig.copy()
        echo[20:80, 20:80] = [90, 200, 90, 255]  # green echo copy
        small = np.zeros((100, 100, 4), np.uint8)
        small[10:15, 10:15] = [255, 0, 0, 255]  # small independent ornament, NOT an echo
        echo_leaf = FakeLeaf('echo copy', echo)
        deco_leaf = FakeLeaf('ornament', small)
        fig_leaf = FakeLeaf('body', fig)
        psd = FakePsd(100, 100, [echo_leaf, deco_leaf, fig_leaf])
        hidden = detect_hidden_layers(psd, [echo_leaf, deco_leaf, fig_leaf])
        reasons = {h['index']: h['reason'] for h in hidden}
        self.assertEqual(reasons.get(0), 'echo_silhouette')
        self.assertNotIn(1, reasons)  # the ornament is not covered by others
        self.assertNotIn(2, reasons)  # the real figure itself is never an echo

    def test_user_removed_visible_leaf_accepted(self):
        # A visible contributing leaf (black ink frame) may be hidden only via
        # an explicit user_removed entry carrying an approval string.
        fig = self.make_figure()
        frame = np.zeros((100, 100, 4), np.uint8)
        frame[:6, :] = [10, 10, 10, 255]  # black bar across the top
        frame_leaf = FakeLeaf('ink frame', frame)
        fig_leaf = FakeLeaf('body', fig)
        psd = FakePsd(100, 100, [fig_leaf, frame_leaf])
        hidden = detect_hidden_layers(psd, [fig_leaf, frame_leaf],
                                      user_removed=[dict(index=1, approval='user 2026-12-08 batch approval')])
        reasons = {h['index']: h['reason'] for h in hidden}
        self.assertEqual(reasons.get(1), 'user_removed')
        self.assertNotIn(0, reasons)

    def test_user_removed_rejects_empty_or_invisible_leaf(self):
        fig = self.make_figure()
        empty = np.zeros((100, 100, 4), np.uint8)
        fig_leaf = FakeLeaf('body', fig)
        empty_leaf = FakeLeaf('empty', empty)
        psd = FakePsd(100, 100, [empty_leaf, fig_leaf])
        with self.assertRaises(ValueError):
            detect_hidden_layers(psd, [empty_leaf, fig_leaf],
                                 user_removed=[dict(index=0, approval='user')])

    def test_user_removed_rejects_already_hidden_leaf(self):
        bg = canvas(100, 100, [30, 40, 50, 255])
        fig = self.make_figure()
        bg_leaf = FakeLeaf('background', bg)
        fig_leaf = FakeLeaf('body', fig)
        psd = FakePsd(100, 100, [bg_leaf, fig_leaf])
        with self.assertRaises(ValueError):
            detect_hidden_layers(psd, [bg_leaf, fig_leaf],
                                 user_removed=[dict(index=0, approval='user')])

    def test_partly_visible_bottom_layer_is_not_echo(self):
        fig = self.make_figure()
        wing = np.zeros((100, 100, 4), np.uint8)
        wing[20:80, 20:80] = [255, 255, 255, 255]
        wing[60:95, 60:95] = [255, 255, 255, 255]  # sticks out beyond the figure
        wing_leaf = FakeLeaf('wing', wing)
        fig_leaf = FakeLeaf('body', fig)
        psd = FakePsd(100, 100, [wing_leaf, fig_leaf])
        hidden = detect_hidden_layers(psd, [wing_leaf, fig_leaf])
        self.assertFalse(any(h['reason'] == 'echo_silhouette' for h in hidden))


class AnatomyPartitionTests(unittest.TestCase):
    def test_disjoint_exact_union(self):
        size = (100, 100)
        group = np.zeros((100, 100, 4), np.uint8)
        group[20:80, 20:80] = [150, 120, 110, 255]
        members = {
            'arm_l': [[(20, 20), (50, 20), (50, 35), (45, 45), (52, 55), (47, 65), (50, 80), (20, 80)]],
            'torso': [[(50, 20), (80, 20), (80, 80), (50, 80), (47, 65), (52, 55), (45, 45), (50, 35)]],
        }
        pieces = anatomy_partition(group, members, size)
        self.assertEqual(set(pieces), {'arm_l', 'torso'})
        alpha = group[..., 3] > 0
        union = (pieces['arm_l'][..., 3] > 0) | (pieces['torso'][..., 3] > 0)
        np.testing.assert_array_equal(union, alpha)
        self.assertFalse(((pieces['arm_l'][..., 3] > 0) & (pieces['torso'][..., 3] > 0)).any())
        # byte-exact copy of leaf pixels
        np.testing.assert_array_equal(
            (pieces['arm_l'] + pieces['torso'])[alpha], group[alpha])

    def test_overlapping_polygons_resolve_disjointly(self):
        size = (60, 60)
        group = np.zeros((60, 60, 4), np.uint8)
        group[10:50, 10:50] = [150, 120, 110, 255]
        members = {
            'a': [[(10, 10), (40, 10), (40, 18), (34, 26), (42, 34), (36, 42), (40, 50), (10, 50)]],
            'b': [[(20, 10), (50, 10), (50, 50), (40, 50), (36, 42), (42, 34), (34, 26), (40, 18), (40, 10)]],
        }
        pieces = anatomy_partition(group, members, size)
        both = (pieces['a'][..., 3] > 0) & (pieces['b'][..., 3] > 0)
        self.assertFalse(both.any())
        union = (pieces['a'][..., 3] > 0) | (pieces['b'][..., 3] > 0)
        np.testing.assert_array_equal(union, group[..., 3] > 0)

    def test_axis_aligned_straight_cut_through_interior_rejected(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        # horizontal knife cut at y=60 across solid interior — must be refused
        members = {
            'torso': [[(10, 10), (110, 10), (110, 60), (10, 60)]],
            'legs': [[(10, 60), (110, 60), (110, 110), (10, 110)]],
        }
        with self.assertRaises(ValueError) as ctx:
            anatomy_partition(group, members, size)
        self.assertIn('straight cut', str(ctx.exception))

    def test_vertical_straight_cut_through_interior_rejected(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        members = {
            'left': [[(10, 10), (60, 10), (60, 110), (10, 110)]],
            'right': [[(60, 10), (110, 10), (110, 110), (60, 110)]],
        }
        with self.assertRaises(ValueError) as ctx:
            anatomy_partition(group, members, size)
        self.assertIn('straight cut', str(ctx.exception))

    def test_polyline_zigzag_cut_rejected(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        # zigzag seam: alternating varying teeth. It evades the straight-cut
        # gate (no collinear run >= 40px), but the members interdigitate back
        # and forth across solid material — in motion the teeth slide against
        # each other and open regular triangular gaps, exactly the artifact
        # the zigzag gate exists to forbid.
        zig = [(10 + i * 10, 55 + (8 + (i * 5 % 3) * 7) * (1 if i % 2 else -1)) for i in range(11)]
        top = [(10, 10), (110, 10)] + list(reversed(zig))
        bottom = zig + [(110, 110), (10, 110)]
        members = {'torso': [top], 'legs': [bottom]}
        with self.assertRaises(ValueError) as ctx:
            anatomy_partition(group, members, size)
        self.assertIn('zigzag', str(ctx.exception))

    def test_smooth_arc_seam_passes_zigzag_gate(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        xs = list(range(10, 111))
        ys = [60 + int(18 * np.sin((x - 10) / 100 * np.pi)) for x in xs]
        arc = list(zip(xs, ys))
        top = [(10, 10), (110, 10)] + list(reversed(arc))
        bottom = arc + [(110, 110), (10, 110)]
        members = {'torso': [top], 'legs': [bottom]}
        pieces = anatomy_partition(group, members, size)
        union = (pieces['torso'][..., 3] > 0) | (pieces['legs'][..., 3] > 0)
        np.testing.assert_array_equal(union, group[..., 3] > 0)

    def test_neck_like_concave_arc_passes_zigzag_gate(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        xs = list(range(10, 111))
        arc = [(x, int(60 + 25 * np.cos((x - 60) / 50 * np.pi / 2))) for x in xs]
        top = [(10, 10), (110, 10)] + list(reversed(arc))
        bottom = arc + [(110, 110), (10, 110)]
        members = {'torso': [top], 'legs': [bottom]}
        pieces = anatomy_partition(group, members, size)
        self.assertEqual(set(pieces), {'torso', 'legs'})

    def test_dense_fine_zipper_rejected(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        xs = list(range(10, 111))
        arc = [(x, 60 + (6 if (x // 4) % 2 else -6)) for x in xs]
        top = [(10, 10), (110, 10)] + list(reversed(arc))
        bottom = arc + [(110, 110), (10, 110)]
        members = {'torso': [top], 'legs': [bottom]}
        with self.assertRaises(ValueError) as ctx:
            anatomy_partition(group, members, size)
        self.assertIn('zigzag', str(ctx.exception))

    def test_dense_vertical_zipper_rejected_by_column_scan(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        arc = [(60 + (5 if (y // 3) % 2 else -5), y) for y in range(10, 111)]
        left = [(10, 10), (10, 110)] + list(reversed(arc))
        right = arc + [(110, 110), (110, 10)]
        members = {'left': [left], 'right': [right]}
        with self.assertRaises(ValueError) as ctx:
            anatomy_partition(group, members, size)
        self.assertIn('zigzag', str(ctx.exception))

    def test_zigzag_cluster_counts_hit_lines_not_span(self):
        # The gate must count the interdigitating scanlines themselves, not
        # the first-to-last span of a cluster: hits separated by skipped rows
        # inside the gap tolerance must not inflate the count by the gaps —
        # y=[10,12,14,16,18] is FIVE hit scanlines, not nine.
        from src.pipeline.psd_zero_canvas import zigzag_hit_clusters

        def hits(indices):
            return [(li, 8) for li in indices]

        # Five hits spaced two rows apart form one cluster of exactly five
        # scanlines (the gap tolerance merges them), not nine.
        clusters = zigzag_hit_clusters(hits([10, 12, 14, 16, 18]))
        self.assertEqual(clusters, [[10, 12, 14, 16, 18]])
        self.assertEqual(len(clusters[0]), 5)

        # Hits beyond the gap tolerance split into separate clusters.
        clusters = zigzag_hit_clusters(hits([10, 12, 14, 20, 22, 24]))
        self.assertEqual(clusters, [[10, 12, 14], [20, 22, 24]])

        # Scanlines below the transition threshold never join a cluster.
        lines = [(10, 8), (11, 3), (12, 8), (13, 8)]
        clusters = zigzag_hit_clusters(lines)
        self.assertEqual(clusters, [[10, 12, 13]])

    def test_short_straight_segments_under_threshold_allowed(self):
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        # staircase with 20px straight steps — each below the 40px threshold
        step = []
        for i in range(5):
            x = 10 + i * 20
            step += [(x, 60 + (i % 2) * 12), (x + 19, 60 + (i % 2) * 12), (x + 19, 60 + ((i + 1) % 2) * 12)]
        top = [(10, 10), (110, 10)] + list(reversed(step))
        bottom = step + [(110, 110), (10, 110)]
        members = {'torso': [top], 'legs': [bottom]}
        pieces = anatomy_partition(group, members, size)
        union = (pieces['torso'][..., 3] > 0) | (pieces['legs'][..., 3] > 0)
        np.testing.assert_array_equal(union, group[..., 3] > 0)

    def seam_fixture(self, x_end, alpha=255):
        # Horizontal flush seam between torso/legs at rows 60/61, starting at
        # x=10 and spanning exactly (x_end - 10) columns — x_end is exclusive,
        # so x_end=50 yields the strict 40px boundary case (x10..49).
        from src.pipeline.psd_zero_canvas import check_anatomy_straight_cuts
        pieces = {
            'torso': np.zeros((120, 120), bool),
            'legs': np.zeros((120, 120), bool),
        }
        alpha_channel = np.zeros((120, 120), np.uint8)
        pieces['torso'][20:61, 10:x_end] = True
        pieces['legs'][61:100, 10:x_end] = True
        alpha_channel[20:100, 10:x_end] = alpha
        return check_anatomy_straight_cuts, pieces, alpha_channel

    def test_flipped_pair_order_still_counts_as_one_run(self):
        # Zipper interdigitation: at rows 60/61 the pair is (torso,legs) on
        # x10..29 and flips to (legs,torso) on x30..49 — two 20px runs that an
        # order-sensitive scan would miss, but they form one continuous 40px
        # straight cut and must be rejected.
        from src.pipeline.psd_zero_canvas import check_anatomy_straight_cuts
        pieces = {
            'torso': np.zeros((120, 120), bool),
            'legs': np.zeros((120, 120), bool),
        }
        pieces['torso'][20:61, 10:30] = True      # torso down to row 60 on x10..29
        pieces['legs'][61:100, 10:30] = True
        pieces['legs'][20:61, 30:50] = True       # legs tooth rises into row 60 on x30..49
        pieces['torso'][61:100, 30:50] = True     # torso dips into row 61 there
        pieces['torso'][20:61, 50:110] = True
        pieces['legs'][61:100, 50:110] = True
        alpha_channel = np.zeros((120, 120), np.uint8)
        alpha_channel[(pieces['torso'] | pieces['legs'])] = 255
        # sanity: masks disjoint, seam rows have both labels adjacent
        self.assertFalse((pieces['torso'] & pieces['legs']).any())
        with self.assertRaises(ValueError) as ctx:
            check_anatomy_straight_cuts(pieces, alpha_channel)
        self.assertIn('straight cut', str(ctx.exception))

    def test_semi_transparent_seam_pixels_pass(self):
        # alpha=100 (< 128 solid threshold) along the seam rows: not solid
        # material, so no straight-cut rejection even with a 60px flush seam.
        check, pieces, alpha_channel = self.seam_fixture(70, alpha=100)
        check(pieces, alpha_channel)  # must not raise

    def test_solid_seam_pixels_at_threshold_rejected(self):
        check, pieces, alpha_channel = self.seam_fixture(70, alpha=128)
        with self.assertRaises(ValueError):
            check(pieces, alpha_channel)

    def test_39px_run_passes_40px_rejected(self):
        check, pieces, alpha_channel = self.seam_fixture(49, alpha=255)  # x10..48 = 39px
        check(pieces, alpha_channel)  # must not raise

        check, pieces, alpha_channel = self.seam_fixture(50, alpha=255)  # x10..49 = exactly 40px
        with self.assertRaises(ValueError):
            check(pieces, alpha_channel)


class AnatomyOverlayTests(unittest.TestCase):
    def test_overlay_written_with_member_contours_and_labels(self):
        import tempfile
        from src.pipeline.psd_zero_canvas import write_anatomy_split_overlay
        size = (120, 120)
        group = np.zeros((120, 120, 4), np.uint8)
        group[10:110, 10:110] = [150, 120, 110, 255]
        xs = list(range(10, 111))
        ys = [60 + int(18 * np.sin((x - 10) / 100 * np.pi)) for x in xs]
        arc = list(zip(xs, ys))
        top = [(10, 10), (110, 10)] + list(reversed(arc))
        bottom = arc + [(110, 110), (10, 110)]
        pieces = anatomy_partition(group, {'torso': [top], 'legs': [bottom]}, size)
        composite = group.copy()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'anatomy-split-overlay.jpg'
            write_anatomy_split_overlay(composite, [('body', pieces)], out)
            self.assertTrue(out.exists())
            with Image.open(out) as img:
                arr = np.asarray(img.convert('RGB'))
        # The overlay must not be a verbatim copy of the artwork: contour
        # colours and labels are stamped over it.
        flat = np.asarray(Image.fromarray(composite[..., :3]).convert('RGB')).astype(int)
        diff = np.abs(arr.astype(int) - flat).max(axis=2)
        self.assertGreater(int((diff > 40).sum()), 50,
                           'overlay must paint visible contour/label pixels over the artwork')
        # The member name text must be visibly stamped on the flattened RGB
        # image — drawing it on the RGBA canvas with a 3-channel colour used
        # to write alpha 0 so the label vanished in the flattening. The
        # assertion region is pinned to the label strokes themselves (the
        # 'torso' glyph band at the interior centroid), excluding the
        # anatomy contour lines below, so deleting cv2.putText must fail it.
        label_box = arr[22:44, 35:105].astype(int)
        label_diff = np.abs(label_box - flat[22:44, 35:105]).max(axis=2)
        self.assertGreater(int((label_diff > 40).sum()), 20,
                           'member name label pixels must be visible in the flattened overlay')
        # Deleting the text stamping must flip this to zero — the region
        # carries no anatomy contour pixels on its own.
        contour_only = label_diff > 40
        self.assertLess(int(contour_only[:, 0:8].sum()) + int(contour_only[:, -8:].sum()),
                        int(contour_only.sum()),
                        'label diff must be interior text strokes, not only contour edges')

class AnatomyOverlaySymlinkTests(unittest.TestCase):
    def test_overlay_symlink_path_rejected(self):
        # The overlay output path must never follow a pre-existing symlink
        # out of the output directory — exercised through the production
        # prepare_zero_canvas write path.
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bg = np.zeros((48, 64, 4), np.uint8)
            bg[:] = [14, 18, 24, 255]
            fig = np.zeros_like(bg)
            fig[8:40, 12:52] = [200, 120, 80, 255]
            psd = PSDImage.new('RGBA', (64, 48), color=(0, 0, 0, 0))
            PixelLayer.frompil(Image.fromarray(bg), psd, name='bg')
            PixelLayer.frompil(Image.fromarray(fig), psd, name='figure')
            psd_path = directory / 'artist.psd'
            psd.save(psd_path)
            # Anatomy split with a smooth sinusoidal waist seam.
            xs = list(range(12, 52))
            ys = [24 + int(6 * np.sin((x - 12) / 39 * np.pi)) for x in xs]
            arc = list(zip(xs, ys))
            top = [(12, 0), (52, 0)] + list(reversed(arc))
            bottom = arc + [(52, 48), (12, 48)]
            spec_path = directory / 'spec.json'
            spec_path.write_text(json.dumps({'version': 1, 'polygon_scale': 1.0, 'parts': [
                {'id': 'body', 'psd_indices': [1], 'draw_order': 0,
                 'anatomy': {'members': {'torso': [top], 'legs': [bottom]}}}]}))
            out = directory / 'out'
            out.mkdir()
            outside = directory / 'escape.jpg'
            outside.write_bytes(b'keepme')
            (out / 'anatomy-split-overlay.jpg').symlink_to(outside)
            with self.assertRaises(ValueError) as ctx:
                prepare_zero_canvas(psd_path, spec_path, out)
            self.assertIn('symlink', str(ctx.exception))
            self.assertEqual(outside.read_bytes(), b'keepme',
                             'the symlink target outside the directory must stay untouched')


class SpecValidationTests(unittest.TestCase):
    def write_spec(self, tmp, data):
        path = Path(tmp) / 'spec.json'
        path.write_text(json.dumps(data))
        return path

    def test_duplicate_leaf_indices_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            path = self.write_spec(tmp, {'version': 1, 'parts': [
                {'id': 'a', 'psd_indices': [1, 2]},
                {'id': 'b', 'psd_indices': [2, 3]},
            ]})
            with self.assertRaises(ValueError):
                load_spec(path)

    def test_anatomy_shared_leaf_allowed(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            path = self.write_spec(tmp, {'version': 1, 'parts': [
                {'id': 'body', 'psd_indices': [5],
                 'anatomy': {'members': {
                     'torso': [[[0, 0], [10, 0], [10, 10]]],
                     'arm': [[[10, 0], [20, 0], [20, 10]]]}}},
                {'id': 'legs', 'psd_indices': [6]},
            ]})
            _, parts = load_spec(path)
            self.assertEqual(len(parts), 2)


class PremultiplyResizeTests(unittest.TestCase):
    def test_premultiplied_resize_preserves_edge_color_ratio(self):
        rgba = np.zeros((100, 100, 4), np.uint8)
        rgba[:, 50:] = [255, 200, 150, 255]
        out = premultiply_resize(rgba, (50, 50))
        self.assertEqual(out.shape, (50, 50, 4))
        # interior of the bright half stays fully bright after resize
        # (interpolation rounding stays within a couple of units)
        interior = out[:, 32:].astype(np.float32)
        np.testing.assert_allclose(interior[..., :3],
                                   np.broadcast_to([255., 200., 150.], interior[..., :3].shape), atol=2)
        # alpha is resized smoothly (not binary artifacts)
        self.assertGreater(int(out[:, 25][..., 3].max()), 200)
        # unpremultiplied resize would darken semi-transparent edge pixels
        # toward black; premultiplied resize keeps the bright hue where alpha
        # is non-zero: the brightest channel ratio stays warm.
        edge = out[:, 24:27].astype(np.float32)
        visible = edge[edge[..., 3] > 128]
        if len(visible):
            ratios = visible[:, 1] / np.maximum(visible[:, 0], 1)
            self.assertGreater(float(ratios.min()), 0.6)  # 200/255 = 0.78 donor ratio


class IslandPartitionTests(unittest.TestCase):
    def test_two_islands_split_disjoint_exact(self):
        from src.pipeline.psd_zero_canvas import island_partition
        group = np.zeros((100, 100, 4), np.uint8)
        group[10:40, 10:40] = [200, 100, 100, 255]   # island 1 (bigger)
        group[60:80, 60:80] = [100, 200, 100, 255]   # island 2
        pieces = island_partition(group, ['left', 'right'], min_px=50)
        self.assertEqual(set(pieces), {'left', 'right'})
        alpha = group[..., 3] > 0
        union = (pieces['left'][..., 3] > 0) | (pieces['right'][..., 3] > 0)
        np.testing.assert_array_equal(union, alpha)
        self.assertFalse(((pieces['left'][..., 3] > 0) & (pieces['right'][..., 3] > 0)).any())
        # bigger island seeds the first member
        self.assertGreater(np.count_nonzero(pieces['left'][..., 3]),
                           np.count_nonzero(pieces['right'][..., 3]))

    def test_seeds_and_frag_map_pin_islands(self):
        from src.pipeline.psd_zero_canvas import island_partition
        group = np.zeros((100, 100, 4), np.uint8)
        group[5:30, 5:30] = [200, 100, 100, 255]    # rank1
        group[40:60, 5:30] = [100, 200, 100, 255]   # rank2
        group[70:85, 5:30] = [100, 100, 200, 255]   # rank3
        pieces = island_partition(group, ['a', 'b'], seeds={'a': [1], 'b': [3]},
                                  frag_map={'2': 'a'}, min_px=50)
        alpha = group[..., 3] > 0
        union = (pieces['a'][..., 3] > 0) | (pieces['b'][..., 3] > 0)
        np.testing.assert_array_equal(union, alpha)
        # rank2 island went to 'a' through the frag map
        self.assertTrue((pieces['a'][..., 3] > 0)[45, 10])
        self.assertTrue((pieces['b'][..., 3] > 0)[75, 10])


if __name__ == '__main__':
    unittest.main()


class RowInternalDuplicateTests(unittest.TestCase):
    def test_single_row_duplicate_indices_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            path = Path(tmp) / 'spec.json'
            path.write_text(json.dumps({'version': 1, 'parts': [
                {'id': 'figure', 'psd_indices': [5, 5, 6]},
            ]}))
            with self.assertRaises(ValueError):
                load_spec(path)

    def test_non_integer_index_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            path = Path(tmp) / 'spec.json'
            path.write_text(json.dumps({'version': 1, 'parts': [
                {'id': 'figure', 'psd_indices': [5, '6']},
            ]}))
            with self.assertRaises(ValueError):
                load_spec(path)


class MemberNameValidationTests(unittest.TestCase):
    def write_spec(self, tmp, data):
        path = Path(tmp) / 'spec.json'
        path.write_text(json.dumps(data))
        return path

    def _base(self, member_name):
        return {'version': 1, 'parts': [
            {'id': 'body', 'psd_indices': [5],
             'anatomy': {'members': {
                 member_name: [[[0, 0], [10, 0], [10, 10]]],
                 'arm': [[[10, 0], [20, 0], [20, 10]]]}}}]}

    def test_anatomy_traversal_member_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            for bad in ('../evil', 'a/b', '..', '/abs/path', 'UPPER', '1leading', 'has space', 'semi;colon'):
                path = self.write_spec(tmp, self._base(bad))
                with self.assertRaises(ValueError, msg=bad):
                    load_spec(path)

    def test_islands_traversal_member_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            path = self.write_spec(tmp, {'version': 1, 'parts': [
                {'id': 'skirt', 'psd_indices': [6],
                 'islands': {'members': ['../evil', 'ok_member']}}]})
            with self.assertRaises(ValueError):
                load_spec(path)

    def test_anatomy_and_plain_duplicate_indices_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            path = self.write_spec(tmp, {'version': 1, 'parts': [
                {'id': 'body', 'psd_indices': [5],
                 'anatomy': {'members': {
                     'torso': [[[0, 0], [10, 0], [10, 10]]],
                     'arm': [[[10, 0], [20, 0], [20, 10]]]}}},
                {'id': 'cape', 'psd_indices': [5, 7]},
            ]})
            with self.assertRaises(ValueError):
                load_spec(path)


class HardLimitTests(unittest.TestCase):
    def test_long_edge_above_max_rejected(self):
        with self.assertRaises(ValueError):
            even_work_size(8000, 4000, long_edge=5000)


class EmptyMemberTests(unittest.TestCase):
    def test_anatomy_empty_alpha_member_rejected(self):
        tex = np.zeros((40, 40, 4), np.uint8)
        tex[10:20, 10:20] = [200, 100, 50, 255]
        with self.assertRaises(ValueError):
            anatomy_partition(tex, {
                'torso': [[[10, 10], [20, 10], [20, 20], [10, 20]]],
                'arm': [[[30, 30], [39, 30], [39, 39], [30, 39]]],  # no alpha there
            }, (40, 40))


class ManualHideRestrictionTests(unittest.TestCase):
    def _psd_with_figure(self):
        bg = canvas(40, 30, [10, 20, 30, 255])
        fig = canvas(40, 30)
        fig[5:15, 5:15] = [200, 100, 60, 255]
        leaves = [FakeLeaf('背景', bg), FakeLeaf('figure', fig)]
        return FakePsd(40, 30, leaves), leaves

    def test_manual_hide_of_visible_structural_leaf_rejected(self):
        psd, leaves = self._psd_with_figure()
        with self.assertRaises(ValueError):
            detect_hidden_layers(psd, leaves, extra_hide=[1])

    def test_manual_hide_of_invisible_leaf_allowed(self):
        psd, leaves = self._psd_with_figure()
        ghost = canvas(40, 30)
        ghost[5:15, 5:15] = [90, 90, 90, 255]
        leaves.append(FakeLeaf('draft copy', ghost, visible=False))
        hidden = detect_hidden_layers(psd, leaves, extra_hide=[2])
        kinds = {h['index']: h['reason'] for h in hidden}
        self.assertEqual(kinds.get(2), 'manual_exclude')

    def test_manual_hide_of_alpha_empty_leaf_allowed(self):
        psd, leaves = self._psd_with_figure()
        leaves.append(FakeLeaf('empty clipping', canvas(40, 30)))
        hidden = detect_hidden_layers(psd, leaves, extra_hide=[2])
        kinds = {h['index']: h['reason'] for h in hidden}
        self.assertEqual(kinds.get(2), 'manual_exclude')


class ZeroCanvasIntegrationTests(unittest.TestCase):
    """End-to-end: prepare_zero_canvas output must pass check_material_source_policy."""

    def build_fixture(self, tmp, with_cape=False):
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        from PIL import Image
        directory = Path(tmp)
        bg = np.zeros((48, 64, 4), np.uint8)
        bg[:] = [14, 18, 24, 255]
        fig = np.zeros_like(bg)
        fig[8:30, 20:44] = [200, 120, 80, 255]
        psd = PSDImage.new('RGBA', (64, 48), color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(bg), psd, name='bg')
        PixelLayer.frompil(Image.fromarray(fig), psd, name='figure')
        if with_cape:
            cape = np.zeros_like(bg)
            cape[10:26, 40:58] = [60, 120, 200, 255]
            PixelLayer.frompil(Image.fromarray(cape), psd, name='cape')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        return psd_path

    def write_spec(self, tmp, parts):
        path = Path(tmp) / 'spec.json'
        path.write_text(json.dumps({'version': 1, 'parts': parts}))
        return path

    def validate_rows(self, rows_path, out_dir):
        import hashlib
        from PIL import Image
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy
        rows = json.loads(Path(rows_path).read_text())
        src_png = Path(out_dir) / 'psd-foreground.png'
        original = np.asarray(Image.open(src_png).convert('RGBA'))
        sha = hashlib.sha256(src_png.read_bytes()).hexdigest()
        return check_material_source_policy(rows, sha, original=original, evidence_root=out_dir)

    def test_end_to_end_anatomy_members_pass_digest_verification(self):
        """Multi-member anatomy spec: the receipt rows carry consecutive
        member draw orders sharing one leaf declaration; verification must
        merge them into one leaf group, recompute the same partition digest
        the intake declared, and pass. Tampering any member row's leaf
        indices must fail closed through the digest."""
        import tempfile, hashlib
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            directory = Path(tmp)
            psd_path = self.build_fixture(tmp)
            # move the fixture psd into the temp directory properly
            fig_rows = (8, 40)
            xs = list(range(12, 44))
            ys = [24 + int(3 * np.sin((x - 12) / 31 * np.pi)) for x in xs]
            arc = list(zip(xs, ys))
            top = [(12, 0), (43, 0)] + list(reversed(arc))
            bottom = arc + [(43, 48), (12, 48)]
            spec = self.write_spec(tmp, [{'id': 'body', 'psd_indices': [1], 'draw_order': 0,
                                          'anatomy': {'members': {'torso': [top], 'legs': [bottom]}},
                                          'polygon_scale': 1.0}])
            # polygon_scale belongs at the spec root, not per part — rewrite
            spec.write_text(json.dumps({'version': 1, 'polygon_scale': 1.0, 'parts': [
                {'id': 'body', 'psd_indices': [1], 'draw_order': 0,
                 'anatomy': {'members': {'torso': [top], 'legs': [bottom]}}}]}))
            out = Path(tmp) / 'out'
            report = prepare_zero_canvas(psd_path, spec, out)
            rows = json.loads(Path(report['candidate_parts']).read_text())
            names = [r['name'] for r in rows]
            self.assertEqual(set(names), {'torso', 'legs'})
            self.assertEqual(sorted(r['drawOrder'] for r in rows), list(range(len(rows))))
            # the recipe declares the partition digest
            recipe = json.loads((out / 'ownership.json').read_text())
            self.assertTrue(recipe['psd_parent'].get('partition_digest'), 'intake must declare a partition digest')
            # verification passes — the digest recomputation inside matched
            policy = self.validate_rows(report['candidate_parts'], out)
            self.assertTrue(policy['passed'], policy['invalid_layers'])
            # tampered leaf indices on one member row: fail closed
            tampered = json.loads(Path(report['candidate_parts']).read_text())
            for row in tampered:
                if row['name'] == 'torso':
                    row['canvasLayer']['provenance']['psd_indices'] = [0]
            tampered_path = Path(tmp) / 'tampered-parts.json'
            tampered_path.write_text(json.dumps(tampered))
            policy_bad = self.validate_rows(tampered_path, out)
            self.assertFalse(policy_bad['passed'])

    def test_tampered_partition_digest_fails_closed(self):
        """A recipe carrying a foreign partition digest must be rejected:
        the recomputed digest over the receipt's validated leaf groups no
        longer matches the declaration."""
        import tempfile, hashlib
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            psd_path = self.build_fixture(tmp)
            spec = self.write_spec(tmp, [{'id': 'figure', 'psd_indices': [1], 'draw_order': 0}])
            out = Path(tmp) / 'out'
            report = prepare_zero_canvas(psd_path, spec, out)
            recipe_path = out / 'ownership.json'
            recipe = json.loads(recipe_path.read_text())
            self.assertTrue(recipe['psd_parent'].get('partition_digest'))
            recipe['psd_parent']['partition_digest'] = 'f' * 64
            recipe_path.write_text(json.dumps(recipe))
            rows = json.loads(Path(report['candidate_parts']).read_text())
            digest = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
            for row in rows:
                row['canvasLayer']['provenance']['ownership'] = dict(
                    file=str(recipe_path), sha256=digest)
            tampered = Path(tmp) / 'tampered-parts.json'
            tampered.write_text(json.dumps(rows))
            policy = self.validate_rows(tampered, out)
            self.assertFalse(policy['passed'])

    def test_end_to_end_prepare_passes_ownership_verification(self):
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            psd_path = self.build_fixture(tmp)
            spec = self.write_spec(tmp, [{'id': 'figure', 'psd_indices': [1], 'draw_order': 0}])
            out = Path(tmp) / 'out'
            report = prepare_zero_canvas(psd_path, spec, out)
            self.assertTrue(report['rest_difference_pass'])
            reasons = {h['index']: h['reason'] for h in report['hidden_layers']}
            self.assertEqual(reasons.get(0), 'flat_background')
            policy = self.validate_rows(report['candidate_parts'], out)
            self.assertTrue(policy['passed'], policy['invalid_layers'])
            self.assertEqual(policy['verified_psd_native_layers'], ['figure'])

    def test_hidden_evidence_tampering_is_rejected(self):
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            psd_path = self.build_fixture(tmp)
            spec = self.write_spec(tmp, [{'id': 'figure', 'psd_indices': [1], 'draw_order': 0}])
            out = Path(tmp) / 'out'
            report = prepare_zero_canvas(psd_path, spec, out)
            recipe_path = out / 'ownership.json'
            recipe = json.loads(recipe_path.read_text())
            # Strip the hidden-layer evidence: the flat background suddenly has
            # no declared reason, so replay must fail closed.
            del recipe['psd_parent']['hidden']
            recipe_path.write_text(json.dumps(recipe))
            # Re-bind every row to the tampered recipe digest.
            import hashlib
            rows = json.loads(Path(report['candidate_parts']).read_text())
            digest = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
            for row in rows:
                row['canvasLayer']['provenance']['ownership'] = dict(
                    file=str(recipe_path), sha256=digest)
            tampered = Path(tmp) / 'tampered-parts.json'
            tampered.write_text(json.dumps(rows))
            policy = self.validate_rows(tampered, out)
            self.assertFalse(policy['passed'])

    def test_unclaimed_structural_leaf_is_rejected(self):
        """A forged intake that hides a real part WITHOUT declaring it hidden
        must be rejected by the ownership completeness gate."""
        import tempfile, hashlib, shutil
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            tmp = Path(tmp)
            psd_path = self.build_fixture(tmp, with_cape=True)
            out = tmp / 'out'
            out.mkdir()
            shutil.copyfile(psd_path, out / 'artist-source.psd')
            psd_copy = out / 'artist-source.psd'

            # Forge the foreground: composite the PSD with the flat background
            # AND the visible cape hidden — but declare only the background.
            from src.pipeline.psd_zero_canvas import composite_foreground
            from psd_tools import PSDImage
            psd = PSDImage.open(str(psd_copy))
            fg = composite_foreground(psd, [0, 2])  # bg + cape hidden, figure only
            fg_path = out / 'psd-foreground.png'
            Image.fromarray(fg).save(fg_path)

            def ref(path):
                return dict(file=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

            recipe = dict(version=1, source_sha256=ref(fg_path)['sha256'],
                          psd_parent=dict(mode='partition', psd=ref(psd_copy),
                                          hidden=[dict(index=0, path='Root / bg',
                                                       reason='flat_background')]))
            recipe_path = out / 'ownership.json'
            recipe_path.write_text(json.dumps(recipe))

            split = split_from_psd(fg, psd_copy, [PsdPartSpec('figure', (1,), 0)],
                                   auto_exclude_overlays=True, defringe=False)
            piece_path = out / 'figure.png'
            Image.fromarray(split.rgba['figure']).save(piece_path)
            rows = [dict(name='figure', drawOrder=0, enabled=True, canvasLayer=dict(
                image=str(piece_path), sha256=ref(piece_path)['sha256'],
                provenance=dict(operation='psd-native-layer', psd_indices=[1],
                                psd_paths=['Root / figure'],
                                source_asset_sha256=ref(fg_path)['sha256'],
                                result_asset_sha256=ref(piece_path)['sha256'],
                                ownership=ref(recipe_path))))]
            rows_path = out / 'candidate-parts.json'
            rows_path.write_text(json.dumps(rows))
            policy = self.validate_rows(rows_path, out)
            self.assertFalse(policy['passed'])

    def test_manual_hide_of_real_part_rejected_end_to_end(self):
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            psd_path = self.build_fixture(tmp)
            spec = self.write_spec(tmp, [{'id': 'figure', 'psd_indices': [1], 'draw_order': 0}])
            with self.assertRaises(ValueError):
                prepare_zero_canvas(psd_path, spec, Path(tmp) / 'out', extra_hide=[1])

    def test_scale_beyond_4k_hard_limit_rejected(self):
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas, MAX_EDGE_PX
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            psd_path = self.build_fixture(tmp)
            spec = self.write_spec(tmp, [{'id': 'figure', 'psd_indices': [1], 'draw_order': 0}])
            # A tiny PSD scaled at 1.0 is fine; long_edge above the hard cap is not.
            with self.assertRaises(ValueError):
                prepare_zero_canvas(psd_path, spec, Path(tmp) / 'out',
                                    long_edge=MAX_EDGE_PX + 2)

    def test_tampered_foreground_pixels_rejected_despite_resigned_digests(self):
        """Even when a forged foreground has every derived digest consistently
        re-signed, the independent PSD recomposite must reject it."""
        import tempfile, hashlib, shutil
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            tmp = Path(tmp)
            psd_path = self.build_fixture(tmp)
            out = tmp / 'out'
            out.mkdir()
            shutil.copyfile(psd_path, out / 'artist-source.psd')
            psd_copy = out / 'artist-source.psd'

            from src.pipeline.psd_zero_canvas import composite_foreground
            from psd_tools import PSDImage
            psd = PSDImage.open(str(psd_copy))
            fg = composite_foreground(psd, [0]).copy()  # bg hidden
            # Tamper: repaint part of the figure. Every digest below is then
            # consistently re-signed — only the recomposite comparison can bite.
            fg[12:18, 24:30] = [255, 0, 255, 255]
            fg_path = out / 'psd-foreground.png'
            Image.fromarray(fg).save(fg_path)

            def ref(path):
                return dict(file=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

            recipe = dict(version=1, source_sha256=ref(fg_path)['sha256'],
                          psd_parent=dict(mode='partition', psd=ref(psd_copy),
                                          hidden=[dict(index=0, path='Root / bg',
                                                       reason='flat_background')]))
            recipe_path = out / 'ownership.json'
            recipe_path.write_text(json.dumps(recipe))

            split = split_from_psd(fg, psd_copy, [PsdPartSpec('figure', (1,), 0)],
                                   auto_exclude_overlays=True, defringe=False)
            piece_path = out / 'figure.png'
            Image.fromarray(split.rgba['figure']).save(piece_path)
            rows = [dict(name='figure', drawOrder=0, enabled=True, canvasLayer=dict(
                image=str(piece_path), sha256=ref(piece_path)['sha256'],
                provenance=dict(operation='psd-native-layer', psd_indices=[1],
                                psd_paths=['Root / figure'],
                                source_asset_sha256=ref(fg_path)['sha256'],
                                result_asset_sha256=ref(piece_path)['sha256'],
                                ownership=ref(recipe_path))))]
            rows_path = out / 'candidate-parts.json'
            rows_path.write_text(json.dumps(rows))
            policy = self.validate_rows(rows_path, out)
            self.assertFalse(policy['passed'])


class PolygonScaleDeclarationTests(unittest.TestCase):
    """Anatomy/island polygon frames must be declared, never defaulted."""

    def _fixture(self, directory, *, polygon_scale=None):
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        bg = np.zeros((48, 64, 4), np.uint8)
        bg[:] = [14, 18, 24, 255]
        fig = np.zeros_like(bg)
        fig[8:40, 12:52] = [200, 120, 80, 255]
        psd = PSDImage.new('RGBA', (64, 48), color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(bg), psd, name='bg')
        PixelLayer.frompil(Image.fromarray(fig), psd, name='figure')
        psd_path = directory / 'artist.psd'
        psd.save(psd_path)
        xs = list(range(12, 52))
        ys = [24 + int(6 * np.sin((x - 12) / 39 * np.pi)) for x in xs]
        arc = list(zip(xs, ys))
        top = [(12, 0), (52, 0)] + list(reversed(arc))
        bottom = arc + [(52, 48), (12, 48)]
        spec = {'version': 1, 'parts': [
            {'id': 'body', 'psd_indices': [1], 'draw_order': 0,
             'anatomy': {'members': {'torso': [top], 'legs': [bottom]}}}]}
        if polygon_scale is not None:
            spec['polygon_scale'] = polygon_scale
        spec_path = directory / 'spec.json'
        spec_path.write_text(json.dumps(spec))
        return prepare_zero_canvas, psd_path, spec_path

    def test_missing_polygon_scale_fails_closed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prepare, psd_path, spec_path = self._fixture(directory)
            with self.assertRaises(ValueError) as ctx:
                prepare(psd_path, spec_path, directory / 'out')
            self.assertIn('polygon_scale', str(ctx.exception))

    def test_islands_also_require_the_declaration(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prepare, psd_path, spec_path = self._fixture(directory)
            spec = json.loads(spec_path.read_text())
            part = spec['parts'][0]
            part['islands'] = {'members': ['left', 'right']}
            del part['anatomy']
            spec_path.write_text(json.dumps(spec))
            with self.assertRaises(ValueError) as ctx:
                prepare(psd_path, spec_path, directory / 'out')
            self.assertIn('polygon_scale', str(ctx.exception))

    def test_declared_full_resolution_frame_prepares(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prepare, psd_path, spec_path = self._fixture(directory, polygon_scale=1.0)
            report = prepare(psd_path, spec_path, directory / 'out')
            self.assertTrue(report['rest_difference_pass'])

    def test_malformed_polygon_scale_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prepare, psd_path, spec_path = self._fixture(directory, polygon_scale='auto')
            with self.assertRaises(ValueError):
                prepare(psd_path, spec_path, directory / 'out')

    def test_full_resolution_annotations_on_capped_frame_prepare(self):
        """polygon_scale=1.0 annotations stay legal when the output frame is
        downscaled below the PSD: the coordinate frame remaps, the output size
        follows even_work_size/long_edge — never the polygon declaration."""
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bg = np.zeros((96, 128, 4), np.uint8)
            bg[:] = [14, 18, 24, 255]
            fig = np.zeros_like(bg)
            fig[16:80, 24:104] = [200, 120, 80, 255]
            psd = PSDImage.new('RGBA', (128, 96), color=(0, 0, 0, 0))
            PixelLayer.frompil(Image.fromarray(bg), psd, name='bg')
            PixelLayer.frompil(Image.fromarray(fig), psd, name='figure')
            psd_path = directory / 'artist.psd'
            psd.save(psd_path)
            xs = list(range(24, 104))
            ys = [48 + int(12 * np.sin((x - 24) / 79 * np.pi)) for x in xs]
            arc = list(zip(xs, ys))
            top = [(24, 0), (104, 0)] + list(reversed(arc))
            bottom = arc + [(104, 96), (24, 96)]
            spec = {'version': 1, 'polygon_scale': 1.0, 'parts': [
                {'id': 'body', 'psd_indices': [1], 'draw_order': 0,
                 'anatomy': {'members': {'torso': [top], 'legs': [bottom]}}}]}
            spec_path = directory / 'spec.json'
            spec_path.write_text(json.dumps(spec))
            import src.pipeline.psd_zero_canvas as zc
            original_cap = zc.MAX_EDGE_PX
            try:
                zc.MAX_EDGE_PX = 64  # simulate the 4096px cap on a small PSD
                report = prepare_zero_canvas(psd_path, spec_path, directory / 'out', long_edge=64)
            finally:
                zc.MAX_EDGE_PX = original_cap
            self.assertLessEqual(max(report['work_size']), 64)
            self.assertTrue(report['rest_difference_pass'])
            torso = np.asarray(Image.open(directory / 'out/native/torso.png'))
            legs = np.asarray(Image.open(directory / 'out/native/legs.png'))
            torso_px = int((torso[..., 3] > 0).sum())
            legs_px = int((legs[..., 3] > 0).sum())
            self.assertGreater(min(torso_px, legs_px), 100,
                               'remapped members must not be corner scraps: {} {}'.format(torso_px, legs_px))

    def test_pure_layer_specs_need_no_declaration(self):
        import tempfile
        from src.pipeline.psd_zero_canvas import prepare_zero_canvas
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bg = np.zeros((48, 64, 4), np.uint8)
            bg[:] = [14, 18, 24, 255]
            fig = np.zeros_like(bg)
            fig[8:40, 12:52] = [200, 120, 80, 255]
            psd = PSDImage.new('RGBA', (64, 48), color=(0, 0, 0, 0))
            PixelLayer.frompil(Image.fromarray(bg), psd, name='bg')
            PixelLayer.frompil(Image.fromarray(fig), psd, name='figure')
            psd_path = directory / 'artist.psd'
            psd.save(psd_path)
            spec_path = directory / 'spec.json'
            spec_path.write_text(json.dumps({'version': 1, 'parts': [
                {'id': 'backdrop', 'psd_indices': [0], 'draw_order': 0},
                {'id': 'body', 'psd_indices': [1], 'draw_order': 1}]}))
            report = prepare_zero_canvas(psd_path, spec_path, directory / 'out')
            self.assertTrue(report['rest_difference_pass'])

class RemovedLayersSpecTests(unittest.TestCase):
    def _write_spec(self, tmp, extra):
        spec = {'version': 1, 'parts': [{'id': 'body', 'psd_indices': [1]}]}
        spec.update(extra)
        p = Path(tmp) / 'spec.json'
        p.write_text(json.dumps(spec))
        return p

    def test_removed_layers_requires_approval(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            spec = self._write_spec(tmp, {'removed_layers': [{'index': 2, 'reason': 'user_removed', 'approval': ''}]})
            with self.assertRaises(ValueError):
                load_spec(spec)

    def test_removed_layers_valid(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            spec = self._write_spec(tmp, {'removed_layers': [{'index': 2, 'reason': 'user_removed', 'approval': 'user batch approval'}]})
            data, parts = load_spec(spec)
            self.assertEqual(data['removed_layers'][0]['index'], 2)

    def test_removed_layers_wrong_reason_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            spec = self._write_spec(tmp, {'removed_layers': [{'index': 2, 'reason': 'manual_exclude', 'approval': 'x'}]})
            with self.assertRaises(ValueError):
                load_spec(spec)


if __name__ == '__main__':
    unittest.main()
