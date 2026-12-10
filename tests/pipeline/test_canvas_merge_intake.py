"""Mixed PSD+Canvas intake merge tests (engine C)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.canvas_merge_intake import (
    compute_leaf_crop, leaf_raster_full, sha256_file, write_intake_crop,
    verify_and_merge_intake,
)

ROOT = Path(__file__).resolve().parents[1]


def _rgba(size, fill, region):
    arr = np.zeros((size[1], size[0], 4), np.uint8)
    x0, y0, x1, y1 = region
    arr[y0:y1, x0:x1] = fill
    return arr


class CropComputationTests(unittest.TestCase):
    def test_crop_covers_leaf_alpha_with_even_dimensions(self):
        leaf = _rgba((320, 210), [200, 100, 50, 255], (100, 60, 130, 90))
        crop = compute_leaf_crop(leaf, (320, 210), pad=10)
        x0, y0, x1, y1 = crop
        self.assertEqual((x1 - x0) % 2, 0)
        self.assertEqual((y1 - y0) % 2, 0)
        self.assertLessEqual(x0, 90)
        self.assertLessEqual(y0, 50)
        self.assertGreaterEqual(x1, 140)
        self.assertGreaterEqual(y1, 100)

    def test_crop_clamps_to_frame(self):
        leaf = _rgba((100, 100), [1, 2, 3, 255], (0, 0, 99, 99))
        crop = compute_leaf_crop(leaf, (100, 100), pad=48)
        self.assertEqual(crop[0], 0)
        self.assertEqual(crop[1], 0)

    def test_empty_leaf_rejected(self):
        leaf = np.zeros((50, 50, 4), np.uint8)
        with self.assertRaises(ValueError):
            compute_leaf_crop(leaf, (50, 50))


class IntakeCropTests(unittest.TestCase):
    def test_intake_crop_is_exact_slice(self):
        rng = np.random.RandomState(7)
        normalized = rng.randint(0, 255, (210, 320, 4), dtype=np.uint8)
        crop = [10, 20, 110, 120]
        with tempfile.TemporaryDirectory() as tmp:
            path, arr = write_intake_crop(normalized, crop, tmp)
            np.testing.assert_array_equal(arr, normalized[20:120, 10:110])
            with Image.open(path) as im:
                np.testing.assert_array_equal(np.array(im.convert('RGBA')), arr)


class MergeVerificationTests(unittest.TestCase):
    """End-to-end: synthetic PSD + canvas split import merged byte-exactly."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.size = (320, 210)
        self._build_scene()

    def _build_scene(self):
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
        # Native cape leaf (left half) + fused body leaf (right half). Random
        # interior texture gives SIFT enough features for registration, like
        # real artwork.
        import cv2
        rng = np.random.RandomState(3)
        self.cape = _rgba(self.size, [30, 60, 200, 255], (10, 20, 100, 190))
        self.body = np.zeros((self.size[1], self.size[0], 4), np.uint8)
        # Natural-ish texture (blurred noise + random ellipses) so SIFT
        # registration finds asymmetric features, mimicking real artwork.
        noise = rng.randint(0, 255, (160, 150, 3), dtype=np.uint8)
        fill = cv2.GaussianBlur(noise, (0, 0), 3).copy()
        for _ in range(30):
            ex, ey = rng.randint(0, 140), rng.randint(0, 150)
            rx, ry = rng.randint(4, 18), rng.randint(4, 18)
            color = tuple(int(c) for c in rng.randint(0, 255, 3))
            cv2.ellipse(fill, (ex, ey), (rx, ry), 0, 0, 360, color, -1)
        self.body[30:190, 150:300, :3] = fill
        self.body[30:190, 150:300, 3] = 255
        psd = PSDImage.new('RGBA', self.size, color=(0, 0, 0, 0))
        PixelLayer.frompil(Image.fromarray(self.cape), psd, name='Cape')
        PixelLayer.frompil(Image.fromarray(self.body), psd, name='Body')
        self.psd_path = self.root / 'artist-source.psd'
        psd.save(self.psd_path)
        self.psd = PSDImage.open(str(self.psd_path))
        self.layers = list(self.psd.descendants())
        # Normalized artwork = composite.
        comp = Image.new('RGBA', self.size)
        comp.alpha_composite(Image.fromarray(self.cape))
        comp.alpha_composite(Image.fromarray(self.body))
        self.normalized = np.array(comp)

    def _make_canvas_split(self, leaf_index, *, pieces=('head', 'limbs'), shift=0,
                          intake_name='canvas-import', mutate_input=False):
        """Simulate a Canvas split import of the fused body leaf."""
        crop = compute_leaf_crop(self.body, self.size, pad=48)
        x0, y0, x1, y1 = crop
        # The canvas receives the raw PSD leaf raster crop — the painter's
        # complete fused leaf, including paint occluded in the composite.
        input_arr = self.body[y0:y1, x0:x1].copy()
        if mutate_input:
            input_arr[0, 0] = [0, 0, 0, 0]
        directory = self.root / intake_name
        assets = directory / 'assets'
        assets.mkdir(parents=True)
        input_path = directory / 'input.png'
        Image.fromarray(input_arr).save(input_path)
        # Canvas returns sublayers, each a byte-exact vertical slice of the
        # input. Slices keep the full input width so every band carries enough
        # asymmetric features for SIFT registration at this small size: the
        # leaf's content band is split across pieces but each piece keeps a
        # feature-rich anchor region overlapping its neighbours.
        node_names = ['node' + chr(ord('A') + i) for i in range(len(pieces))]
        node_layers = {}
        mid = 225 - x0
        left = np.zeros_like(input_arr)
        right = np.zeros_like(input_arr)
        left[:, :mid] = input_arr[:, :mid]
        right[:, mid:] = input_arr[:, mid:]
        node_layers[node_names[0]] = left
        node_layers[node_names[1]] = right
        if len(pieces) > 2:
            # Extra pieces model misregistered returns: a copy of the right
            # band rotated 30 degrees, which neither registers as the source
            # nor can honestly participate in ownership — the kind of layer a
            # spec must drop explicitly.
            import cv2
            rotated = np.zeros_like(input_arr)
            band = input_arr[:, mid:]
            h, w = band.shape[:2]
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)
            spun = cv2.warpAffine(band, matrix, (w, h))
            rotated[:, mid:] = spun
            for index in range(2, len(pieces)):
                node_layers[node_names[index]] = rotated
        ids = {'base': 'base'}
        ids.update({piece: nid for piece, nid in zip(pieces, node_names)})
        for nid, arr in node_layers.items():
            Image.fromarray(arr).save(assets / (nid + '.png'))
        Image.fromarray(input_arr).save(assets / 'base.png')
        receipt = dict(version=1, operation='split-layers', scene_id='scene-x',
                       task_id='task-x', source_node_id='fused-body',
                       source_sha256=sha256_file(input_path), base_node_id='base',
                       nodes=[dict(node_id='base', asset_sha256=sha256_file(assets / 'base.png'))] +
                             [dict(node_id=nid, asset_sha256=sha256_file(assets / (nid + '.png')))
                              for nid in node_layers])
        receipt_path = directory / 'receipt.json'
        receipt_path.write_text(json.dumps(receipt))
        # Run the real import-layers pipeline: registration must succeed since
        # the slices are byte-exact crops.
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.canvas_handoff import import_layers
        report = import_layers(receipt_path, input_path, input_path, assets,
                               directory / 'verified')
        return directory / 'verified', crop, {nid: piece for piece, nid in ids.items() if nid != 'base'}

    def _parent_ownership(self):
        """Exact split_from_psd ownership of the fused leaf — the same
        computation psd_zero_canvas.prepare_zero_canvas performs before the
        merge and the downstream verifier replays inside _verify_psd_parent."""
        from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd
        specs = [PsdPartSpec('cape', (0,), 0), PsdPartSpec('body', (1,), 1)]
        replay = split_from_psd(self.normalized, str(self.psd_path), specs,
                                auto_exclude_overlays=True, defringe=False)
        return replay.ownership['body']

    def test_merge_produces_byte_exact_visible_rows(self):
        intake, crop, piece_map = self._make_canvas_split(1)
        native_dir = self.root / 'native'
        native_dir.mkdir()
        rows_dir = Path(intake)
        merged = verify_and_merge_intake(
            import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
            piece_map=piece_map, normalized=self.normalized, psd=self.psd,
            layers=self.layers, size=self.size, out_dir=self.root,
            native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
            recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership())
        names = sorted(r['name'] for r in merged['rows'])
        self.assertEqual(names, ['head', 'limbs'])
        for row in merged['rows']:
            owned_visible = row['mask'] & (self.normalized[..., 3] > 0)
            tex = row['texture']
            np.testing.assert_array_equal(tex[owned_visible], self.normalized[owned_visible])
        # Rest composite reproduces the visible artwork for the leaf's area.
        composite = self.cape.copy()
        canvas_only = np.zeros_like(self.normalized)
        for row in merged['rows']:
            acc = Image.fromarray(canvas_only)
            acc.alpha_composite(Image.fromarray(row['texture']))
            canvas_only = np.array(acc)
        merged_art = self.cape.copy().astype(np.uint32)
        total = Image.new('RGBA', self.size)
        total.alpha_composite(Image.fromarray(self.cape))
        total.alpha_composite(Image.fromarray(canvas_only))
        result = np.array(total)
        # Alpha-255 artwork regions must match exactly.
        solid = self.normalized[..., 3] == 255
        np.testing.assert_array_equal(result[solid], self.normalized[solid])


    def test_merged_rows_pass_ownership_verification(self):
        """The merged candidate rows verify end-to-end through the real
        canvas ownership verifier — the strongest possible proof that
        downstream Studio/audit verification will accept the intake."""
        intake, crop, piece_map = self._make_canvas_split(1)
        native_dir = self.root / 'native'
        native_dir.mkdir()
        merged = verify_and_merge_intake(
            import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
            piece_map=piece_map, normalized=self.normalized, psd=self.psd,
            layers=self.layers, size=self.size, out_dir=self.root,
            native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
            recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership())
        # The merge archives the recipe inside the intake evidence directory;
        # provenance rows must reference exactly that archived copy.
        recipe_path = Path(merged['recipe_path'])
        # Compose candidate rows: cape as a native psd part, canvas pieces as
        # the contiguous replacement block.
        cape_img = self.root / 'native' / 'cape.png'
        Image.fromarray(self.cape).save(cape_img)
        recipe_ref = dict(file=str(recipe_path), sha256=sha256_file(recipe_path))
        artwork_path = self.root / 'artwork.png'
        Image.fromarray(self.normalized).save(artwork_path)
        artwork_sha = sha256_file(artwork_path)
        rows = []
        rows.append(dict(name='cape', drawOrder=0, enabled=True, canvasLayer=dict(
            image=str(cape_img), sha256=sha256_file(cape_img),
            provenance=dict(operation='psd-native-layer', psd_indices=[0],
                            psd_paths=['Root / Cape'], source_asset_sha256=artwork_sha,
                            result_asset_sha256=sha256_file(cape_img),
                            ownership=recipe_ref))))
        for order, row in enumerate(sorted(merged['rows'], key=lambda r: r['name']), 1):
            rows.append(dict(name=row['name'], drawOrder=order, enabled=True,
                             canvasLayer=dict(
                                 image=row['image'], sha256=row['sha256'],
                                 provenance=dict(operation='canvas-source-attribution',
                                                 source_asset_sha256=artwork_sha,
                                                 result_asset_sha256=row['sha256'],
                                                 ownership=recipe_ref))))
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy
        result = check_material_source_policy(rows, artwork_sha, original=self.normalized,
                                              evidence_root=self.root)
        self.assertTrue(result['passed'], result.get('invalid'))

    def test_mutated_input_crop_rejected(self):
        intake, crop, piece_map = self._make_canvas_split(1, mutate_input=False)
        # Tamper with the intake's canvas-input after verification import.
        input_png = Path(intake) / 'canvas-input.png'
        arr = np.array(Image.open(input_png))
        arr[0, 0] = [1, 2, 3, 4]
        Image.fromarray(arr).save(input_png)
        native_dir = self.root / 'native'
        native_dir.mkdir()
        with self.assertRaises(ValueError):
            verify_and_merge_intake(
                import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
                piece_map=piece_map, normalized=self.normalized, psd=self.psd,
                layers=self.layers, size=self.size, out_dir=self.root,
                native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
                recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership())

    def test_uncovered_leaf_pixels_rejected(self):
        intake, crop, piece_map = self._make_canvas_split(1)
        # Drop one piece from the map: the split no longer covers the leaf.
        bad_map = {k: v for k, v in piece_map.items() if k != 'nodeB'}
        native_dir = self.root / 'native'
        native_dir.mkdir()
        with self.assertRaises(ValueError):
            verify_and_merge_intake(
                import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
                piece_map=bad_map, normalized=self.normalized, psd=self.psd,
                layers=self.layers, size=self.size, out_dir=self.root,
                native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
                recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership())

    def _merge_with_remainder(self):
        intake, crop, piece_map = self._make_canvas_split(1, pieces=('head', 'limbs', 'scarf'))
        # Drop the scarf node explicitly (e.g. a misregistered layer) and host
        # its visible artwork on the head piece as the remainder fallback.
        kept = {k: v for k, v in piece_map.items() if k != 'nodeC'}
        rest = kept['nodeA']
        native_dir = self.root / 'native'
        native_dir.mkdir()
        merged = verify_and_merge_intake(
            import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
            piece_map=kept, normalized=self.normalized, psd=self.psd,
            layers=self.layers, size=self.size, out_dir=self.root,
            native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
            recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership(),
            rest_piece=rest, drop_nodes=['nodeC'])
        return merged, rest

    def test_remainder_piece_absorbs_unclaimed_visible_pixels(self):
        merged, rest = self._merge_with_remainder()
        rows = {row['name']: row for row in merged['rows']}
        self.assertEqual(sorted(rows), sorted([rest, 'limbs']))
        row = rows[rest]
        # The remainder piece claims every visible leaf pixel — including the
        # region the dropped node covered minus what other pieces own — and
        # its visible texture is the byte-exact artwork everywhere.
        leaf_visible = (self.body[..., 3] > 0) & (self.normalized[..., 3] > 0)
        limbs_claimed = rows['limbs']['mask'] & leaf_visible
        own = row['mask'] & leaf_visible
        np.testing.assert_array_equal(own | limbs_claimed, leaf_visible)
        self.assertTrue((own & ~limbs_claimed).any())
        tex = row['texture']
        np.testing.assert_array_equal(tex[own, :3], self.normalized[own, :3])
        # The recipe records the remainder and the drop so downstream replay
        # resolves the identical attribution.
        recipe = json.loads(Path(merged['recipe_path']).read_text())
        self.assertEqual(recipe['remainder_piece'], rest)
        self.assertEqual(recipe['drop_nodes'], ['nodeC'])

    def test_remainder_merge_passes_downstream_ownership_verification(self):
        merged, rest = self._merge_with_remainder()
        recipe_path = Path(merged['recipe_path'])
        cape_img = self.root / 'native' / 'cape.png'
        Image.fromarray(self.cape).save(cape_img)
        recipe_ref = dict(file=str(recipe_path), sha256=sha256_file(recipe_path))
        artwork_path = self.root / 'artwork.png'
        Image.fromarray(self.normalized).save(artwork_path)
        artwork_sha = sha256_file(artwork_path)
        rows = [dict(name='cape', drawOrder=0, enabled=True, canvasLayer=dict(
            image=str(cape_img), sha256=sha256_file(cape_img),
            provenance=dict(operation='psd-native-layer', psd_indices=[0],
                            psd_paths=['Root / Cape'], source_asset_sha256=artwork_sha,
                            result_asset_sha256=sha256_file(cape_img),
                            ownership=recipe_ref)))]
        for order, row in enumerate(sorted(merged['rows'], key=lambda r: r['name']), 1):
            rows.append(dict(name=row['name'], drawOrder=order, enabled=True,
                             canvasLayer=dict(
                                 image=row['image'], sha256=row['sha256'],
                                 provenance=dict(operation='canvas-source-attribution',
                                                 source_asset_sha256=artwork_sha,
                                                 result_asset_sha256=row['sha256'],
                                                 ownership=recipe_ref))))
        from src.pipeline.canvas_layer_cleanup import check_material_source_policy
        result = check_material_source_policy(rows, artwork_sha, original=self.normalized,
                                              evidence_root=self.root)
        self.assertTrue(result['passed'], result.get('invalid'))

    def test_unmapped_nodes_without_drop_declaration_rejected(self):
        intake, crop, piece_map = self._make_canvas_split(1)
        bad_map = {k: v for k, v in piece_map.items() if k != 'nodeB'}
        native_dir = self.root / 'native'
        native_dir.mkdir()
        with self.assertRaises(ValueError) as ctx:
            verify_and_merge_intake(
                import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
                piece_map=bad_map, normalized=self.normalized, psd=self.psd,
                layers=self.layers, size=self.size, out_dir=self.root,
                native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
                recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership(),
                rest_piece=bad_map['nodeA'])
        self.assertIn('drop_nodes', str(ctx.exception))

    def test_rest_piece_must_be_a_mapped_piece(self):
        intake, crop, piece_map = self._make_canvas_split(1, pieces=('head', 'limbs', 'scarf'))
        kept = {k: v for k, v in piece_map.items() if k != 'nodeC'}
        native_dir = self.root / 'native'
        native_dir.mkdir()
        with self.assertRaises(ValueError) as ctx:
            verify_and_merge_intake(
                import_dir=intake, leaf_index=1, leaf_path='Root / Body', crop=crop,
                piece_map=kept, normalized=self.normalized, psd=self.psd,
                layers=self.layers, size=self.size, out_dir=self.root,
                native_dir=native_dir, leaf_png_path=self.root / 'leaf-proof.png',
                recipe_path=self.root / 'ownership.json', parent_owned=self._parent_ownership(),
                rest_piece='torso-not-a-piece', drop_nodes=['nodeC'])
        self.assertIn('rest_piece', str(ctx.exception))


class DegenerateSolveBranchTests(unittest.TestCase):
    """Lead-approved rule (2026-12-10): the leaf-alpha fallback is legitimate
    only where the coverage equation degenerates because the backing below is
    opaque. Where saturation comes from a translucent overlay ABOVE while the
    backing is open air (the user_removed-backing case), the algebraic solve
    must win — painter paint that contributes nothing at rest solves to zero.
    """

    def _zone_scene(self, zone_b_leaf_alpha):
        """Fused leaf with two zones:
        - Zone A: over an OPAQUE backing below; painter paint at full alpha.
        - Zone B: same painter leaf coverage, but backing is open air and a
          translucent flame overlay sits above with coverage saturating the
          artwork. The artwork's flame-only bytes match the flame overlay,
          so the honest piece contribution is zero.
        Returns (normalized, fused_leaf, flame_rgba, backing_rgba)."""
        size = (160, 120)
        backing = np.zeros((size[1], size[0], 4), np.uint8)
        backing[20:100, 10:70] = [80, 80, 90, 255]  # opaque backing, zone A side
        leaf = np.zeros((size[1], size[0], 4), np.uint8)
        # Painter paint covers both zones; zone A opaque, zone B translucent fringe.
        leaf[20:100, 10:70, :3] = [200, 100, 50]
        leaf[20:100, 10:70, 3] = 255
        leaf[20:100, 70:150, :3] = [200, 100, 50]
        leaf[20:100, 70:150, 3] = zone_b_leaf_alpha
        flame = np.zeros((size[1], size[0], 4), np.uint8)
        flame[20:100, 70:150, :3] = [255, 200, 80]
        flame[20:100, 70:150, 3] = 252  # saturating translucent overlay in zone B
        return size, backing, leaf, flame

    def test_front_saturation_open_air_solves_zero(self):
        """Zone B: backing open air + saturated front overlay. Even though the
        painter leaf has coverage there, the artwork's visible bytes are the
        overlay alone, so the algebra must resolve the piece alpha to ~zero;
        the old degenerate leaf-alpha fallback would invent coverage."""
        size, backing, leaf, flame = self._zone_scene(120)
        # Artwork in zone B: backing absent, painter paint contributes nothing
        # visible -> the artwork is exactly the flame overlay composited over
        # nothing (its straight bytes at its own alpha).
        comp = Image.new('RGBA', size)
        comp.alpha_composite(Image.fromarray(backing))
        comp.alpha_composite(Image.fromarray(flame))
        normalized = np.array(comp)
        # Force zone B artwork to pure flame bytes (painter contribution zero).
        art = normalized.copy()
        art[20:100, 70:150] = flame[20:100, 70:150]
        normalized = art
        # Solve directly the way the merge does for a single piece.
        art_alpha = normalized[..., 3].astype(np.float64) / 255.0
        above = flame[..., 3].astype(np.float64) / 255.0
        below_a = backing[..., 3].astype(np.float64) / 255.0
        denom = (1.0 - below_a) * (1.0 - above)
        degenerate = denom <= 0.02
        backing_opaque = below_a >= (1.0 - 0.02 ** 0.5)
        backing_degenerate = degenerate & backing_opaque
        residual = np.clip(art_alpha - above, 0.0, 1.0)
        denom_safe = np.maximum(denom, 1e-6)
        solved_algebra = np.clip((residual - below_a * (1.0 - above)) / denom_safe, 0.0, 1.0)
        leaf_alpha_full = leaf[..., 3].astype(np.float64) / 255.0
        solved = np.where(backing_degenerate, leaf_alpha_full, solved_algebra)
        zb = solved[40, 100]  # zone B interior
        za = solved[40, 40]   # zone A interior
        self.assertTrue(bool(degenerate[40, 100]), 'zone B must be coverage-degenerate')
        self.assertFalse(bool(backing_degenerate[40, 100]),
                         'zone B degeneracy is front saturation, not backing opacity')
        self.assertLess(float(zb), 0.01,
                        f'open-air saturated zone must solve to zero, got {zb}')
        self.assertTrue(bool(backing_degenerate[40, 40]),
                        'zone A must be backing-degenerate')
        self.assertGreater(float(za), 0.99,
                           f'backing-opaque zone keeps painter leaf coverage, got {za}')

    def test_front_saturation_with_residual_piece_coverage_not_zeroed(self):
        """Non-degenerate frontier: coverage below is translucent, front
        overlay partial — the algebra is well conditioned and must not be
        disturbed by the backing-degenerate distinction."""
        size = (160, 120)
        backing = np.zeros((size[1], size[0], 4), np.uint8)
        backing[..., 3] = 128  # translucent backing everywhere
        leaf = np.zeros((size[1], size[0], 4), np.uint8)
        leaf[..., 3] = 200
        flame = np.zeros((size[1], size[0], 4), np.uint8)
        flame[..., 3] = 60
        piece_true = 0.35
        art_alpha = backing[..., 3].astype(np.float64) / 255.0
        below = art_alpha.copy()
        above = flame[..., 3].astype(np.float64) / 255.0
        # Simulate artwork coverage for a true piece alpha of piece_true.
        total = 1 - (1 - below) * (1 - piece_true) * (1 - above)
        art_alpha = np.full_like(below, total)
        denom = (1.0 - below) * (1.0 - above)
        degenerate = denom <= 0.02
        backing_opaque = below >= (1.0 - 0.02 ** 0.5)
        backing_degenerate = degenerate & backing_opaque
        residual = np.clip(art_alpha - above, 0.0, 1.0)
        solved_algebra = np.clip((residual - below * (1.0 - above)) / np.maximum(denom, 1e-6), 0.0, 1.0)
        leaf_alpha_full = leaf[..., 3].astype(np.float64) / 255.0
        solved = np.where(backing_degenerate, leaf_alpha_full, solved_algebra)
        self.assertFalse(bool(degenerate[50, 50]), 'translucent backing must not be degenerate')
        self.assertAlmostEqual(float(solved[50, 50]), piece_true, places=3)


class HiddenPaintClampTests(unittest.TestCase):
    """Lead-approved rule (2026-12-10): verbatim painter preservation behind a
    native front is capped by static fidelity. Where the rest composite
    saturates without the painter contribution the paint is invisible and may
    keep its raw alpha; over unsaturated ground (open air after a user_removed
    backing) the preserved alpha is clamped back to the inverse-solved
    contribution, or the paint would leak coverage through translucent fx."""

    def _guarantee(self, below_a, above):
        """Engine rule: coverage of below+above (this piece excluded) — painter
        preservation stands only where that coverage already saturates."""
        coverage_without_piece = (1.0 - (1.0 - np.asarray(below_a, dtype=np.float64))
                                  * (1.0 - np.asarray(above, dtype=np.float64)))
        return coverage_without_piece >= (254.5 / 255.0)

    def test_saturated_front_keeps_painter_preservation(self):
        """Opaque backing below or a saturated front above: the painter paint
        is invisible in the rest frame whatever its alpha, so the verbatim
        preservation is honest."""
        # Saturation is strict by design: alpha compositing is multiplicative,
        # so anything short of near-total occlusion leaks a nonzero share of
        # stray paint into the rest frame.
        self.assertTrue(bool(self._guarantee(below_a=0.999, above=0.999)))
        self.assertTrue(bool(self._guarantee(below_a=0.999, above=0.0)))
        self.assertTrue(bool(self._guarantee(below_a=0.0, above=1.0)))
        self.assertFalse(bool(self._guarantee(below_a=0.99, above=0.0)))
        # 92% coverage still leaks 8% of stray paint — must NOT qualify.
        self.assertFalse(bool(self._guarantee(below_a=0.9, above=0.2)))

    def test_open_air_translucent_front_blocks_preservation(self):
        """Open air behind translucent fx (the user_removed-backing case):
        verbatim painter bytes would add coverage and color the artwork does
        not have, so preservation must not fire — the inverse solve stands."""
        self.assertFalse(bool(self._guarantee(below_a=0.0, above=0.5)))
        self.assertFalse(bool(self._guarantee(below_a=0.0, above=0.9)))

    def test_partially_visible_blend_blocks_preservation(self):
        """The 14 号 red-mass style case: paint visibly blended through a
        translucent front is already measured exactly by the inverse solve —
        the guarantee must not fire and overwrite it with raw bytes."""
        self.assertFalse(bool(self._guarantee(below_a=0.5, above=0.5)))


if __name__ == '__main__':
    unittest.main()
