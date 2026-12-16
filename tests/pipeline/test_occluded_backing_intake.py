"""Occluded-backing intake contract: merge domain, replay identity, fail-closed."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def _write_rgba(path, arr):
    Image.fromarray(arr.astype(np.uint8)).save(path)
    return path


def _make_run(root, w=256, h=256):
    """Rear piece hidden behind an opaque front cover in the occluded zone."""
    run = root / 'zero-canvas'
    run.mkdir(parents=True)
    (run / 'native').mkdir()

    original = np.zeros((h, w, 4), np.uint8)
    original[:, :] = (30, 30, 40, 255)  # fully opaque artwork everywhere

    rear = np.zeros((h, w, 4), np.uint8)
    rear[100:200, 100:118] = (200, 120, 80, 255)  # rear part body; the occluded zone x120-150 is left empty for backing

    front = np.zeros((h, w, 4), np.uint8)
    front[80:220, 120:190] = (60, 90, 160, 255)   # opaque cover over the rear's right side

    shadow = np.zeros((h, w, 4), np.uint8)
    shadow[230:250, 100:200] = (20, 20, 20, 255)

    # composite-independent: textures are independent material, not derived from the artwork
    _write_rgba(run / 'psd-foreground.png', original)
    _write_rgba(run / 'native' / 'rear.png', rear)
    _write_rgba(run / 'native' / 'front.png', front)
    _write_rgba(run / 'native' / 'shadow.png', shadow)

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    def entry(name, order):
        path = (run / 'native' / (name + '.png')).resolve()
        return {
            'name': name, 'drawOrder': order, 'enabled': True,
            'canvasLayer': {'image': str(path), 'sha256': sha(path),
                            'provenance': {'operation': 'psd-native-layer',
                                           'source_asset_sha256': 'a' * 64,
                                           'result_asset_sha256': sha(path)}},
        }
    rows = [entry('shadow', 0), entry('rear', 1), entry('front', 2)]
    (run / 'candidate-parts.json').write_text(json.dumps(rows))
    return run


def _make_edit(run, w=256, h=256):
    """An 'AI edit' that fills the occluded zone with skin-tone backing paint.

    Built directly in the crop frame so registration is exact (scale 1).
    """
    x, y, cw, ch = 60, 60, 160, 160
    # a real AI edit preserves visible crop content and only repaints the
    # occluded zone; mirror that so SIFT registration has truthful features.
    original = np.asarray(Image.open(run / 'psd-foreground.png').convert('RGBA'))
    edit = original[y:y + ch, x:x + cw].copy()
    # texture the crop with deterministic features first (the flat test artwork
    # alone has no keypoints)
    rng = np.random.RandomState(7)
    yy, xx = np.mgrid[0:edit.shape[0], 0:edit.shape[1]]
    checker = ((xx // 7 + yy // 7) % 2 * 90 - 45).astype(np.int16)
    noise = rng.randint(-40, 40, edit[..., :3].shape, dtype=np.int16) + checker[..., None]
    textured = np.clip(edit[..., :3].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    edit[..., :3] = textured
    # persist the SAME textured artwork as the run source so registration matches
    artwork = original.copy()
    artwork[y:y + ch, x:x + cw, :3] = textured
    Image.fromarray(artwork).save(run / 'psd-foreground.png')
    ys, xs = np.mgrid[0:ch, 0:cw]
    world_x = xs + x
    world_y = ys + y
    zone = (world_x >= 120) & (world_x < 150) & (world_y >= 100) & (world_y < 200)
    edit[zone] = (210, 150, 110, 255)
    path = run / 'edit.png'
    Image.fromarray(edit).save(path)

    mask = np.zeros((h, w), np.uint8)
    mask[100:200, 120:150] = 255
    mask_path = run / 'mask.png'
    Image.fromarray(mask).save(mask_path)
    return path, mask_path, (x, y, cw, ch)


class IntakeContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='occbacking-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def ingest(self, run, edit, mask, bbox, **kw):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import ingest_occluded_backing
        return ingest_occluded_backing(run, 'rear', edit, mask, crop_bbox=bbox, **kw)

    def test_merge_only_inside_mask_and_replay_identical(self):
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        stats = self.ingest(run, edit, mask, bbox, check_out=run / 'check.jpg')
        self.assertGreater(stats['patched_px'], 0)

        tex = np.asarray(Image.open(run / 'native' / 'rear.png').convert('RGBA'))
        backing = np.asarray(Image.open(run / 'occluded-backing' / 'rear' / 'backing.png').convert('RGBA'))
        bm = backing[..., 3] > 0
        # every backing pixel landed inside the texture
        self.assertTrue(np.array_equal(tex[bm], backing[bm]))
        # nothing outside the mask changed: original rear texture only had x<150 paint at y100-200 x100-150
        outside = ~(mask_arr := np.asarray(Image.open(mask).convert('L')) == 255)
        pre = np.zeros((256, 256, 4), np.uint8)
        pre[100:200, 100:118] = (200, 120, 80, 255)
        self.assertTrue(np.array_equal(tex[outside], pre[outside]))

        # replay produces byte-identical patch bytes
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.canvas_occluded_backing import replay_occluded_backing
        from src.pipeline.occluded_backing_intake import backing_record
        original = np.asarray(Image.open(run / 'psd-foreground.png').convert('RGBA'))
        rec = backing_record(run, 'rear')
        patch = replay_occluded_backing(rec, 'rear', frozenset(), original,
                                        root=run, hashes={})
        both = (patch[..., 3] > 0) | bm
        self.assertTrue(np.array_equal(patch[both], backing[both]),
                        'replay must reproduce the ingested backing byte-for-byte')

        manifest = json.loads((run / 'occluded-backing' / 'manifest.json').read_text())
        self.assertEqual(manifest['entries'][0]['piece'], 'rear')
        self.assertEqual(manifest['entries'][0]['patched_px'], stats['patched_px'])

    def test_visible_pixels_never_rewritten(self):
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        before = np.asarray(Image.open(run / 'native' / 'rear.png').convert('RGBA')).copy()
        self.ingest(run, edit, mask, bbox)
        after = np.asarray(Image.open(run / 'native' / 'rear.png').convert('RGBA'))
        occ = np.asarray(Image.open(mask).convert('L')) == 255
        # every texel outside the mask is byte-identical, and inside the mask only
        # previously transparent texels changed
        outside = ~occ
        self.assertTrue(np.array_equal(after[outside], before[outside]))
        inside = occ
        preserved = inside & (before[..., 3] > 0)
        if preserved.any():
            self.assertTrue(np.array_equal(after[preserved], before[preserved]))
        # backing texels must sit strictly inside the mask
        backing = np.asarray(Image.open(run / 'occluded-backing' / 'rear' / 'backing.png').convert('RGBA'))
        self.assertFalse(((backing[..., 3] > 0) & outside).any())

    def test_open_air_backing_rejected(self):
        """Backing outside rest-invisible cover must fail closed."""
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        # move the mask into open air: no front cover there
        bad_mask = np.zeros((256, 256), np.uint8)
        bad_mask[100:200, 200:230] = 255
        bad_path = run / 'bad-mask.png'
        Image.fromarray(bad_mask).save(bad_path)
        with self.assertRaises(ValueError) as ctx:
            self.ingest(run, edit, bad_path, bbox)
        self.assertIn('rest-invisible', str(ctx.exception))
        # texture untouched after the failed ingest
        tex = np.asarray(Image.open(run / 'native' / 'rear.png').convert('RGBA'))
        self.assertEqual(int((tex[..., 3] > 0).sum()), 100 * 18)

    def test_bad_registration_rejected(self):
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        # an edit with no matching features at all cannot register
        noise = np.random.RandomState(0).randint(0, 255, (160, 160, 4), dtype=np.uint8)
        noise_path = run / 'noise.png'
        Image.fromarray(noise).save(noise_path)
        with self.assertRaises((ValueError, Exception)):
            self.ingest(run, noise_path, mask, bbox)

    def test_contour_flushing_does_not_overwrite_ai_backing(self):
        """prepare_contour_backing only fills texels whose alpha is still zero."""
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.contour_backing import extend_under_contour
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        stats = self.ingest(run, edit, mask, bbox)
        tex = np.asarray(Image.open(run / 'native' / 'rear.png').convert('RGBA'))
        backing = np.asarray(Image.open(run / 'occluded-backing' / 'rear' / 'backing.png').convert('RGBA'))
        bm = backing[..., 3] > 0
        # the invariant contour relies on: AI backing texels are non-zero alpha,
        # so `patch &= updated[...,3] == 0` can never target them
        self.assertTrue((tex[bm][..., 3] > 0).all())


class IngestVerifyAlignmentTests(unittest.TestCase):
    """Cover computation must match canvas_ownership.verify's front definition:
    alpha == 255 exactly, and canvas-attributed rear pieces are never occluded
    by translucent psd-native fx layers (fx_sparks edges case)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='occalign-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _run_with_front_alpha(self, alpha, rear_op='psd-native-layer', front_op='psd-native-layer'):
        run = _make_run(self.root)
        rows = json.loads((run / 'candidate-parts.json').read_text())
        front = next(r for r in rows if r['name'] == 'front')
        rear = next(r for r in rows if r['name'] == 'rear')
        front['canvasLayer']['provenance']['operation'] = front_op
        rear['canvasLayer']['provenance']['operation'] = rear_op
        if alpha != 255:
            path = Path(front['canvasLayer']['image'])
            arr = np.asarray(Image.open(path).convert('RGBA')).copy()
            arr[arr[..., 3] == 255, 3] = alpha
            Image.fromarray(arr).save(path)
            front['canvasLayer']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (run / 'candidate-parts.json').write_text(json.dumps(rows))
        return run

    def test_semi_opaque_upper_is_not_cover(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import ingest_occluded_backing
        run = self._run_with_front_alpha(220)
        edit, mask, bbox = _make_edit(run)
        with self.assertRaises(ValueError) as ctx:
            ingest_occluded_backing(run, 'rear', edit, mask, crop_bbox=bbox)
        self.assertIn('rest-invisible', str(ctx.exception))

    def test_psd_native_fx_not_cover_for_canvas_rear(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import ingest_occluded_backing
        run = self._run_with_front_alpha(255, rear_op='canvas-source-attribution',
                                         front_op='psd-native-layer')
        edit, mask, bbox = _make_edit(run)
        with self.assertRaises(ValueError) as ctx:
            ingest_occluded_backing(run, 'rear', edit, mask, crop_bbox=bbox)
        self.assertIn('rest-invisible', str(ctx.exception))

    def test_canvas_upper_still_covers_canvas_rear(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import ingest_occluded_backing
        run = self._run_with_front_alpha(255, rear_op='canvas-source-attribution',
                                         front_op='canvas-source-attribution')
        edit, mask, bbox = _make_edit(run)
        stats = ingest_occluded_backing(run, 'rear', edit, mask, crop_bbox=bbox)
        self.assertGreater(stats['patched_px'], 0)


class OwnershipBackingSemanticsTests(unittest.TestCase):
    """`_backing_explains_diff` contract for the pure artist-PSD chain: verified
    backing paint may fill ONLY texels the painter's leaf left fully blank.
    Pixels the painter painted — even when anatomical splitting attributes them
    to a sibling member (10 号领口胸甲实例) — never accept backing paint; such a
    texture diff must fail closed."""

    def _fixture(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.canvas_ownership import _backing_explains_diff
        h, w = 32, 32
        leaf = np.zeros((h, w, 4), np.uint8)
        leaf[8:24, 8:24] = (180, 60, 60, 255)          # painter-painted leaf content
        patch = np.zeros((h, w, 4), np.uint8)
        patch[8:24, 20:28] = (200, 30, 200, 255)       # backing strip inside leaf-painted area
        return _backing_explains_diff, leaf, patch

    def test_backing_over_painter_content_never_explains_diff(self):
        _backing_explains_diff, leaf, patch = self._fixture()
        rgba = np.zeros_like(leaf)
        rgba[:] = leaf
        rgba[8:24, 20:28] = patch[8:24, 20:28]         # backing bytes merged over painted texels
        diff = np.any(rgba != leaf, axis=-1)
        self.assertFalse(_backing_explains_diff(rgba, leaf, patch, None, diff))

    def test_backing_only_in_leaf_blank_texels_explains_diff(self):
        _backing_explains_diff, leaf, patch = self._fixture()
        blank_patch = np.zeros_like(patch)
        blank_patch[24:30, 8:16] = (200, 30, 200, 255)  # backing strictly below the painted island
        rgba = leaf.copy()
        rgba[24:30, 8:16] = blank_patch[24:30, 8:16]
        diff = np.any(rgba != leaf, axis=-1)
        self.assertTrue(_backing_explains_diff(rgba, leaf, blank_patch, None, diff))

    def test_diff_outside_patch_never_explained(self):
        _backing_explains_diff, leaf, patch = self._fixture()
        rgba = leaf.copy()
        rgba[0, 0] = (1, 2, 3, 255)                     # tampered byte far from any backing
        diff = np.any(rgba != leaf, axis=-1)
        self.assertFalse(_backing_explains_diff(rgba, leaf, patch, None, diff))

    def test_backing_bytes_must_match_replayed_patch_exactly(self):
        _backing_explains_diff, leaf, patch = self._fixture()
        blank_patch = np.zeros_like(patch)
        blank_patch[24:30, 8:16] = (200, 30, 200, 255)
        rgba = leaf.copy()
        rgba[24:30, 8:16] = blank_patch[24:30, 8:16]
        rgba[25, 9] = (9, 9, 9, 255)                    # one deviating backing byte
        diff = np.any(rgba != leaf, axis=-1)
        self.assertFalse(_backing_explains_diff(rgba, leaf, blank_patch, None, diff))


class OccludedBackingPlanInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='occbacking-plan-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_default_plan_crop_is_a_solid_cutout_only_inside_the_domain(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import compute_occluded_mask, plan_occluded_backing
        run = _make_run(self.root)
        meta = plan_occluded_backing(run, 'rear', width_px=32, pad_px=16, min_edge=64)
        self.assertEqual(meta['input_mode'], 'solid_cutout')
        crop = np.asarray(Image.open(meta['crop_path']).convert('RGBA'))
        original = np.asarray(Image.open(run / 'psd-foreground.png').convert('RGBA'))
        mask, _, _ = compute_occluded_mask(run, 'rear', width_px=32)
        x, y, w, h = meta['crop_bbox']
        domain = mask[y:y + h, x:x + w] > 0
        self.assertTrue(domain.any())
        self.assertTrue(np.all(crop[domain][:, :3] == np.array([255, 0, 255], dtype=np.uint8)))
        outside = ~domain
        self.assertTrue(np.array_equal(crop[outside], original[y:y + h, x:x + w][outside]))
        self.assertIn('纯色区域是待补画孔洞', meta['prompt'])

    def test_visible_context_mode_preserves_the_legacy_crop(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import plan_occluded_backing
        run = _make_run(self.root)
        meta = plan_occluded_backing(run, 'rear', width_px=32, pad_px=16, min_edge=64,
                                     input_mode='visible_context')
        crop = np.asarray(Image.open(meta['crop_path']).convert('RGBA'))
        original = np.asarray(Image.open(run / 'psd-foreground.png').convert('RGBA'))
        x, y, w, h = meta['crop_bbox']
        self.assertTrue(np.array_equal(crop, original[y:y + h, x:x + w]))
        self.assertNotIn('纯色区域是待补画孔洞', meta['prompt'])


class SolidCutoutHoleResidueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work', prefix='occbacking-hole-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_ingest_rejects_chroma_hole_residue_inside_backing(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.occluded_backing_intake import ingest_occluded_backing
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        # Simulate a failed solid-cutout edit: the backing domain remains the
        # exact chroma hole instead of being inpainted.
        arr = np.asarray(Image.open(edit).convert('RGBA')).copy()
        x, y, cw, ch = bbox
        ys, xs = np.mgrid[0:ch, 0:cw]
        world_x = xs + x
        world_y = ys + y
        zone = (world_x >= 120) & (world_x < 150) & (world_y >= 100) & (world_y < 200)
        arr[zone] = (255, 0, 255, 255)
        bad = run / 'edit-hole-residue.png'
        Image.fromarray(arr).save(bad)
        plan_dir = run / 'occluded-backing' / 'rear' / 'plan'
        plan_dir.mkdir(parents=True)
        (plan_dir / 'meta.json').write_text(json.dumps({'input_mode': 'solid_cutout'}))
        with self.assertRaisesRegex(ValueError, 'chroma hole'):
            ingest_occluded_backing(run, 'rear', bad, mask, crop_bbox=bbox)

    def test_replay_rejects_receipt_with_chroma_hole_residue(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from src.pipeline.canvas_occluded_backing import replay_occluded_backing
        from src.pipeline.occluded_backing_intake import backing_record, ingest_occluded_backing
        run = _make_run(self.root)
        edit, mask, bbox = _make_edit(run)
        # First ingest a valid edit so the evidence chain exists.
        stats = ingest_occluded_backing(run, 'rear', edit, mask, crop_bbox=bbox)
        self.assertGreater(stats['patched_px'], 0)
        # Tamper only the preserved edit output so replay reproduces chroma-hole
        # residue in the backing domain; then force the receipt to declare the
        # solid-cutout generation mode.
        piece_dir = run / 'occluded-backing' / 'rear'
        edit_copy = piece_dir / 'edit-input.png'
        arr = np.asarray(Image.open(edit_copy).convert('RGBA')).copy()
        x, y, cw, ch = bbox
        zone = np.zeros(arr.shape[:2], dtype=bool)
        ys, xs = np.mgrid[0:ch, 0:cw]
        zone[(ys + y >= 100) & (ys + y < 200) & (xs + x >= 120) & (xs + x < 150)] = True
        arr[zone] = (255, 0, 255, 255)
        Image.fromarray(arr).save(edit_copy)
        receipt_path = piece_dir / 'receipt.json'
        receipt = json.loads(receipt_path.read_text())
        receipt['input_generation'] = {'mode': 'solid_cutout', 'hole_rgb': [255, 0, 255]}
        receipt['output']['sha256'] = hashlib.sha256(edit_copy.read_bytes()).hexdigest()
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
        record = backing_record(run, 'rear')
        original = np.asarray(Image.open(run / 'psd-foreground.png').convert('RGBA'))
        with self.assertRaisesRegex(ValueError, 'chroma-hole'):
            replay_occluded_backing(record, 'rear', frozenset(), original, root=run, hashes={})


if __name__ == '__main__':
    unittest.main()
