import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.pipeline.canvas_layer_cleanup import clean_layer, defringe_rgba
from src.pipeline.psd_layer_split import PsdPartSpec, split_from_psd


class _FakePsdLayer:
    def __init__(self, name, rgba, left=0, top=0, *, blend_mode="normal", kind="pixel", clipping=False, visible=True):
        self.name = name
        self._rgba = np.asarray(rgba, dtype=np.uint8)
        self.left = int(left)
        self.top = int(top)
        self.right = int(left + self._rgba.shape[1])
        self.bottom = int(top + self._rgba.shape[0])
        self.blend_mode = blend_mode
        self.kind = kind
        self.clipping = clipping
        self.visible = visible

    def is_group(self):
        return False

    def topil(self):
        return Image.fromarray(self._rgba)


class Defringe4KTests(unittest.TestCase):
    def test_4k_wide_white_and_midgray_fringe_cleaned_while_preserving_vfx_glow(self):
        # Simulate a large canvas edge (max_radius=8) with:
        # 1) 6px wide bright white halo on dark purple armor
        # 2) 5px wide desaturated mid-gray (#969696) backdrop halo on dark purple armor
        # 3) saturated glowing purple VFX fringe (MUST be preserved!)
        h, w = 60, 120
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        # Solid dark purple armor core (sat ~0.58, lum ~50)
        rgba[20:45, 20:100] = [70, 35, 95, 255]
        # 1) White halo 6px above left segment (x=25..45)
        rgba[14:20, 25:45] = [235, 235, 235, 120]
        # 2) Neutral mid-gray halo 5px above middle segment (x=50..70)
        rgba[15:20, 50:70] = [145, 145, 145, 140]
        # 3) Bright saturated neon violet glow above right segment (x=75..95) — sat=0.80 > interior
        rgba[15:20, 75:95] = [220, 44, 255, 150]

        cleaned, count = defringe_rgba(rgba, max_radius=8)
        self.assertGreater(count, 150)
        # Alpha channel strictly untouched
        np.testing.assert_array_equal(cleaned[..., 3], rgba[..., 3])
        # Opaque interior strictly untouched
        np.testing.assert_array_equal(cleaned[20:45, 20:100], rgba[20:45, 20:100])
        # White halo 6px out replaced with purple interior
        self.assertLess(int(cleaned[14, 35, 0]), 90)
        self.assertLess(int(cleaned[14, 35, 1]), 55)
        # Neutral mid-gray halo replaced with purple interior
        self.assertLess(int(cleaned[16, 60, 1]), 55)
        # Saturated glowing neon violet VFX edge strictly preserved!
        np.testing.assert_array_equal(cleaned[16, 85, :3], np.array([220, 44, 255], dtype=np.uint8))


class PsdLayerSplitTests(unittest.TestCase):
    def test_cross_part_highlight_overlay_stays_bound_to_underlying_part_and_auto_underlaps(self):
        # Canvas 100x100:
        # - scarf_back (order 0): x=10..60, y=20..80 (blue), artist painted hidden under arm only up to x=60
        # - rear_arm (order 1): x=45..90, y=20..80 (purple), overlaps scarf_back at x=45..60
        # - highlight_fx (psd idx 2, blend='screen'): rim-light across BOTH scarf_back (x=20..44) and rear_arm (x=45..65)
        h, w = 100, 100
        scarf_ly = np.zeros((h, w, 4), dtype=np.uint8)
        scarf_ly[20:80, 10:50] = [40, 90, 200, 255]  # Artist stopped scarf right at x=50 (5px overlap with arm)
        arm_ly = np.zeros((h, w, 4), dtype=np.uint8)
        arm_ly[20:80, 45:90] = [140, 50, 170, 255]
        # Cross-part rim light painted over BOTH scarf (x=25..44) and arm (x=45..60)
        rim_ly = np.zeros((h, w, 4), dtype=np.uint8)
        rim_ly[25:75, 25:60] = [245, 240, 255, 200]

        # Final composited artwork (source_rgba): scarf + arm + rim light baked in
        comp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        comp.alpha_composite(Image.fromarray(scarf_ly))
        comp.alpha_composite(Image.fromarray(arm_ly))
        comp.alpha_composite(Image.fromarray(rim_ly))
        source_rgba = np.asarray(comp, dtype=np.uint8)

        fake_layers = [
            _FakePsdLayer("scarf", scarf_ly),
            _FakePsdLayer("arm", arm_ly),
            _FakePsdLayer("图层 118", rim_ly, blend_mode="screen"),
        ]
        # Caller mistakenly includes the cross-part highlight layer (idx 2) inside rear_arm!
        specs = [
            PsdPartSpec(id="scarf_back", psd_indices=(0,), draw_order=0, kind="soft"),
            PsdPartSpec(id="rear_arm", psd_indices=(1, 2), draw_order=1, kind="rigid"),
        ]
        res = split_from_psd(
            source_rgba,
            Path("fake.psd"),
            specs,
            underlap_px=16,
            defringe=False,
            psd_layers_override=fake_layers,
            psd_size_override=(w, h),
        )

        # 1. Cross-part highlight over scarf (x=25..44) MUST stay owned by scarf_back, NOT rear_arm!
        self.assertGreater(res.stats["overlay_rebound_px"], 500)
        self.assertTrue(res.ownership["scarf_back"][40, 30])
        self.assertFalse(res.ownership["rear_arm"][40, 30])
        self.assertEqual(int(res.rgba["rear_arm"][40, 30, 3]), 0)
        # And scarf_back carries the exact baked highlight pixels from source_rgba!
        np.testing.assert_array_equal(res.rgba["scarf_back"][40, 30], source_rgba[40, 30])

        self.assertGreater(res.stats["layers"]["scarf_back"]["artist_hidden_px"], 200)
        self.assertEqual(res.stats["underlap_px"], 1)
        self.assertGreater(res.stats["layers"]["scarf_back"]["auto_bridged_px"], 0)
        self.assertEqual(int(res.rgba["scarf_back"][40, 56, 3]), 0)

        # 3. Rest-pose composite of the split parts MUST be pixel-identical to original source_rgba!
        rebuilt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rebuilt.alpha_composite(Image.fromarray(res.rgba["scarf_back"]))
        rebuilt.alpha_composite(Image.fromarray(res.rgba["rear_arm"]))
        np.testing.assert_array_equal(np.asarray(rebuilt, dtype=np.uint8), source_rgba)


    def test_declared_overlay_claims_open_air_halo_without_stealing_structural_overlap(self):
        # Canvas 120x120:
        # - armor (psd idx 0, order 0): x=20..60, y=30..90
        # - green_aura (psd idx 1, blend="overlay", mapped to air_fx order 1):
        #     covers BOTH armor (x=35..60, y=40..80) AND open air (x=60..105, y=40..80),
        #     extending 45px beyond armor (far outside aa_boundary_px=12).
        h, w = 120, 120
        armor_ly = np.zeros((h, w, 4), dtype=np.uint8)
        armor_ly[30:90, 20:60] = [90, 95, 115, 255]
        aura_ly = np.zeros((h, w, 4), dtype=np.uint8)
        aura_ly[40:80, 35:105] = [60, 230, 110, 180]

        comp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        comp.alpha_composite(Image.fromarray(armor_ly))
        comp.alpha_composite(Image.fromarray(aura_ly))
        source_rgba = np.asarray(comp, dtype=np.uint8)

        fake_layers = [
            _FakePsdLayer("armor", armor_ly),
            _FakePsdLayer("green_aura", aura_ly, blend_mode="overlay"),
        ]
        specs = [
            PsdPartSpec(id="armor", psd_indices=(0,), draw_order=0, kind="rigid"),
            PsdPartSpec(id="air_fx", psd_indices=(1,), draw_order=1, kind="soft"),
        ]
        res = split_from_psd(
            source_rgba,
            Path("fake.psd"),
            specs,
            overlay_indices=(1,),
            underlap_px=0,
            aa_boundary_px=8,
            defringe=False,
            psd_layers_override=fake_layers,
            psd_size_override=(w, h),
        )

        # 1. Overlap region over armor (x=35..59) MUST stay bound to armor (no green contour ghosting)
        self.assertTrue(res.ownership["armor"][60, 45])
        self.assertFalse(res.ownership["air_fx"][60, 45])
        self.assertGreater(res.stats["overlay_rebound_px"], 900)

        # 2. Open-air halo 30px outside armor (x=90) MUST be claimed by air_fx (no coverage error)
        self.assertTrue(res.ownership["air_fx"][60, 90])
        self.assertFalse(res.ownership["armor"][60, 90])
        self.assertGreater(res.stats["overlay_open_air_px"], 1500)
        self.assertEqual(res.stats["unclaimed_px"], 0)

        # 3. Rest-pose composite MUST be pixel-identical to source_rgba
        rebuilt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rebuilt.alpha_composite(Image.fromarray(res.rgba["armor"]))
        rebuilt.alpha_composite(Image.fromarray(res.rgba["air_fx"]))
        np.testing.assert_array_equal(np.asarray(rebuilt, dtype=np.uint8), source_rgba)

if __name__ == "__main__":
    unittest.main()


class EffectiveAlphaV2Tests(unittest.TestCase):
    """Ownership recipe v2: Photoshop-effective alpha (clipping masks, group
    masks, base-less clipping chains) must gate ownership attribution; v1
    replay without the dict must stay byte-exact."""

    def _solid(self, h, w, color, box=None):
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        if box is None:
            arr[:] = color
        else:
            x0, y0, x1, y1 = box
            arr[y0:y1, x0:x1] = color
        return arr

    def test_effective_alpha_excludes_clipped_pixels_from_ownership(self):
        # Base leaf occupies the full canvas; the clipping leaf on top would
        # steal ownership of the entire subject with raw alpha. Photoshop shows
        # the clip content only inside its base silhouette — the effective
        # multiplier must make the clipped-invisible share fall through to the
        # leaf underneath (exactly the 27 sword/braid mechanism).
        h, w = 20, 40
        base_rgba = self._solid(h, w, [200, 30, 30, 255], box=(0, 0, 40, 20))
        clip_rgba = self._solid(h, w, [30, 30, 200, 255], box=(0, 0, 40, 20))
        base = _FakePsdLayer('base', base_rgba)
        clip = _FakePsdLayer('clip', clip_rgba, clipping=True)

        # visible art: blue where the clip truly shows (x<20), red elsewhere
        source = np.zeros((h, w, 4), dtype=np.uint8)
        source[:, :20] = [30, 30, 200, 255]
        source[:, 20:] = [200, 30, 30, 255]
        specs = [PsdPartSpec('back', (0,), 0), PsdPartSpec('front', (1,), 1)]

        # v1 replay: the clipping leaf is above and solid everywhere — it owns
        # even the x>=20 share of the subject (ghost attribution).
        result_v1 = split_from_psd(source, 'unused.psd', specs, defringe=False,
                                   psd_layers_override=[base, clip], psd_size_override=(w, h))
        self.assertTrue((result_v1.ownership['front'][:, 20:]).any(),
                        'v1 without effective alpha keeps raw clipping ownership')

        # v2 replay: multiplier zero outside the base silhouette — ownership of
        # x>=20 falls through to the base leaf; x<20 still belongs to the clip.
        mult = np.zeros((h, w), np.float32)
        mult[:, :20] = 1.0
        result_v2 = split_from_psd(source, 'unused.psd', specs, defringe=False,
                                   psd_layers_override=[base, clip], psd_size_override=(w, h),
                                   effective_alpha={1: mult})
        self.assertFalse((result_v2.ownership['front'][:, 20:]).any(),
                         'clipped-invisible pixels must drop out of ownership')
        self.assertTrue((result_v2.ownership['back'][:, 20:]).any(),
                        'freed pixels must fall through to the leaf underneath')
        self.assertTrue((result_v2.ownership['front'][:, 5:15]).any(),
                        'clipped-visible pixels keep ownership')

    def test_effective_alpha_wrong_type_rejected(self):
        h, w = 10, 10
        leaf = _FakePsdLayer('a', self._solid(h, w, [9, 9, 9, 255]))
        source = self._solid(h, w, [9, 9, 9, 255])
        specs = [PsdPartSpec('a', (0,), 0)]
        with self.assertRaises(ValueError):
            split_from_psd(source, 'unused.psd', specs, defringe=False,
                           psd_layers_override=[leaf], psd_size_override=(w, h),
                           effective_alpha=[0])  # must be dict

    def test_compute_effective_alpha_masks_clipping_chain(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks

        class FakeGroup:
            def __init__(self, children):
                self._children = list(children)
                self.visible = True
                self.opacity = 255
                self.mask = None
            def is_group(self):
                return True
            def __iter__(self):
                return iter(self._children)

        class FakePsd:
            def __init__(self, children):
                self._children = list(children)
                self.width = 40
                self.height = 20
            def __iter__(self):
                return iter(self._children)
            def descendants(self):
                out = []
                def walk(group):
                    for layer in group:
                        out.append(layer)
                        if layer.is_group():
                            walk(list(layer))
                walk(self._children)
                return out

        h, w = 20, 40
        base_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        base_rgba[:, :20] = [200, 30, 30, 255]
        clip_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        clip_rgba[:] = [30, 30, 200, 255]
        # fake leaves need .mask attribute
        base = _FakePsdLayer('base', base_rgba)
        base.mask = None
        base.opacity = 255
        clip = _FakePsdLayer('clip', clip_rgba, clipping=True)
        clip.mask = None
        clip.opacity = 255
        group = FakeGroup([base, clip])
        psd = FakePsd([group])

        mults = compute_effective_alpha_masks(psd, (w, h))
        # descendants order: group(0), base(1), clip(2)
        self.assertIn(2, mults)
        mult = mults[2]
        self.assertGreater(float(mult[:, 5].mean()), 0.9, 'inside base silhouette multiplier ~1')
        self.assertLess(float(mult[:, 30].mean()), 0.1, 'outside base silhouette multiplier ~0')

    def test_compute_effective_alpha_masks_baseless_clip_zeroed(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks

        class FakeGroup:
            def __init__(self, children):
                self._children = list(children)
                self.visible = True
                self.opacity = 255
                self.mask = None
            def is_group(self):
                return True
            def __iter__(self):
                return iter(self._children)

        class FakePsd:
            def __init__(self, children):
                self._children = list(children)
                self.width = 20
                self.height = 20
            def __iter__(self):
                return iter(self._children)
            def descendants(self):
                out = []
                def walk(group):
                    for layer in group:
                        out.append(layer)
                        if layer.is_group():
                            walk(list(layer))
                walk(self._children)
                return out

        rgba = np.zeros((20, 20, 4), dtype=np.uint8)
        rgba[:] = [50, 50, 50, 255]
        orphan = _FakePsdLayer('orphan', rgba, clipping=True)
        orphan.mask = None
        orphan.opacity = 255
        psd = FakePsd([FakeGroup([orphan])])
        mults = compute_effective_alpha_masks(psd, (20, 20))
        # descendants include groups: index 0 is the group, 1 is the orphan leaf
        self.assertIn(1, mults)
        self.assertEqual(float(mults[1].max()), 0.0, 'clipping leaf without a base must be fully invisible')


class EffectiveAlphaV3OpacityTests(unittest.TestCase):
    """Recipe v3: leaf and ancestor-group opacity multiplies into the
    effective-alpha ownership multiplier. v2 (default) must remain
    masks-only so locked v2 productions replay byte-exactly."""

    class FakeGroup:
        def __init__(self, children, opacity=255):
            self._children = list(children)
            self.visible = True
            self.opacity = opacity
            self.mask = None
        def is_group(self):
            return True
        def __iter__(self):
            return iter(self._children)

    class FakePsd:
        def __init__(self, children, w=20, h=20):
            self._children = list(children)
            self.width = w
            self.height = h
        def __iter__(self):
            return iter(self._children)
        def descendants(self):
            out = []
            def walk(group):
                for layer in group:
                    out.append(layer)
                    if layer.is_group():
                        walk(list(layer))
            walk(self._children)
            return out

    def _leaf(self, name, opacity=255, shape=(20, 20)):
        rgba = np.zeros((shape[0], shape[1], 4), dtype=np.uint8)
        rgba[:] = [80, 80, 200, 255]
        leaf = _FakePsdLayer(name, rgba)
        leaf.mask = None
        leaf.opacity = opacity
        return leaf

    def test_v3_leaf_opacity_scales_multiplier(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        leaf = self._leaf('dim', opacity=128)
        psd = self.FakePsd([self.FakeGroup([leaf])])
        mults = compute_effective_alpha_masks(psd, (20, 20), include_opacity=True)
        # descendants: group(0), leaf(1)
        self.assertIn(1, mults)
        self.assertAlmostEqual(float(mults[1].mean()), 128 / 255.0, places=3)

    def test_v2_default_ignores_opacity(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        leaf = self._leaf('dim', opacity=128)
        psd = self.FakePsd([self.FakeGroup([leaf])])
        mults = compute_effective_alpha_masks(psd, (20, 20))
        self.assertNotIn(1, mults, 'v2 masks-only multiplier must ignore opacity')

    def test_v3_ancestor_group_opacity_chain_multiplies(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        leaf = self._leaf('deep', opacity=255)
        inner = self.FakeGroup([leaf], opacity=128)
        outer = self.FakeGroup([inner], opacity=204)
        psd = self.FakePsd([outer])
        mults = compute_effective_alpha_masks(psd, (20, 20), include_opacity=True)
        # descendants: outer(0), inner(1), leaf(2)
        self.assertIn(2, mults)
        expected = (128 / 255.0) * (204 / 255.0)
        self.assertAlmostEqual(float(mults[2].mean()), expected, places=3)

    def test_v3_zero_opacity_leaf_is_fully_invisible(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        leaf = self._leaf('hidden', opacity=0)
        psd = self.FakePsd([self.FakeGroup([leaf])])
        mults = compute_effective_alpha_masks(psd, (20, 20), include_opacity=True)
        self.assertIn(1, mults)
        self.assertEqual(float(mults[1].max()), 0.0)

    def test_v3_full_opacity_everywhere_stays_mask_only(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        leaf = self._leaf('opaque', opacity=255)
        psd = self.FakePsd([self.FakeGroup([leaf])])
        mults = compute_effective_alpha_masks(psd, (20, 20), include_opacity=True)
        self.assertEqual(mults, {}, 'fully opaque chains add no multiplier')

    def test_v3_opacity_combines_with_clipping(self):
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        h, w = 20, 40
        base_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        base_rgba[:, :20] = [200, 30, 30, 255]
        clip_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        clip_rgba[:] = [30, 30, 200, 255]
        base = _FakePsdLayer('base', base_rgba)
        base.mask = None
        base.opacity = 255
        clip = _FakePsdLayer('clip', clip_rgba, clipping=True)
        clip.mask = None
        clip.opacity = 128
        psd = self.FakePsd([self.FakeGroup([base, clip])], w=w, h=h)
        mults = compute_effective_alpha_masks(psd, (w, h), include_opacity=True)
        self.assertIn(2, mults)
        mult = mults[2]
        inside = float(mult[:, 5].mean())
        outside = float(mult[:, 30].mean())
        self.assertAlmostEqual(inside, 128 / 255.0, places=3,
                               msg='clip multiplier inside base ~ opacity only')
        self.assertLess(outside, 0.1, 'outside base silhouette stays invisible')

    def test_v3_opacity_multiplier_moves_ownership_to_underlying_part(self):
        """End-to-end ownership effect: a normal-blend leaf dimmed below the
        solid cutoff by its opacity chain must not steal ownership from the
        opaque part underneath it — exactly what the painter shows."""
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        h, w = 20, 20
        bottom_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        bottom_rgba[:] = [40, 40, 40, 255]
        top_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        top_rgba[:] = [200, 60, 60, 255]
        bottom = _FakePsdLayer('bottom', bottom_rgba)
        bottom.mask = None
        bottom.opacity = 255
        top = _FakePsdLayer('top', top_rgba)
        top.mask = None
        top.opacity = 76  # 76/255 * 255 ≈ 76 effective alpha — below the 96 cutoff
        group = self.FakeGroup([bottom, top])
        psd = self.FakePsd([group], w=w, h=h)
        mults = compute_effective_alpha_masks(psd, (w, h), include_opacity=True)
        # descendants: group(0), bottom(1), top(2)
        self.assertIn(2, mults)
        source = np.zeros((h, w, 4), dtype=np.uint8)
        source[:] = [90, 90, 90, 255]
        # split_from_psd receives the raw leaf list (no groups), so leaf
        # indices here are 0/1 in leaf-list order while the multiplier dict
        # keys follow the leaf-list positions too.
        leaf_list = [psd.descendants()[1], psd.descendants()[2]]
        keyed_mults = {1: mults[2]}  # top leaf: leaf-list index 1
        specs = [PsdPartSpec('part_bottom', (0,), 0), PsdPartSpec('part_top', (1,), 1)]
        result = split_from_psd(source, 'unused.psd', specs, defringe=False,
                                psd_layers_override=leaf_list,
                                psd_size_override=(w, h), effective_alpha=keyed_mults)
        idx = {name: i for i, name in enumerate(('part_bottom', 'part_top'))}
        own_bottom = result.ownership['part_bottom']
        own_top = result.ownership['part_top']
        self.assertTrue(bool(own_bottom[10, 10]),
                        'dimmed leaf must not steal the overlapping pixel from the part below')
        self.assertFalse(bool(own_top[10, 10]))
        # Without the multiplier the dimmed top leaf would claim the overlap.
        result_raw = split_from_psd(source, 'unused.psd', specs, defringe=False,
                                    psd_layers_override=leaf_list,
                                    psd_size_override=(w, h))
        self.assertTrue(bool(result_raw.ownership['part_top'][10, 10]),
                        'control: raw alpha claims the overlap for the top part')

    def test_v1_v2_compat_opacity_never_leaks_into_legacy_replays(self):
        """Compatibility pin: a recipe replayed at v2 (masks-only, default
        include_opacity=False) must produce byte-identical multipliers
        regardless of leaf opacity — locked v2 productions (27/25) never
        turn red because a painter happened to dim a shadow layer."""
        from src.pipeline.psd_layer_split import compute_effective_alpha_masks
        leaf = self._leaf('dim', opacity=100)
        psd = self.FakePsd([self.FakeGroup([leaf], opacity=140)])
        replay1 = compute_effective_alpha_masks(psd, (20, 20))
        replay2 = compute_effective_alpha_masks(psd, (20, 20), include_opacity=False)
        self.assertEqual(replay1, {})
        self.assertEqual(replay2, {})
