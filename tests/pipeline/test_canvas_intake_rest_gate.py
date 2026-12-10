"""Canvas-intake relaxed rest gate (user approval 2026-12-08): premultiplied
maxRGBA <= 64 is forgiven ONLY when coverage is intact in both directions."""
import unittest
from pathlib import Path

import numpy as np

from src.gates.contact_motion import (
    alpha_coverage_divergence, canvas_intake_rest_pass, compare_premultiplied_rgba,
    fx_translucent_overlay_mask, premultiply_rgba, rest_difference_pass,
    CANVAS_INTAKE_REST_MAX_RGBA,
)


def _frame(seed=0, size=(40, 30)):
    arr = np.zeros((size[1], size[0], 4), np.uint8)
    arr[5:20, 5:25] = [120, 80, 40, 255]
    return arr


class AlphaCoverageTests(unittest.TestCase):
    def test_identical_frames_have_zero_coverage_divergence(self):
        a = _frame()
        cov = alpha_coverage_divergence(a, a.copy())
        self.assertEqual(cov['missingContentPx'], 0)
        self.assertEqual(cov['extraContentPx'], 0)

    def test_missing_content_is_counted(self):
        a = _frame()
        b = a.copy()
        b[8:12, 8:12, 3] = 0  # hole in actual where artwork is opaque
        cov = alpha_coverage_divergence(b, a)
        self.assertEqual(cov['missingContentPx'], 16)
        self.assertEqual(cov['extraContentPx'], 0)

    def test_extra_content_is_counted(self):
        a = _frame()
        b = a.copy()
        b[0:4, 0:4] = [9, 9, 9, 255]  # spill outside the artwork
        cov = alpha_coverage_divergence(b, a)
        self.assertEqual(cov['missingContentPx'], 0)
        self.assertEqual(cov['extraContentPx'], 16)

    def test_antialias_fringe_below_hysteresis_is_ignored(self):
        # faint-but-present actual (alpha 20 > 2) still counts as content:
        # alpha-only attenuation inside translucent stacks must not read as
        # dropped artwork.
        a = _frame()
        b = a.copy()
        b[8:12, 8:12, 3] = 20
        cov = alpha_coverage_divergence(b, a)
        self.assertEqual(cov['missingContentPx'], 0)
        # artwork faint in both directions -> no content at all
        a2 = np.zeros_like(a)
        a2[8:12, 8:12, 3] = 20
        b2 = np.zeros_like(a)
        cov2 = alpha_coverage_divergence(b2, a2)
        self.assertEqual(cov2['missingContentPx'], 0)
        # artwork solid, actual fully empty -> genuine missing content
        b3 = a.copy()
        b3[8:12, 8:12, 3] = 0
        cov3 = alpha_coverage_divergence(b3, a)
        self.assertEqual(cov3['missingContentPx'], 16)


class CanvasIntakeRestPassTests(unittest.TestCase):
    def _diff_cov(self, actual, expected):
        diff = compare_premultiplied_rgba(premultiply_rgba(actual), premultiply_rgba(expected))
        cov = alpha_coverage_divergence(actual, expected)
        return diff, cov

    def test_strict_gate_still_rejects_small_alpha_drift(self):
        a = _frame()
        b = a.copy()
        b[6:8, 6:8, 3] = 250  # small drift below 64 but above 2
        diff, cov = self._diff_cov(b, a)
        self.assertFalse(rest_difference_pass(diff))
        self.assertTrue(canvas_intake_rest_pass(diff, cov))

    def test_relaxed_gate_forgives_semi_transparent_stacking_residuals(self):
        a = _frame()
        b = a.copy()
        # alpha micro-difference everywhere on the block, RGB identical
        b[5:20, 5:25, 3] = np.clip(b[5:20, 5:25, 3].astype(int) - 25, 0, 255).astype(np.uint8)
        diff, cov = self._diff_cov(b, a)
        self.assertFalse(rest_difference_pass(diff))
        self.assertTrue(diff['maxRGBA'] <= CANVAS_INTAKE_REST_MAX_RGBA)
        self.assertTrue(canvas_intake_rest_pass(diff, cov))

    def test_relaxed_gate_rejects_missing_content_even_under_64(self):
        a = _frame()
        b = a.copy()
        b[8:12, 8:12, 3] = 0  # dropped flame-style content
        diff, cov = self._diff_cov(b, a)
        self.assertFalse(canvas_intake_rest_pass(diff, cov))

    def test_relaxed_gate_rejects_spill(self):
        a = _frame()
        b = a.copy()
        b[0:3, 0:3] = [200, 200, 200, 200]
        diff, cov = self._diff_cov(b, a)
        self.assertFalse(canvas_intake_rest_pass(diff, cov))

    def test_relaxed_gate_rejects_above_64(self):
        a = _frame()
        b = a.copy()
        b[5:20, 5:25, 0] = np.clip(b[5:20, 5:25, 0].astype(int) + 90, 0, 255).astype(np.uint8)
        diff, cov = self._diff_cov(b, a)
        self.assertGreater(diff['maxRGBA'], CANVAS_INTAKE_REST_MAX_RGBA)
        self.assertFalse(canvas_intake_rest_pass(diff, cov))

    def test_strict_gate_unchanged_for_pure_psd(self):
        a = _frame()
        diff = compare_premultiplied_rgba(premultiply_rgba(a), premultiply_rgba(a.copy()))
        self.assertTrue(rest_difference_pass(diff))
        self.assertEqual(rest_difference_pass.__defaults__, None)  # signature untouched


def _fx_frame(seed=0):
    """Frame with a solid body block plus a translucent glow patch on top."""
    arr = np.zeros((40, 40, 4), np.uint8)
    arr[5:30, 5:30] = [120, 80, 40, 255]  # solid body
    arr[20:35, 20:35, :] = [200, 150, 60, 90]  # translucent glow overlay region
    return arr


def _fx_mask():
    mask = np.zeros((40, 40), dtype=bool)
    mask[20:35, 20:35] = True
    return mask


class SolidCoreRgbOnlyTests(unittest.TestCase):
    """User-approved rule (2026-12-09): rgbOnly gauge applies only inside the
    solid core (artwork alpha 255 AND outside translucent fx overlays)."""

    def _diff_cov(self, actual, expected, mask):
        diff = compare_premultiplied_rgba(premultiply_rgba(actual), premultiply_rgba(expected))
        cov = alpha_coverage_divergence(actual, expected, fx_overlay_mask=mask)
        return diff, cov

    def test_solid_core_rgb_deviation_fails_closed(self):
        art = _fx_frame()
        bad = art.copy()
        # colour tampering inside the opaque body, away from the glow patch,
        # keeping alpha exact so only the rgb gauge can catch it
        bad[8:12, 8:12, 0] = np.clip(bad[8:12, 8:12, 0].astype(int) + 40, 0, 255).astype(np.uint8)
        diff, cov = self._diff_cov(bad, art, _fx_mask())
        self.assertGreater(cov['rgbOnlyDeviationPx'], 0)
        self.assertFalse(canvas_intake_rest_pass(diff, cov))

    def test_overlay_only_deviation_passes_when_other_conditions_hold(self):
        art = _fx_frame()
        drift = art.copy()
        # alpha redistribution residual strictly inside the translucent glow
        # patch: alpha moves a little AND premultiplied colour stays under 64
        glow = drift[22:33, 22:33].astype(int)
        glow[..., 3] = np.clip(glow[..., 3] - 30, 0, 255)
        drift[22:33, 22:33] = glow.astype(np.uint8)
        diff, cov = self._diff_cov(drift, art, _fx_mask())
        self.assertTrue(diff['maxRGBA'] <= CANVAS_INTAKE_REST_MAX_RGBA)
        self.assertEqual(cov['missingContentPx'], 0)
        self.assertEqual(cov['extraContentPx'], 0)
        self.assertEqual(cov['rgbOnlyDeviationPx'], 0)
        self.assertTrue(canvas_intake_rest_pass(diff, cov))

    def test_max_rgba_65_rejected_even_inside_overlay(self):
        art = _fx_frame()
        bad = art.copy()
        # large alpha redistribution inside the glow patch: premultiplied
        # energy swing exceeds the 64 tolerance even though colour bytes match
        patch = bad[22:33, 22:33].astype(int)
        patch[..., 3] = np.clip(patch[..., 3] + 150, 0, 255)
        bad[22:33, 22:33] = patch.astype(np.uint8)
        diff, cov = self._diff_cov(bad, art, _fx_mask())
        self.assertGreater(diff['maxRGBA'], CANVAS_INTAKE_REST_MAX_RGBA)
        self.assertFalse(canvas_intake_rest_pass(diff, cov))

    def test_overlay_alpha_exact_rgb_shift_inside_glow_not_counted(self):
        # alpha-exact RGB motion inside the glow patch is algebraic
        # redistribution noise by construction, exempt from the gauge
        art = _fx_frame()
        bad = art.copy()
        patch = bad[24:28, 24:28].astype(int)
        patch[..., 0] = np.clip(patch[..., 0] + 20, 0, 255)
        bad[24:28, 24:28] = patch.astype(np.uint8)
        cov = alpha_coverage_divergence(bad, art, fx_overlay_mask=_fx_mask())
        self.assertEqual(cov['rgbOnlyDeviationPx'], 0)
        self.assertGreaterEqual(cov['rgbOnlyDeviationAllPx'], 0)

    def test_mask_exclusion_is_reflected_in_solid_core_size(self):
        art = _fx_frame()
        cov = alpha_coverage_divergence(art.copy(), art, fx_overlay_mask=_fx_mask())
        full = 25 * 25
        self.assertLess(cov['solidCorePx'], full)


class FxOverlayMaskTests(unittest.TestCase):
    def test_translucent_piece_marks_its_pixels(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            piece = np.zeros((40, 40, 4), np.uint8)
            piece[20:35, 20:35] = [200, 150, 60, 90]
            path = Path(tmp) / 'fx_glow.png'
            Image.fromarray(piece).save(path)
            mask = fx_translucent_overlay_mask([{'image': str(path)}], (40, 40))
            self.assertTrue(mask[27, 27])
            self.assertFalse(mask[10, 10])

    def test_solid_piece_with_antialias_fringe_is_not_overlay(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            piece = np.zeros((40, 40, 4), np.uint8)
            piece[5:30, 5:30] = [120, 80, 40, 255]
            piece[5:7, 5:30, 3] = 128  # thin antialias fringe only
            path = Path(tmp) / 'torso.png'
            Image.fromarray(piece).save(path)
            mask = fx_translucent_overlay_mask([{'image': str(path)}], (40, 40))
            self.assertFalse(mask.any())


if __name__ == '__main__':
    unittest.main()
