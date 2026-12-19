"""Issue #18 gates: rigid parts, required splits, backing and the early overview."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.v2_spec import admission_error, evaluate_v2
from src.pipeline.overview_sheet import render_overview
from src.pipeline.presets import apply_independent_knee, clamp_motion_to_margins, get_preset
from src.pipeline.sunburst_backing import (
    MAX_PIXELS, SUNBURST_MODEL, SUNBURST_PARAMS, align_crop_box, composite_backing, hollow_front,
)


class V2GateTests(unittest.TestCase):
    def test_shoulder_mesh_and_missing_arms_are_refused(self):
        spec = {"requiredSplit": True, "skin": {
            "左肩甲": {"type": "mesh", "recipe": "limb", "label": "左肩甲"},
            "头": {"type": "region", "bone": "head"},
        }, "rigidScales": {"左肩甲": (1.08, 0.92)}}
        parts = [
            {"name": "头", "role": "head"},
            {"name": "躯干", "role": "torso"},
            {"name": "左肩甲", "role": "armor", "side": "l"},
            {"name": "腿", "role": "leg"},
        ]
        report = evaluate_v2(spec, parts, spec["rigidScales"])
        self.assertFalse(report["pass"])
        self.assertFalse(report["preview"])
        self.assertFalse(report["export"])
        text = admission_error(spec, parts, spec["rigidScales"])
        self.assertIn("不能进预览", text)
        self.assertIn("不能导出", text)
        self.assertIn("左上臂", text)
        self.assertIn("右前臂", text)
        self.assertIn("左肩甲", text)

    def test_grouped_rigid_arm_and_split_legs_pass_structure(self):
        spec = {"requiredSplit": True, "skin": {
            "arm_l": {"type": "region", "bone": "shoulder_L"},
            "arm_r": {"type": "region", "bone": "shoulder_R"},
            "head": {"type": "region", "bone": "head"},
            "torso": {"type": "region", "bone": "chest"},
            "hair": {"type": "mesh", "recipe": "chain", "chain": "hair"},
        }}
        parts = [
            {"name": "head", "role": "head"},
            {"name": "torso", "role": "torso"},
            {"name": "arm_l", "role": "arm", "side": "l"},
            {"name": "arm_r", "role": "arm", "side": "r"},
            {"name": "thigh_l", "role": "thigh", "side": "l"},
            {"name": "shin_l", "role": "shin", "side": "l"},
            {"name": "leg_r", "role": "leg", "side": "r"},
        ]
        report = evaluate_v2(spec, parts)
        self.assertTrue(report["pass"], report["reasons"])
        self.assertTrue(report["lights"][0]["pass"])
        self.assertTrue(report["lights"][1]["pass"])

    def test_partial_fixture_without_limbs_is_not_forced_full_body(self):
        spec = {"skin": {"head": {"type": "region", "bone": "head"}, "body": {"type": "region", "bone": "body"}}}
        parts = [{"name": "head", "role": "head"}, {"name": "body", "role": "torso"}, {"name": "flame", "role": "effect_group"}]
        self.assertIsNone(admission_error(spec, parts))


class KneeAndTemperamentTests(unittest.TestCase):
    def test_mage_preset_and_split_knee(self):
        mage = get_preset("法师")
        self.assertEqual(mage["name"], "mage_full")
        self.assertGreater(mage["chain_waves"]["cloth"]["root_p2p"], get_preset("agile_full")["chain_waves"]["cloth"]["root_p2p"])
        motion = apply_independent_knee({}, [
            {"name": "thigh_L", "role": "thigh", "side": "L"},
            {"name": "shin_L", "role": "shin", "side": "L"},
            {"name": "legs", "role": "leg"},
        ], ["thigh_L", "shin_L", "hips"])
        self.assertIn("rotate", motion["thigh_L"])
        self.assertIn("rotate", motion["shin_L"])
        whole = apply_independent_knee({}, [{"name": "legs", "role": "leg"}], ["thigh_L", "shin_L"])
        self.assertNotIn("thigh_L", whole)

    def test_occlusion_margin_shrinks_swing(self):
        motion = {"weapon_R": {"rotate": [(20.0, 1, 0.0)]}}
        clamped = clamp_motion_to_margins(motion, {"weapon_R": 4.0}, body_height_px=1000)
        self.assertLess(abs(clamped["weapon_R"]["rotate"][0][0]), 20.0)


class BackingTests(unittest.TestCase):
    def test_crop_hollow_and_locked_visible_pixels(self):
        self.assertEqual(SUNBURST_MODEL, "gpt-image-2.6-sunburst")
        self.assertEqual(SUNBURST_PARAMS, {"quality": "max", "complexity": "high", "background": "transparent"})
        box = align_crop_box(3, 5, 100, 70, 400, 400)
        self.assertEqual(box[2] % 16, 0)
        self.assertEqual(box[3] % 16, 0)
        self.assertLessEqual(box[2] * box[3], MAX_PIXELS)
        lower = np.zeros((32, 32, 4), np.uint8)
        lower[8:24, 4:16] = (10, 20, 30, 255)
        front = np.zeros((32, 32), bool)
        front[0:6, 0:8] = True
        packed = hollow_front(np.array(lower), front)
        self.assertEqual(int(packed[0, 0, 3]), 0)
        generated = np.zeros_like(lower)
        generated[..., 0] = 200
        generated[..., 3] = 255
        generated[0, 0, 3] = 180
        occlusion = np.zeros((32, 32), bool)
        occlusion[8:24, 16:28] = True
        occlusion[0, 0] = False
        out = composite_backing(lower, generated, occlusion)
        visible = lower[..., 3] > 0
        self.assertEqual(int(np.abs(out["image"][visible].astype(int) - lower[visible].astype(int)).max()), 0)
        self.assertGreater(int(out["accepted"].sum()), 0)
        self.assertEqual(int((out["image"][..., 3] > 0)[generated[..., 3] > 0 & ~occlusion & ~visible].sum()) if False else int(((out["image"][..., 3] > 0) & ~occlusion & ~visible & (lower[..., 3] == 0)).sum()), 0)


class OverviewTests(unittest.TestCase):
    def test_sheet_writes_classified_preview(self):
        rgba = np.zeros((20, 16, 4), np.uint8)
        rgba[2:18, 2:14] = (240, 220, 200, 255)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "overview.png"
            render_overview([
                {"name": "肩甲", "label": "肩甲", "klass": "rigid", "rgba": rgba, "bbox": [4, 4, 16, 20], "pivot": [10, 12]},
                {"name": "披风", "label": "披风", "klass": "soft", "rgba": rgba, "bbox": [20, 8, 16, 20], "pivot": [24, 16]},
            ], path, canvas=(80, 60), bones=[{"name": "root", "pos": [40, 50]}, {"name": "chest", "parent": "root", "pos": [40, 30]}])
            with Image.open(path) as image:
                self.assertGreater(image.size[0], 80)
                self.assertEqual(image.mode, "RGBA")

    def test_pivot_marks_grow_with_canvas(self):
        rgba = np.zeros((12, 12, 4), np.uint8)
        rgba[2:10, 2:10] = (240, 220, 200, 255)

        def red_pixels(size: int) -> int:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "overview.png"
                render_overview(
                    [{"name": "head", "label": "\u5934", "klass": "rigid", "rgba": rgba,
                      "bbox": [4, 4, 12, 12], "pivot": [size // 2, size // 2]}],
                    path, canvas=(size, size),
                    bones=[{"name": "head", "parent": "root", "label": "\u5934", "pos": [size // 2, size // 2]},
                           {"name": "root", "pos": [size // 2, size - 8]}],
                )
                arr = np.asarray(Image.open(path))
            return int(((arr[:, :, 0] > 220) & (arr[:, :, 1] < 120) & (arr[:, :, 2] < 120)).sum())

        self.assertGreater(red_pixels(800), red_pixels(200))


if __name__ == "__main__":
    unittest.main()
