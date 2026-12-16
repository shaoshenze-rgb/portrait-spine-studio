import hashlib
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.export.export_profile import (
    DEFAULT_EXPORT_PROFILE,
    compute_canvas_transform,
    export_job_with_profile,
    export_torchlight_web_package,
    fit_frame_to_profile,
    normalize_export_profile,
    scale_spine_rig_to_profile,
)
from src.pipeline.build_rig import build_rig
from src.pipeline.preprocess import MAX_LONG_EDGE_4K, preprocess_portrait
from src.render.renderer import SpineRenderer, find_ffmpeg, straight_alpha


def _make_minimal_rig(root: Path, *, width: int = 120, height: int = 160, character: str = "hero_test") -> Path:
    parts_dir = root / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    body = np.zeros((height, width, 4), dtype=np.uint8)
    x0, y0, x1, y1 = width // 5, height // 8, width - width // 5, height - height // 10
    body[y0:y1, x0:x1] = (210, 145, 70, 255)
    body_path = parts_dir / "torso.png"
    Image.fromarray(body[y0:y1, x0:x1]).save(body_path)
    src_path = root / "matted.png"
    Image.fromarray(body).save(src_path)

    parts_meta = {
        "canvas": [width, height],
        "source": str(src_path),
        "parts": [
            {
                "name": "torso",
                "moduleId": "torso",
                "pieceId": "torso",
                "drawOrder": 0,
                "kind": "rigid",
                "parent": None,
                "pivot": [width // 2, int(height * 0.72)],
                "enabled": True,
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "image": "torso.png",
            }
        ],
    }
    (parts_dir / "parts.json").write_text(json.dumps(parts_meta), encoding="utf-8")

    rig_spec = {
        "version": 1,
        "character": character,
        "canvas": [width, height],
        "origin": [width / 2.0, float(height)],
        "body_height_px": y1 - y0,
        "bones": [
            {"name": "root", "parent": None, "pos": [width / 2.0, float(height)], "aim": None},
            {"name": "hip", "parent": "root", "pos": [width / 2.0, float(height * 0.72)], "aim": [width / 2.0, float(height * 0.45)], "role": "pelvis"},
            {"name": "torso", "parent": "hip", "pos": [width / 2.0, float(height * 0.55)], "aim": [width / 2.0, float(height * 0.25)], "role": "torso"},
        ],
        "slots": [
            {"name": "torso", "bone": "torso", "attachment": "torso", "part": "torso"},
        ],
        "ik": [],
        "chains": {}, "motion": {"hip": {"ty": [[4.0, 2, 0.0]]}},
    }
    rig_dir = root / "rig"
    build_rig(parts_dir, rig_spec, rig_dir, preset="agile_full", gain=1.0)
    return rig_dir


class TestExportProfile4K(unittest.TestCase):
    def test_default_profile_is_torchlight_web_60_dual_tier(self):
        prof = normalize_export_profile()
        self.assertEqual(prof["size_preset"], "torchlight_web_60")
        self.assertEqual(prof["align"], "bottom_center")
        self.assertEqual(prof["upscale_policy"], "no_upscale")
        self.assertEqual(prof["formats"], ["torchlight_web"])
        self.assertEqual(prof["fps"], 60)
        self.assertEqual(DEFAULT_EXPORT_PROFILE["size_preset"], "torchlight_web_60")
        self.assertEqual(DEFAULT_EXPORT_PROFILE["formats"], ["torchlight_web"])

        # Huge 4K portrait stays within 1920 visible width (<=3840 SBS H.264 HW decode) and preserves aspect
        tr_big = compute_canvas_transform(3000, 4000, {"size_preset": "torchlight_web_60"})
        self.assertLessEqual(tr_big["out_w"], 1920)
        self.assertLessEqual(tr_big["out_h"], 2160)
        self.assertEqual(tr_big["out_w"] % 2, 0)
        self.assertEqual(tr_big["out_h"] % 2, 0)
        self.assertAlmostEqual(tr_big["out_w"] / tr_big["out_h"], 3000 / 4000, delta=0.01)

        # Native portrait <= 1920x2160 is kept 1:1 without upscaling or aspect distortion
        tr_native = compute_canvas_transform(1334, 1568, {"size_preset": "torchlight_web_60"})
        self.assertEqual((tr_native["out_w"], tr_native["out_h"]), (1334, 1568))
        self.assertFalse(tr_native["upscaled"])

    def test_4k_presets_and_upscale_policy(self):
        tr_4k_v = compute_canvas_transform(1000, 1800, {"size_preset": "4k_portrait", "upscale_policy": "allow_upscale"})
        self.assertEqual((tr_4k_v["out_w"], tr_4k_v["out_h"]), (2160, 3840))
        self.assertTrue(tr_4k_v["upscaled"])
        self.assertGreater(tr_4k_v["scale"], 1.9)
        self.assertAlmostEqual(
            tr_4k_v["offset_y"] + tr_4k_v["scaled_h"],
            round(3840 * (1.0 - 0.03)),
            delta=2,
        )

        tr_no_up = compute_canvas_transform(1000, 1800, {"size_preset": "4k_portrait", "upscale_policy": "no_upscale"})
        self.assertEqual((tr_no_up["out_w"], tr_no_up["out_h"]), (2160, 3840))
        self.assertEqual(tr_no_up["scale"], 1.0)
        self.assertFalse(tr_no_up["upscaled"])

        tr_4k_h = compute_canvas_transform(1920, 1080, {"size_preset": "4k_landscape"})
        self.assertEqual((tr_4k_h["out_w"], tr_4k_h["out_h"]), (3840, 2160))

        tr_edge = compute_canvas_transform(1500, 2000, {"size_preset": "4k_long_edge"})
        self.assertEqual(max(tr_edge["out_w"], tr_edge["out_h"]), 4096)
        self.assertEqual(tr_edge["out_w"] % 2, 0)
        self.assertEqual(tr_edge["out_h"] % 2, 0)

    def test_fit_frame_premultiplied_lanczos_has_no_dark_edge_halo(self):
        frame = np.zeros((100, 100, 4), dtype=np.uint8)
        frame[20:80, 20:80] = (230, 150, 50, 255)
        fitted, tr = fit_frame_to_profile(frame, {"size_preset": "custom", "width": 240, "height": 240, "align": "center"})
        self.assertEqual(fitted.shape, (240, 240, 4))
        self.assertTrue(tr["upscaled"])
        self.assertTrue((fitted[..., :3] <= fitted[..., 3:4]).all())
        st = straight_alpha(fitted)
        semi = (st[..., 3] > 30) & (st[..., 3] < 245)
        if semi.any():
            self.assertGreater(float(st[semi, 0].mean()), 190.0)
            self.assertGreater(float(st[semi, 1].mean()), 115.0)

    def test_preprocess_preserves_4k_resolution_with_4096_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "portrait_4k.png"
            dst = root / "out.png"
            img = Image.new("RGBA", (2160, 3840), (120, 140, 180, 255))
            img.save(src)
            res = preprocess_portrait(src, dst, max_long_edge=MAX_LONG_EDGE_4K)
            self.assertFalse(res["resized"])
            self.assertEqual(res["new_size"], [2160, 3840])
            with Image.open(dst) as saved:
                self.assertEqual(saved.size, (2160, 3840))

    def test_build_rig_4k_height_scale_not_clamped_at_135(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_1k = _make_minimal_rig(root / "r1", width=600, height=1080, character="c1k")
            rig_4k = _make_minimal_rig(root / "r4", width=1800, height=3240, character="c4k")
            d1 = json.loads((rig_1k / "c1k.spine.json").read_text(encoding="utf-8"))
            d4 = json.loads((rig_4k / "c4k.spine.json").read_text(encoding="utf-8"))
            t1 = (d1["animations"]["idle"]["bones"].get("hip") or d1["animations"]["idle"]["bones"]["torso"]).get("translate") or []
            t4 = (d4["animations"]["idle"]["bones"].get("hip") or d4["animations"]["idle"]["bones"]["torso"]).get("translate") or []
            max_y1 = max((abs(float(k.get("y", 0.0))) for k in t1), default=0.0)
            max_y4 = max((abs(float(k.get("y", 0.0))) for k in t4), default=0.0)
            self.assertGreater(max_y1, 0.1)
            self.assertGreater(max_y4 / max_y1, 2.2)

    def test_export_job_with_profile_4k_transparent_web_and_scaled_spine_zip(self):
        ff = find_ffmpeg()
        if not ff:
            self.skipTest("ffmpeg binary unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_dir = _make_minimal_rig(root / "work", width=120, height=160, character="hero4k")
            signoff = root / "user-signoff.json"
            signoff.write_text(json.dumps({"decision": "pass", "reviewer": "tester"}), encoding="utf-8")

            out_dir = root / "export_4k"
            res = export_job_with_profile(
                rig_dir,
                out_dir,
                {
                    "size_preset": "4k_portrait",
                    "formats": ["transparent_web", "spine_package"],
                    "fps": 30,
                },
                character="hero4k",
                user_signoff_path=signoff,
                ffmpeg_bin=ff,
                max_frames=2,
                require_approved=True,
            )
            self.assertEqual(res["target_size"], [2160, 3840])
            self.assertTrue((out_dir / "hero4k-poster.webp").is_file())
            self.assertTrue((out_dir / "hero4k-alpha-vp9.webm").is_file())
            self.assertTrue((out_dir / "hero4k-packed-h264.mp4").is_file())
            self.assertTrue((out_dir / "hero4k-spine42.zip").is_file())
            self.assertGreater((out_dir / "hero4k-alpha-vp9.webm").stat().st_size, 500)
            self.assertGreater((out_dir / "hero4k-packed-h264.mp4").stat().st_size, 500)

            with Image.open(out_dir / "hero4k-poster.webp") as poster:
                self.assertEqual(poster.size, (2160, 3840))
                self.assertEqual(poster.mode, "RGBA")

            with zipfile.ZipFile(out_dir / "hero4k-spine42.zip", "r") as zf:
                spine_json = json.loads(zf.read("hero4k.spine.json").decode("utf-8"))
                self.assertEqual(spine_json["skeleton"]["width"], 2160)
                self.assertEqual(spine_json["skeleton"]["height"], 3840)

            scaled_dir = root / "scaled_1080"
            scale_spine_rig_to_profile(rig_dir, scaled_dir, {"size_preset": "1080p_portrait"})
            ren = SpineRenderer(scaled_dir)
            self.assertEqual((ren.width, ren.height), (1080, 1920))
            f0 = ren.frame(0.0)
            self.assertEqual(f0.shape, (1920, 1080, 4))
            self.assertTrue((f0[..., 3] > 200).any())

    def test_failed_video_files_are_removed_when_the_package_still_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_dir = _make_minimal_rig(root / "work", width=120, height=160, character="hero4k")
            signoff = root / "user-signoff.json"
            signoff.write_text(json.dumps({"decision": "pass", "reviewer": "tester"}), encoding="utf-8")
            out_dir = root / "export"
            out_dir.mkdir(parents=True)
            (out_dir / "hero4k-preview-dark.mp4").write_bytes(b"old-dark")
            (out_dir / "hero4k-preview-light.mp4").write_bytes(b"old-light")

            def fail_preview(frames, path, **kwargs):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(b"partial-mp4")
                raise RuntimeError("ffmpeg failed")

            with patch("src.export.export_profile.find_ffmpeg", return_value="ffmpeg"), \
                    patch("src.export.export_profile.write_preview_mp4", side_effect=fail_preview):
                res = export_job_with_profile(
                    rig_dir, out_dir,
                    {"size_preset": "1080p_portrait", "formats": ["preview_mp4", "spine_package"], "fps": 30},
                    character="hero4k", user_signoff_path=signoff, max_frames=1, require_approved=True,
                )
            self.assertEqual((out_dir / "hero4k-preview-dark.mp4").read_bytes(), b"old-dark")
            self.assertEqual((out_dir / "hero4k-preview-light.mp4").read_bytes(), b"old-light")
            self.assertTrue((out_dir / "hero4k-spine42.zip").is_file())
            self.assertTrue(any("视频未生成" in note for note in res["notices"]))

            def fail_torchlight(rig_dir, out_dir, **kwargs):
                target = Path(out_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target / "idle-high-packed.mp4").write_bytes(b"partial-mp4")
                raise RuntimeError("torchlight failed")

            torch_dir = root / "torch"
            torch_dir.mkdir(parents=True)
            (torch_dir / "idle-high-packed.mp4").write_bytes(b"old-high")
            with patch("src.export.export_profile.export_torchlight_web_package", side_effect=fail_torchlight):
                res = export_job_with_profile(
                    rig_dir, torch_dir,
                    {"size_preset": "torchlight_web_60", "formats": ["torchlight_web", "spine_package"], "fps": 60},
                    character="hero4k", user_signoff_path=signoff, max_frames=1, require_approved=True,
                )
            self.assertEqual((torch_dir / "idle-high-packed.mp4").read_bytes(), b"old-high")
            self.assertTrue((torch_dir / "hero4k-spine42.zip").is_file())
            self.assertTrue(any("视频未生成" in note for note in res["notices"]))

            def fail_transparent(frames, out_dir, **kwargs):
                target = Path(out_dir)
                target.mkdir(parents=True, exist_ok=True)
                (target / "hero4k-alpha-vp9.webm").write_bytes(b"partial-webm")
                raise RuntimeError("vp9 failed")

            def keep_preview(frames, path, **kwargs):
                Path(path).write_bytes(b"ok-mp4")
                return Path(path)

            both_dir = root / "both"
            both_dir.mkdir(parents=True)
            (both_dir / "hero4k-alpha-vp9.webm").write_bytes(b"old-vp9")
            with patch("src.export.export_profile.find_ffmpeg", return_value="ffmpeg"), \
                    patch("src.export.export_profile._export_transparent_frames", side_effect=fail_transparent), \
                    patch("src.export.export_profile.write_preview_mp4", side_effect=keep_preview):
                res = export_job_with_profile(
                    rig_dir, both_dir,
                    {"size_preset": "1080p_portrait",
                     "formats": ["transparent_web", "preview_mp4", "spine_package"], "fps": 30},
                    character="hero4k", user_signoff_path=signoff, max_frames=1, require_approved=True,
                )
            self.assertEqual((both_dir / "hero4k-alpha-vp9.webm").read_bytes(), b"old-vp9")
            self.assertTrue((both_dir / "hero4k-preview-dark.mp4").is_file())
            self.assertTrue((both_dir / "hero4k-preview-light.mp4").is_file())
            self.assertTrue((both_dir / "hero4k-spine42.zip").is_file())
            self.assertTrue(any("视频未生成" in note for note in res["notices"]))

    def test_failed_video_rollback_restores_already_overwritten_predecessors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_dir = _make_minimal_rig(root / "work", width=120, height=160, character="hero4k")
            signoff = root / "user-signoff.json"
            signoff.write_text(json.dumps({"decision": "pass", "reviewer": "tester"}), encoding="utf-8")
            out_dir = root / "export"
            out_dir.mkdir(parents=True)
            (out_dir / "hero4k-preview-dark.mp4").write_bytes(b"old-dark")
            (out_dir / "hero4k-preview-light.mp4").write_bytes(b"old-light")

            def overwrite_then_fail(frames, path, **kwargs):
                # The dark preview write fully succeeds (clobbering old-dark);
                # only the light preview write fails afterwards, so rollback
                # must restore dark as well as light.
                if str(path).endswith("preview-light.mp4"):
                    raise RuntimeError("ffmpeg failed")
                Path(path).write_bytes(b"new-dark")
                return Path(path)

            with patch("src.export.export_profile.find_ffmpeg", return_value="ffmpeg"), \
                    patch("src.export.export_profile.write_preview_mp4", side_effect=overwrite_then_fail):
                res = export_job_with_profile(
                    rig_dir, out_dir,
                    {"size_preset": "1080p_portrait", "formats": ["preview_mp4", "spine_package"], "fps": 30},
                    character="hero4k", user_signoff_path=signoff, max_frames=1, require_approved=True,
                )
            self.assertEqual((out_dir / "hero4k-preview-dark.mp4").read_bytes(), b"old-dark")
            self.assertEqual((out_dir / "hero4k-preview-light.mp4").read_bytes(), b"old-light")
            self.assertTrue((out_dir / "hero4k-spine42.zip").is_file())
            self.assertTrue(any("视频未生成" in note for note in res["notices"]))
            self.assertFalse(list(out_dir.glob("*.cindy-restore-tmp")))

    def test_symlink_output_path_is_rejected_before_video_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_dir = _make_minimal_rig(root / "work", width=120, height=160, character="hero4k")
            signoff = root / "user-signoff.json"
            signoff.write_text(json.dumps({"decision": "pass", "reviewer": "tester"}), encoding="utf-8")

            precious = root / "precious-target.webm"
            precious.write_bytes(b"precious-bytes")
            out_dir = root / "export"
            out_dir.mkdir(parents=True)
            (out_dir / "hero4k-alpha-vp9.webm").symlink_to(precious)

            with patch("src.export.export_profile.find_ffmpeg", return_value="ffmpeg"):
                with self.assertRaises(ValueError):
                    export_job_with_profile(
                        rig_dir, out_dir,
                        {"size_preset": "1080p_portrait",
                         "formats": ["transparent_web", "spine_package"], "fps": 30},
                        character="hero4k", user_signoff_path=signoff, max_frames=1, require_approved=True,
                    )
            self.assertEqual(precious.read_bytes(), b"precious-bytes")
            self.assertTrue((out_dir / "hero4k-alpha-vp9.webm").is_symlink())

    def test_export_torchlight_web_60_dual_tier_bt709_and_multicore_parity(self):
        ff = find_ffmpeg()
        if not ff:
            self.skipTest("ffmpeg binary unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_dir = _make_minimal_rig(root / "work", width=160, height=220, character="tl_hero")
            signoff = root / "user-signoff.json"
            signoff.write_text(json.dumps({"decision": "pass", "reviewer": "tester"}), encoding="utf-8")

            out_single = root / "tl_single"
            out_multi = root / "tl_multi"

            res1 = export_torchlight_web_package(
                rig_dir,
                out_single,
                character="tl_hero",
                label="测试英雄",
                profile={"size_preset": "torchlight_web_60", "fps": 60, "render_workers": 1, "h264_preset": "fast"},
                ffmpeg_bin=ff,
                max_frames=10,
                user_signoff_path=signoff,
                require_approved=True,
            )
            res2 = export_torchlight_web_package(
                rig_dir,
                out_multi,
                character="tl_hero",
                label="测试英雄",
                profile={"size_preset": "torchlight_web_60", "fps": 60, "render_workers": 2, "h264_preset": "fast"},
                ffmpeg_bin=ff,
                max_frames=10,
                user_signoff_path=signoff,
                require_approved=True,
            )

            self.assertEqual(res1["workers_used"], 1)
            self.assertEqual(res2["workers_used"], 2)
            self.assertEqual(res1["high_encoded_size"], res2["high_encoded_size"])
            self.assertEqual(res1["mobile_encoded_size"], res2["mobile_encoded_size"])

            for out_dir in (out_single, out_multi):
                for fname in ("idle-high-packed.mp4", "idle-mobile-packed.mp4", "poster.webp", "media.json"):
                    self.assertTrue((out_dir / fname).is_file(), f"missing {fname}")

            m1 = json.loads((out_single / "media.json").read_text(encoding="utf-8"))
            m2 = json.loads((out_multi / "media.json").read_text(encoding="utf-8"))
            self.assertEqual(m1["role"], "tl_hero")
            self.assertEqual(m1["label"], "测试英雄")
            self.assertEqual(m1["fps"], 60)
            self.assertEqual(m1["frames"], 10)
            self.assertEqual(m1["packing"], "side-by-side")
            self.assertEqual(m1["rgbAlphaMode"], "premultiplied")
            self.assertEqual(m1["rgbRect"], [0, 0, 0.5, 1])
            self.assertEqual(m1["alphaRect"], [0.5, 0, 0.5, 1])
            self.assertIsNone(m1["crop"])
            self.assertEqual(m1["master"]["width"], 160)
            self.assertEqual(m1["master"]["height"], 220)
            self.assertEqual(len(m1["master"]["alphaUnionBBox"]), 4)
            self.assertEqual(m1["poster"]["sha256"], m2["poster"]["sha256"])

            for vkey in ("high", "mobile"):
                v = m1["variants"][vkey]
                vp = out_single / v["src"]
                self.assertEqual(v["bytes"], vp.stat().st_size)
                self.assertEqual(v["sha256"], hashlib.sha256(vp.read_bytes()).hexdigest())
                self.assertEqual(v["encodedWidth"], v["visibleWidth"] * 2)
                self.assertLessEqual(v["encodedWidth"], 3840)
                self.assertEqual(len(v["crop"]), 6)
                self.assertEqual(v["encoding"]["colorspace"], "bt709")

                probe = subprocess.run([ff, "-i", str(vp)], capture_output=True, text=True)
                self.assertIn("60 fps", probe.stderr)
                self.assertIn("bt709", probe.stderr)
                self.assertIn("yuv420p", probe.stderr)

                f0_png = root / f"f0_{vkey}.png"
                subprocess.run(
                    [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(vp), "-vframes", "1", str(f0_png)],
                    check=True,
                )
                arr = np.asarray(Image.open(f0_png).convert("RGB"), dtype=np.int16)
                w = arr.shape[1] // 2
                left_rgb, right_a = arr[:, :w], arr[:, w:, 0]
                bg = left_rgb[right_a < 10]
                self.assertTrue(bg.size > 0)
                self.assertLessEqual(float(np.median(bg)), 2.0)
                self.assertLessEqual(float(np.percentile(bg, 95)), 6.0)
                self.assertTrue((right_a > 200).any())


    def test_renderer_render_scale_and_4k_layer_materialization_budget(self):
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig_dir = _make_minimal_rig(root / "work", width=160, height=220, character="scale_hero")
            ren_half = SpineRenderer(rig_dir, render_scale=0.5)
            self.assertEqual((ren_half.width, ren_half.height), (80, 110))
            f0 = ren_half.frame(0.0)
            self.assertEqual(f0.shape, (110, 80, 4))
            self.assertTrue((f0[..., 3] > 200).any())

            # Verify 4K multi-layer manifest (>128M total pixels) passes budget check
            src_path = root / "src_4k.png"
            layer_path = root / "layer_4k.png"
            img = Image.new("RGBA", (4096, 4096), (0, 0, 0, 0))
            px = np.zeros((4096, 4096, 4), dtype=np.uint8)
            px[100:200, 100:200] = (200, 120, 60, 255)
            Image.fromarray(px).save(src_path)
            Image.fromarray(px).save(layer_path)
            sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
            pieces = []
            for idx in range(10):  # 10 * 4096 * 4096 = 167.7M > old 128M cap
                pieces.append({
                    "id": f"part_{idx}",
                    "module_id": f"part_{idx}",
                    "parent": None if idx == 0 else "part_0",
                    "kind": "rigid",
                    "pivot": [150, 150],
                    "draw_order": idx,
                    "image": str(layer_path),
                    "sha256": sha,
                    "provenance": {
                        "operation": "local-direct-split",
                        "source_asset_sha256": sha,
                        "result_asset_sha256": sha,
                        "transform": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                        "local_derivation": {"method": "edge_refined_seed_mask", "parent_aligned_sha256": sha},
                    },
                })
            out = materialize_canvas_layer_parts(
                {
                    "version": 1,
                    "material_mode": "canvas_layers",
                    "source_image": str(src_path),
                    "source_sha256": sha,
                    "image_size": [4096, 4096],
                    "pieces": pieces,
                },
                root / "parts_4k",
                evidence_root=root,
            )
            self.assertEqual(len(out["parts"]), 10)


if __name__ == "__main__":
    unittest.main()
