"""Torchlight web spec exporter v2: two-phase render-then-encode, <=2 heavy processes.

Phase A: render 480 frames once with up to 2 worker processes; parent writes
  packed SBS rawvideo streams (pc + mobile) to staging files and poster.webp.
Phase B: render pool fully closed; encode 4 outputs from rawvideo with at most
  2 ffmpeg processes at a time, with adaptive CRF search per target size.
No character-specific logic. Never writes into source rig dirs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.export.export_profile import (  # noqa: E402
    SIZE_PRESETS,
    _compute_mobile_spec,
    _even_dim,
    _pack_sbs_premultiplied,
    _resize_premultiplied_lanczos,
    _sha256_file,
    compute_canvas_transform,
    compute_rig_union_bbox,
)
from src.render.renderer import SpineRenderer, find_ffmpeg, straight_alpha  # noqa: E402

_WORKER_RENDERER = None


def _worker_init(rig_dir_str: str, render_scale: float) -> None:
    global _WORKER_RENDERER
    _WORKER_RENDERER = SpineRenderer(rig_dir_str, render_scale=render_scale)


def _worker_render_frame(task):
    idx, t, high_crop, mob_spec, master_w, master_h, m_full_w, m_full_h = task
    r = _WORKER_RENDERER
    raw_pm = r.frame(t)
    if raw_pm.shape[1] != master_w or raw_pm.shape[0] != master_h:
        master_pm = _resize_premultiplied_lanczos(raw_pm, master_w, master_h)
    else:
        master_pm = raw_pm
    hx, hy, hw, hh = high_crop
    high_bytes = _pack_sbs_premultiplied(master_pm[hy:hy + hh, hx:hx + hw]).tobytes()
    mob_full = _resize_premultiplied_lanczos(master_pm, m_full_w, m_full_h)
    mx, my, mw, mh = mob_spec[2], mob_spec[3], mob_spec[4], mob_spec[5]
    mob_bytes = _pack_sbs_premultiplied(mob_full[my:my + mh, mx:mx + mw]).tobytes()
    f0 = master_pm.tobytes() if idx == 0 else None
    return idx, high_bytes, mob_bytes, f0


def _x264_cmd(ffmpeg_bin: str, out_path: Path, raw_path: Path, *, enc_w: int, enc_h: int,
              fps: int, crf: float, threads: int) -> List[str]:
    gop = max(24, fps * 2)
    return [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{enc_w}x{enc_h}", "-r", str(fps),
        "-i", str(raw_path),
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", str(crf),
        "-g", str(gop), "-bf", "2",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", "-threads", str(threads), "-an",
        str(out_path),
    ]


def _av1_cmd(ffmpeg_bin: str, out_path: Path, raw_path: Path, *, enc_w: int, enc_h: int,
             fps: int, crf: int, preset: int, threads: int, tune: Optional[int] = None) -> List[str]:
    """libsvtav1 command builder.

    preset: 8 = fast/low compression (batch default); 4-5 = slow/high compression,
    use for size-critical re-encodes. tune: SVT-AV1 tune mode (0 = VQ/quality-biased
    per libsvtav1 docs); omitted keeps the encoder default.
    """
    gop = max(24, fps * 2)
    params = f"lp={threads}"
    if tune is not None:
        params += f":tune={tune}"
    return [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{enc_w}x{enc_h}", "-r", str(fps),
        "-i", str(raw_path),
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-c:v", "libsvtav1", "-preset", str(preset), "-crf", str(crf),
        "-g", str(gop), "-pix_fmt", "yuv420p",
        "-svtav1-params", params, "-threads", str(threads), "-an",
        str(out_path),
    ]


def _run_encode(cmd: List[str]) -> Tuple[bool, str]:
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0, (r.stderr or "")[-1500:]


def encode_with_crf_search(
    ffmpeg_bin: str, raw_path: Path, out_path: Path, kind: str,
    *, enc_w: int, enc_h: int, fps: int, crf_ladder: List[float],
    size_cap_bytes: int, threads: int, av1_preset: int = 8,
    av1_tune: Optional[int] = None,
) -> Dict[str, Any]:
    """Encode with adaptive CRF; stops at the first CRF meeting the cap, else keeps the floor CRF result."""
    attempts = []
    final_crf = crf_ladder[-1]
    for crf in crf_ladder:
        final_crf = crf
        if kind == "h264":
            cmd = _x264_cmd(ffmpeg_bin, out_path, raw_path, enc_w=enc_w, enc_h=enc_h,
                            fps=fps, crf=crf, threads=threads)
        else:
            cmd = _av1_cmd(ffmpeg_bin, out_path, raw_path, enc_w=enc_w, enc_h=enc_h,
                           fps=fps, crf=int(crf), preset=av1_preset, threads=threads,
                           tune=av1_tune)
        ok, err = _run_encode(cmd)
        if not ok:
            raise RuntimeError(f"encode failed ({kind} crf={crf}): {err}")
        size = out_path.stat().st_size
        attempts.append({"crf": crf, "bytes": size, "within_cap": size <= size_cap_bytes})
        if size <= size_cap_bytes:
            break
    return {
        "path": str(out_path), "crf": final_crf, "bytes": out_path.stat().st_size,
        "cap_bytes": size_cap_bytes, "within_cap": out_path.stat().st_size <= size_cap_bytes,
        "at_quality_floor": final_crf == crf_ladder[-1] and out_path.stat().st_size > size_cap_bytes,
        "attempts": attempts, "sha256": _sha256_file(out_path),
    }


def export_character_spec(
    rig_dir: Path,
    out_dir: Path,
    *,
    ffmpeg_bin: str,
    fps: int = 60,
    duration: float = 8.0,
    max_frames: Optional[int] = None,
    workers: int = 2,
    enc_threads: int = 4,
    h264_preset: str = "medium",
    pc_target_visible_h: int = 1120,
    mobile_ratio: float = 0.6,
    keep_raw: bool = False,
    char_label: str = "",
    crf_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rig_dir = Path(rig_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    crf_plan = crf_plan or {
        "pc_h264": {"ladder": [19, 21, 23, 25], "cap": int(4.90 * 1048576)},
        "pc_av1": {"ladder": [30, 33, 36, 38], "cap": int(3.95 * 1048576)},
        "mob_h264": {"ladder": [19, 21, 23, 25], "cap": int(2.90 * 1048576)},
        "mob_av1": {"ladder": [30, 33, 36, 38], "cap": int(1.95 * 1048576)},
    }

    # --- geometry: probe once, converge scale so pc visible height ~= target ---
    probe = SpineRenderer(rig_dir)
    tr = compute_canvas_transform(probe.width, probe.height, {"size_preset": "torchlight_web_60"})
    scale = tr["out_w"] / float(probe.width)
    del probe

    renderer = SpineRenderer(rig_dir, render_scale=scale)
    master_w, master_h = renderer.width, renderer.height
    total_frames = max(1, int(round(duration * fps)))
    if max_frames is not None:
        total_frames = min(total_frames, int(max_frames))
    alpha_union_bbox, high_crop = compute_rig_union_bbox(
        renderer, duration, fps, total_frames, target_w=master_w, target_h=master_h)
    hx, hy, hw, hh = high_crop
    if pc_target_visible_h and hh > pc_target_visible_h:
        factor = pc_target_visible_h / float(hh)
        new_scale = scale * factor
        if new_scale < scale:
            renderer = SpineRenderer(rig_dir, render_scale=new_scale)
            scale = new_scale
            master_w, master_h = renderer.width, renderer.height
            alpha_union_bbox, high_crop = compute_rig_union_bbox(
                renderer, duration, fps, total_frames, target_w=master_w, target_h=master_h)
            hx, hy, hw, hh = high_crop

    mob_max = hh * mobile_ratio  # target mobile visible height ~ ratio of pc
    mob_spec = _compute_mobile_spec(master_w, master_h, high_crop, mobile_max_dim=mob_max)
    m_full_w, m_full_h, mx, my, mw, mh = mob_spec

    high_enc_w = (hw + (hw % 2)) * 2
    high_enc_h = hh + (hh % 2)
    mob_enc_w = (mw + (mw % 2)) * 2
    mob_enc_h = mh + (mh % 2)

    # ---------------- Phase A: render + write rawvideo ----------------
    raw_pc = out_dir / ".frames-pc.rgb"
    raw_mob = out_dir / ".frames-mob.rgb"
    t_start = time.time()
    frame0_master_pm: Optional[np.ndarray] = None
    expected_high = high_enc_w * high_enc_h * 3
    expected_mob = mob_enc_w * mob_enc_h * 3
    with raw_pc.open("wb") as fpc, raw_mob.open("wb") as fmb:
        if workers > 1 and total_frames > 4:
            os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
            tasks = [
                (idx, (idx / float(fps)) % duration, high_crop, mob_spec,
                 master_w, master_h, m_full_w, m_full_h)
                for idx in range(total_frames)
            ]
            in_flight = max(workers * 2, 8)
            pending = deque()
            task_iter = iter(tasks)
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                     initargs=(str(rig_dir), scale)) as pool:
                for _ in range(min(in_flight, total_frames)):
                    pending.append(pool.submit(_worker_render_frame, next(task_iter)))
                while pending:
                    idx, high_bytes, mob_bytes, f0 = pending.popleft().result()
                    nt = next(task_iter, None)
                    if nt is not None:
                        pending.append(pool.submit(_worker_render_frame, nt))
                    assert len(high_bytes) == expected_high, f"pc frame size {len(high_bytes)} != {expected_high}"
                    assert len(mob_bytes) == expected_mob, f"mob frame size {len(mob_bytes)} != {expected_mob}"
                    fpc.write(high_bytes)
                    fmb.write(mob_bytes)
                    if idx == 0 and f0 is not None:
                        frame0_master_pm = np.frombuffer(f0, dtype=np.uint8).reshape((master_h, master_w, 4)).copy()
        else:
            for idx in range(total_frames):
                t = (idx / float(fps)) % duration
                raw_pm = renderer.frame(t)
                master_pm = (raw_pm if (raw_pm.shape[1] == master_w and raw_pm.shape[0] == master_h)
                             else _resize_premultiplied_lanczos(raw_pm, master_w, master_h))
                if idx == 0:
                    frame0_master_pm = master_pm.copy()
                high_bytes = _pack_sbs_premultiplied(master_pm[hy:hy + hh, hx:hx + hw]).tobytes()
                mob_full = _resize_premultiplied_lanczos(master_pm, m_full_w, m_full_h)
                mob_bytes = _pack_sbs_premultiplied(mob_full[my:my + mh, mx:mx + mw]).tobytes()
                fpc.write(high_bytes)
                fmb.write(mob_bytes)
    render_seconds = time.time() - t_start
    del renderer  # render pool is closed; phase A ends

    assert frame0_master_pm is not None
    poster_path = out_dir / "poster.webp"
    Image.fromarray(straight_alpha(frame0_master_pm)).save(poster_path, format="WEBP", lossless=True)

    # ---------------- Phase B: encode with adaptive CRF ----------------
    t_enc = time.time()
    enc_results = {}
    ff = ffmpeg_bin
    enc_specs = [
        ("idle.pc.mp4", "h264", raw_pc, high_enc_w, high_enc_h, crf_plan["pc_h264"]),
        ("idle.pc.av1.webm", "av1", raw_pc, high_enc_w, high_enc_h, crf_plan["pc_av1"]),
        ("idle.mobile.mp4", "h264", raw_mob, mob_enc_w, mob_enc_h, crf_plan["mob_h264"]),
        ("idle.mobile.av1.webm", "av1", raw_mob, mob_enc_w, mob_enc_h, crf_plan["mob_av1"]),
    ]
    # at most 2 ffmpeg at a time: run pairs in parallel via threads? simpler: sequential,
    # since each encode is only seconds. Sequential keeps process count minimal.
    for name, kind, raw, ew, eh, plan in enc_specs:
        out_path = out_dir / name
        enc_results[name] = encode_with_crf_search(
            ff, raw, out_path, kind, enc_w=ew, enc_h=eh, fps=fps,
            crf_ladder=plan["ladder"], size_cap_bytes=plan["cap"],
            threads=enc_threads)
    encode_seconds = time.time() - t_enc

    if not keep_raw:
        raw_pc.unlink(missing_ok=True)
        raw_mob.unlink(missing_ok=True)

    files = {
        "poster.webp": poster_path,
        "idle.pc.av1.webm": out_dir / "idle.pc.av1.webm",
        "idle.pc.mp4": out_dir / "idle.pc.mp4",
        "idle.mobile.av1.webm": out_dir / "idle.mobile.av1.webm",
        "idle.mobile.mp4": out_dir / "idle.mobile.mp4",
    }
    sizes = {k: v.stat().st_size for k, v in files.items()}

    motion = {
        "poster": "motion/poster.webp",
        "frameSize": [master_w, master_h],
        "matrix": None,
        "clip": None,
        "rgbRect": [0, 0, 0.5, 1],
        "alphaRect": [0.5, 0, 0.5, 1],
        "pc": {
            "file": "motion/idle.pc.mp4",
            "encodedWidth": high_enc_w, "encodedHeight": high_enc_h,
            "visibleWidth": hw, "visibleHeight": hh,
            "crop": [hx, hy, hw, hh, master_w, master_h],
        },
        "mobile": {
            "file": "motion/idle.mobile.mp4",
            "encodedWidth": mob_enc_w, "encodedHeight": mob_enc_h,
            "visibleWidth": mw, "visibleHeight": mh,
            "crop": [mx, my, mw, mh, m_full_w, m_full_h],
        },
        "motionMeta": {
            "fps": fps, "duration": duration, "frames": total_frames,
            "alphaUnionBBox": alpha_union_bbox, "label": char_label,
        },
    }
    (out_dir / "motion.params.draft.json").write_text(
        json.dumps(motion, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    wall = time.time() - t_start
    manifest = {
        "rig_dir": str(rig_dir), "out_dir": str(out_dir),
        "master_size": [master_w, master_h], "render_scale": scale,
        "fps": fps, "duration": duration, "frames": total_frames,
        "high_crop": [hx, hy, hw, hh], "mob_crop": [mx, my, mw, mh],
        "mob_full": [m_full_w, m_full_h],
        "enc": {
            "pc": {"w": high_enc_w, "h": high_enc_h, "visible": [hw, hh]},
            "mobile": {"w": mob_enc_w, "h": mob_enc_h, "visible": [mw, mh]},
        },
        "alpha_union_bbox": alpha_union_bbox,
        "sizes_bytes": sizes,
        "sizes_mib": {k: round(v / 1048576.0, 3) for k, v in sizes.items()},
        "encode_results": enc_results,
        "wall_seconds": round(wall, 2),
        "render_seconds": round(render_seconds, 2),
        "encode_seconds": round(encode_seconds, 2),
        "sha256": {k: _sha256_file(v) for k, v in files.items()},
    }
    (out_dir / "export-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--enc-threads", type=int, default=4)
    ap.add_argument("--pc-target-visible-h", type=int, default=1120)
    ap.add_argument("--mobile-ratio", type=float, default=0.6)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    ff = find_ffmpeg()
    if not ff:
        raise SystemExit("ffmpeg not found")
    manifest = export_character_spec(
        Path(args.rig), Path(args.out), ffmpeg_bin=ff,
        fps=args.fps, duration=args.duration, max_frames=args.max_frames,
        workers=args.workers, enc_threads=args.enc_threads,
        pc_target_visible_h=args.pc_target_visible_h, mobile_ratio=args.mobile_ratio,
        keep_raw=args.keep_raw, char_label=args.label)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
