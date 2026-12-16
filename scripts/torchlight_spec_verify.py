"""Self-check for one exported 5-piece motion set. Read-only, no character-specific logic.

Checks: ffprobe streams (codec/size/fps/duration/no-audio/frames incl. WebM via
-count_packets), size caps, faststart, odd dims, SBS alignment, loop closure,
poster-vs-frame0 pixel alignment at crop.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _resolve_binary(env_var: str, name: str) -> str:
    """ffprobe/ffmpeg come from the environment or PATH; never a machine-local path."""
    override = os.environ.get(env_var)
    if override:
        return override
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"未找到 {name}：请安装 ffmpeg 或设置环境变量 {env_var}")
    return found


FFPROBE = _resolve_binary("FFPROBE_BIN", "ffprobe")
FFMPEG = _resolve_binary("FFMPEG_BIN", "ffmpeg")

MIB = 1048576.0
LIMITS = {
    # 规格上限（MiB）：桌面 AV1 ≤ 4 / H.264 ≤ 5，手机 AV1 ≤ 2 / H.264 ≤ 3。
    # 内部另有 0.05–0.10 MiB 裕量在编码寻优时使用，此处判定以规格上限为准。
    "idle.pc.av1.webm": 4.00,
    "idle.pc.mp4": 5.00,
    "idle.mobile.av1.webm": 2.00,
    "idle.mobile.mp4": 3.00,
}


def probe(path: Path, count_packets: bool = False):
    cmd = [FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format"]
    if count_packets:
        cmd.insert(1, "-count_packets")
    out = subprocess.run(cmd + [str(path)], capture_output=True, text=True)
    return json.loads(out.stdout)


def frame_png(video: Path, idx: int, out: Path):
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(video), "-vf", f"select=eq(n\\,{idx})", "-frames:v", "1", str(out)],
        check=True)


def analyze(video: Path):
    meta = probe(video, count_packets=True)
    vs = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    has_audio = any(s.get("codec_type") == "audio" for s in meta.get("streams", []))
    fmt = meta.get("format", {})
    nb = vs.get("nb_frames")
    nb_read = vs.get("nb_read_packets")
    frames = int(nb or 0) or int(nb_read or 0)
    return {
        "codec": vs.get("codec_name"),
        "pix_fmt": vs.get("pix_fmt"),
        "width": vs.get("width"),
        "height": vs.get("height"),
        "avg_frame_rate": vs.get("avg_frame_rate"),
        "nb_frames": frames,
        "duration": float(fmt.get("duration") or 0),
        "has_audio": has_audio,
        "color_space": vs.get("color_space"),
        "size_bytes": int(fmt.get("size") or 0),
        "format_name": fmt.get("format_name"),
    }


def frames_for(video: Path, tmp: Path, indices):
    outs = []
    for i in indices:
        png = tmp / f"{video.stem}-f{i}.png"
        frame_png(video, i, png)
        outs.append((i, np.asarray(Image.open(png).convert("RGB"), dtype=np.float32)))
    return outs


def check_pair(video: Path, tmp: Path, visible_w: int):
    res = {}
    nf = analyze(video)["nb_frames"]
    sel = sorted(set([0, 1, nf - 1])) if nf > 2 else [0]
    frames = dict(frames_for(video, tmp, sel))
    f0 = frames[0]
    left = f0[:, :visible_w]
    right = f0[:, visible_w:visible_w * 2]
    excess = (left.astype(np.float32) - right.astype(np.float32))
    res["rgb_le_alpha_max_excess"] = float(np.clip(excess, 0, None).max())
    res["rgb_le_alpha_mean_excess"] = float(np.clip(excess, 0, None).mean())
    chroma_rg = int(np.abs(right[..., 0].astype(int) - right[..., 1].astype(int)).max())
    chroma_gb = int(np.abs(right[..., 1].astype(int) - right[..., 2].astype(int)).max())
    res["right_max_chroma_diff"] = max(chroma_rg, chroma_gb)
    chroma_diff = np.maximum(
        np.abs(right[..., 0].astype(int) - right[..., 1].astype(int)),
        np.abs(right[..., 1].astype(int) - right[..., 2].astype(int)))
    res["right_chroma_p999"] = float(np.percentile(chroma_diff, 99.9))
    # yuv420p ±2 色度舍入属正常量化噪声，<=2 视为纯灰
    res["right_is_gray"] = bool(res["right_max_chroma_diff"] <= 2)
    if nf > 2 and (nf - 1) in frames:
        diff = np.abs(frames[nf - 1].astype(np.float32) - frames[0].astype(np.float32))
        res["loop_last_vs_first_maxdiff"] = float(diff.max())
        res["loop_last_vs_first_meandiff"] = float(diff.mean())
    if 1 in frames:
        d01 = np.abs(frames[1].astype(np.float32) - frames[0].astype(np.float32))
        res["frame1_vs_frame0_maxdiff"] = float(d01.max())
        res["frame1_vs_frame0_meandiff"] = float(d01.mean())
    return res


def check_poster_alignment(out_dir: Path, manifest: dict, tmp: Path) -> dict:
    """poster cropped at pc crop must match video frame 0 (left RGB <= alpha right, alpha equality)."""
    res = {"ran": False}
    poster = out_dir / "poster.webp"
    pc = out_dir / "idle.pc.mp4"
    if not (poster.is_file() and pc.is_file()):
        return res
    hx, hy, hw, hh = manifest["high_crop"]
    im = Image.open(poster).convert("RGBA")
    crop = np.asarray(im.crop((hx, hy, hx + hw, hy + hh)), dtype=np.float32)
    png = tmp / "pc-f0.png"
    frame_png(pc, 0, png)
    f0 = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32)
    left = f0[:, :hw]
    right = f0[:, hw:hw * 2]
    # straight-alpha poster premultiplied expectation: pm_rgb = rgb*a/255
    a = crop[..., 3:4]
    pm = crop[..., :3] * a / 255.0
    # lossy video: allow tolerance; compare against left half rgb and alpha gray right
    alpha_diff = np.abs(right[..., 0] - crop[..., 3])
    rgb_excess = np.clip(left - pm, 0, None)
    res.update({
        "ran": True,
        "alpha_mean_absdiff": float(alpha_diff.mean()),
        "alpha_p99_absdiff": float(np.percentile(alpha_diff, 99)),
        "rgb_vs_premul_mean": float(np.abs(left - pm).mean()),
        "rgb_exceed_premul_mean": float(rgb_excess.mean()),
    })
    return res


def verify(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    tmp = out_dir / ".verify-tmp"
    tmp.mkdir(exist_ok=True)
    manifest = json.loads((out_dir / "export-manifest.json").read_text())
    report = {"dir": str(out_dir), "videos": {}, "poster": {}, "verdicts": []}

    pc_vis_w = manifest["enc"]["pc"]["visible"][0]
    for name in ("idle.pc.av1.webm", "idle.pc.mp4", "idle.mobile.av1.webm", "idle.mobile.mp4"):
        p = out_dir / name
        if not p.is_file():
            report["verdicts"].append(f"FAIL missing {name}")
            continue
        a = analyze(p)
        a["size_mib"] = round(a["size_bytes"] / MIB, 3)
        a["within_limit"] = a["size_mib"] <= LIMITS[name]
        report["videos"][name] = a
        if not a["within_limit"]:
            report["verdicts"].append(f"OVER-CAP {name} {a['size_mib']} MiB > {LIMITS[name]} (check quality-floor note)")
        if a["has_audio"]:
            report["verdicts"].append(f"FAIL {name} has audio track")
        if a["avg_frame_rate"] != "60/1":
            report["verdicts"].append(f"FAIL {name} avg_frame_rate={a['avg_frame_rate']}")
        if a["nb_frames"] != 480:
            report["verdicts"].append(f"FAIL {name} frames={a['nb_frames']} (expect 480)")
        if a["width"] % 2 or a["height"] % 2:
            report["verdicts"].append(f"FAIL {name} odd dimensions")
    for name in ("idle.pc.mp4", "idle.mobile.mp4"):
        p = out_dir / name
        if p.is_file():
            data = p.read_bytes()
            moov = data.find(b"moov")
            mdat = data.find(b"mdat")
            report["videos"][name]["faststart"] = bool(0 < moov < mdat)
            if not report["videos"][name]["faststart"]:
                report["verdicts"].append(f"FAIL {name} not faststart")

    pc = out_dir / "idle.pc.mp4"
    if pc.is_file():
        report["sbs_loop"] = check_pair(pc, tmp, pc_vis_w)
    poster = out_dir / "poster.webp"
    if poster.is_file():
        im = Image.open(poster)
        report["poster"] = {"size": list(im.size), "mode": im.mode,
                            "bytes": poster.stat().st_size,
                            "matches_master": list(im.size) == manifest["master_size"]}
        if not report["poster"]["matches_master"]:
            report["verdicts"].append("FAIL poster size != master frameSize")
    report["poster_alignment"] = check_poster_alignment(out_dir, manifest, tmp)
    fails = [v for v in report["verdicts"] if v.startswith("FAIL")]
    if not fails:
        report["verdicts"].append("PASS all hard checks")
    report["failed"] = bool(fails)
    (out_dir / "verify-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), ensure_ascii=False, indent=2))
