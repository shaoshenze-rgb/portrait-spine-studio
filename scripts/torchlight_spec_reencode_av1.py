"""Targeted AV1 re-encode from lossless master frames (never re-transcodes lossy output).

Renders the PC side-by-side raw stream once per character using the exact geometry
recorded in its export manifest, then runs a slow/high-compression SVT-AV1 encode
(preset 4, tune=0) with a fine CRF ladder, keeping the first result that lands
within the size cap. Generic — no character-specific logic.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.export.export_profile import (  # noqa: E402
    _pack_sbs_premultiplied,
    _resize_premultiplied_lanczos,
    _sha256_file,
)
from src.render.renderer import SpineRenderer  # noqa: E402
from scripts.torchlight_spec_export import encode_with_crf_search  # noqa: E402

_WORKER_RENDERER = None


def _worker_init(rig_dir_str: str, render_scale: float) -> None:
    global _WORKER_RENDERER
    _WORKER_RENDERER = SpineRenderer(rig_dir_str, render_scale=render_scale)


def _worker_render_pc(task):
    idx, t, high_crop, master_w, master_h = task
    r = _WORKER_RENDERER
    raw_pm = r.frame(t)
    if raw_pm.shape[1] != master_w or raw_pm.shape[0] != master_h:
        master_pm = _resize_premultiplied_lanczos(raw_pm, master_w, master_h)
    else:
        master_pm = raw_pm
    hx, hy, hw, hh = high_crop
    return idx, _pack_sbs_premultiplied(master_pm[hy:hy + hh, hx:hx + hw]).tobytes()


def render_pc_raw(manifest: dict, raw_path: Path, *, fps: int, workers: int) -> float:
    """Render all frames of the PC SBS stream into raw_path. Returns seconds."""
    rig = manifest["rig_dir"]
    scale = manifest["render_scale"]
    master_w, master_h = manifest["master_size"]
    high_crop = manifest["high_crop"]
    total = manifest["frames"]
    duration = manifest["duration"]
    enc_w = manifest["enc"]["pc"]["w"]
    enc_h = manifest["enc"]["pc"]["h"]
    expected = enc_w * enc_h * 3
    t0 = time.time()
    tasks = [(idx, (idx / float(fps)) % duration, high_crop, master_w, master_h)
             for idx in range(total)]
    os.environ["PYTHONPATH"] = str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")
    with raw_path.open("wb") as fout:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                 initargs=(rig, scale)) as pool:
            in_flight = max(workers * 2, 8)
            pending = deque()
            it = iter(tasks)
            for _ in range(min(in_flight, total)):
                pending.append(pool.submit(_worker_render_pc, next(it)))
            while pending:
                idx, data = pending.popleft().result()
                nt = next(it, None)
                if nt is not None:
                    pending.append(pool.submit(_worker_render_pc, nt))
                assert len(data) == expected, f"frame size {len(data)} != {expected}"
                fout.write(data)
    return time.time() - t0


def reencode_character(manifest_path: Path, out_path: Path, staging_dir: Path, *,
                       ffmpeg_bin: str, workers: int, crf_ladder, cap_bytes: int,
                       av1_preset: int, av1_tune) -> dict:
    m = json.loads(manifest_path.read_text())
    fps = m["fps"]
    enc = m["enc"]["pc"]
    staging_dir.mkdir(parents=True, exist_ok=True)
    raw = staging_dir / "pc.raw.rgb"
    render_s = render_pc_raw(m, raw, fps=fps, workers=workers)
    # render pool is closed at this point; now encode single-process
    t1 = time.time()
    result = encode_with_crf_search(
        ffmpeg_bin, raw, out_path, "av1", enc_w=enc["w"], enc_h=enc["h"], fps=fps,
        crf_ladder=crf_ladder, size_cap_bytes=cap_bytes, threads=4,
        av1_preset=av1_preset, av1_tune=av1_tune)
    encode_s = time.time() - t1
    raw.unlink(missing_ok=True)
    return {
        "manifest": str(manifest_path),
        "out": str(out_path),
        "render_seconds": round(render_s, 1),
        "encode_seconds": round(encode_s, 1),
        "crf": result["crf"],
        "bytes": result["bytes"],
        "size_mib": round(result["bytes"] / 1048576, 3),
        "within_cap": result["within_cap"],
        "attempts": [{**a, "mib": round(a["bytes"] / 1048576, 3)} for a in result["attempts"]],
        "sha256": result["sha256"],
        "geometry": {
            "master": m["master_size"], "crop": m["high_crop"],
            "enc": enc, "frames": m["frames"], "fps": fps,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--staging", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--crf-ladder", default="34,36,38,40,42,44")
    ap.add_argument("--cap-mib", type=float, default=3.98)
    ap.add_argument("--av1-preset", type=int, default=4)
    ap.add_argument("--av1-tune", type=int, default=0)
    args = ap.parse_args()
    from src.render.renderer import find_ffmpeg  # noqa
    ff = find_ffmpeg()
    ladder = [int(x) for x in args.crf_ladder.split(",")]
    res = reencode_character(
        Path(args.manifest), Path(args.out), Path(args.staging),
        ffmpeg_bin=ff, workers=args.workers, crf_ladder=ladder,
        cap_bytes=int(args.cap_mib * 1048576), av1_preset=args.av1_preset,
        av1_tune=args.av1_tune)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
