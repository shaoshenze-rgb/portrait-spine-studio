"""Aggregate self-check: runs verify on all 31 staging exports, writes
selfcheck-report.json + selfcheck-report.md into the selfcheck dir."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.torchlight_spec_verify import verify  # noqa: E402

MIB = 1048576.0


def run_selfcheck(staging_root: Path, selfcheck_dir: Path, trait_map: dict, *, package_name: str = "") -> dict:
    staging_root = Path(staging_root)
    selfcheck_dir = Path(selfcheck_dir)
    selfcheck_dir.mkdir(parents=True, exist_ok=True)
    package_name = package_name or selfcheck_dir.name
    per_char = {}
    hard_fails = []
    over_caps = []
    for x in sorted(staging_root.iterdir()):
        if not x.is_dir() or x.name.startswith("."):
            continue
        num = x.name.split("-", 1)[0]
        if not (x / "export-manifest.json").is_file():
            continue
        rep = verify(x)
        per_char[num] = rep
        for v in rep["verdicts"]:
            if v.startswith("FAIL"):
                hard_fails.append(f"{num}: {v}")
            elif v.startswith("OVER-CAP"):
                over_caps.append(f"{num}: {v}")
    summary = {
        "characters": len(per_char),
        "hard_fail_count": len(hard_fails),
        "hard_fails": hard_fails,
        "over_cap_count": len(over_caps),
        "over_caps": over_caps,
        "per_char": {k: {
            "failed": v["failed"],
            "videos": {n: {
                "codec": a["codec"], "size_mib": a["size_mib"], "frames": a["nb_frames"],
                "duration": a["duration"], "fps": a["avg_frame_rate"], "wh": f"{a['width']}x{a['height']}",
                "audio": a["has_audio"], "faststart": a.get("faststart"),
            } for n, a in v["videos"].items()},
            "sbs_loop": v.get("sbs_loop"),
            "poster_alignment": v.get("poster_alignment"),
            "verdicts": v["verdicts"],
        } for k, v in per_char.items()},
    }
    (selfcheck_dir / "selfcheck-report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))

    md = [f"# 动态立绘交付自检报告（{package_name}）", ""]
    md.append(f"- 角色数：{summary['characters']}")
    md.append(f"- 硬失败数：{summary['hard_fail_count']}")
    md.append(f"- 超参考上限（画质底线内如实记录）：{summary['over_cap_count']}")
    md.append("")
    md.append("## 体积与编码明细（每角色 4 条视频）")
    md.append("")
    md.append("| 角色 | pc.av1 MiB | pc.mp4 MiB | mob.av1 MiB | mob.mp4 MiB | 帧数 | fps | 音轨 | faststart | 结论 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for num in sorted(summary["per_char"]):
        c = summary["per_char"][num]
        v = c["videos"]
        def g(n, k, d=""):
            return v.get(n, {}).get(k, d)
        frames = "/".join(str(g(n, "frames", "?")) for n in ("idle.pc.mp4", "idle.mobile.mp4", "idle.pc.av1.webm", "idle.mobile.av1.webm"))
        fpsv = str(g("idle.pc.mp4", "fps", "?")).replace("/1", "")
        audio = any(g(n, "audio", False) for n in v)
        fast = "/".join(str(g(n, "faststart", "-")) for n in ("idle.pc.mp4", "idle.mobile.mp4"))
        verdict = "FAIL" if c["failed"] else "PASS"
        md.append(f"| {num} | {g('idle.pc.av1.webm','size_mib')} | {g('idle.pc.mp4','size_mib')} | "
                  f"{g('idle.mobile.av1.webm','size_mib')} | {g('idle.mobile.mp4','size_mib')} | "
                  f"{frames} | {fpsv} | {'有' if audio else '无'} | {fast} | {verdict} |")
    md.append("")
    if over_caps:
        md.append("## 超参考上限记录（画质底线内不再压缩，按规格如实备注）")
        for o in over_caps:
            md.append(f"- {o}")
        md.append("")
    if hard_fails:
        md.append("## 硬失败明细")
        for f in hard_fails:
            md.append(f"- {f}")
        md.append("")
    md.append("## 循环与打包通道抽检（pc.mp4）")
    md.append("")
    md.append("| 角色 | 首尾差 mean | 首尾差 max | 帧1-帧0 mean | 右半纯灰 | poster对位 alpha差mean/p99 |")
    md.append("|---|---|---|---|---|---|")
    for num in sorted(summary["per_char"]):
        c = summary["per_char"][num]
        s = c.get("sbs_loop") or {}
        p = c.get("poster_alignment") or {}
        gray = s.get('right_is_gray')
        gray_txt = f"{gray}(maxΔ={s.get('right_max_chroma_diff', '?')})" if gray is not None else "?"
        md.append(f"| {num} | {round(s.get('loop_last_vs_first_meandiff', -1), 3)} | "
                  f"{round(s.get('loop_last_vs_first_maxdiff', -1), 1)} | "
                  f"{round(s.get('frame1_vs_frame0_meandiff', -1), 3)} | {gray_txt} | "
                  f"{round(p.get('alpha_mean_absdiff', -1), 2)}/{round(p.get('alpha_p99_absdiff', -1), 1)} |")
    (selfcheck_dir / "selfcheck-report.md").write_text("\n".join(md), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.torchlight_spec_batch import TRAIT_MAP  # noqa
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True, help="batch staging directory")
    ap.add_argument("--out", required=True, help="selfcheck report output directory")
    ap.add_argument("--package-name", default="",
                    help="display name written into the report header; defaults to the output directory name")
    args = ap.parse_args()
    run_selfcheck(
        Path(args.staging).expanduser(),
        Path(args.out).expanduser(),
        TRAIT_MAP, package_name=args.package_name)
    print("selfcheck written")
