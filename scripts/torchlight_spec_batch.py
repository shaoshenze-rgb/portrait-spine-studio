"""Batch driver for the 31-character Torchlight spec export (final packing spec B).

Layout:
  torchlight-motion-20261216/
    heroes/<hero>/motion/            <- erika/carino/rehan trait-1 only (root)
    heroes/<hero>/motion/<trait-no>[.<region>]/  <- all other traits
    素材交付清单.xlsx CHANGELOG.md SHA256SUMS.txt

Compute red line: max 3 heavyweight processes total; characters run strictly
sequentially, each with 2 render workers (encoders mostly idle-wait).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.torchlight_spec_export import export_character_spec  # noqa: E402
from src.render.renderer import find_ffmpeg  # noqa: E402

HOME = Path.home()
MAIN_PROJ = HOME / "Documents/claude_code_ssz/projects/portrait-spine-studio"

FIRST_BATCH = {
    "01": "98cac72b2a4b/canvas-r3/rig", "02": "2b7eb80dda3a/canvas-r3/rig",
    "03": "316d31cc6125/canvas-r2/rig", "04": "bd53716a545f/canvas-r3/rig",
    "05": "0075e68c01ca/canvas-r3/rig", "06": "c4a6f65c0cc0/canvas-r2/rig",
    "07": "51812edab57d/canvas-r3/rig", "08": "4e9e6f53d628/canvas-r3/rig",
    "09": "4eb6acdba8f7/canvas-r1/rig",
}

# Visually verified against torchlight-web official portraits (2026-12-16).
# value: (hero_id, trait_subdir or "" for root motion, label, lock_status)
TRAIT_MAP = {
    # 01-09 verified by lead (batch.json original filenames + pixel comparison); 10-31 visually verified
    "01": ("savier", "1", "灾痕·萨维尔_逐星暗影", "已锁"),
    "02": ("youga", "1", "时空见证者·尤加_时空幻象", "已锁"),
    "03": ("youga", "2", "时空见证者·尤加_时空流逝", "已锁"),
    "04": ("youga", "3", "时空见证者·尤加_最终之人", "已锁"),
    "05": ("erika", "", "猫眼·艾瑞卡_疾风追猎", "已锁"),
    "06": ("erika", "2", "猫眼·艾瑞卡_电光猫影", "已锁"),
    "07": ("erika", "3", "猫眼·艾瑞卡_寻仇之刺", "已锁"),
    "08": ("rehan", "", "狂人·雷恩_怒火", "已锁"),
    "09": ("rehan", "2", "狂人·雷恩_怒影", "已锁"),
    "10": ("carino", "", "圣枪·卡里诺_荣光游侠", "待老板过目"),
    "11": ("carino", "2", "卡里诺·至暗掠影", "待老板过目"),
    "12": ("carino", "3.cn", "卡里诺·战火狂徒-国内版", "待老板过目"),
    "13": ("carino", "3.global", "卡里诺·战火狂徒-国际版", "待老板过目"),
    "14": ("gemma", "1", "吉玛·冰火融合", "待老板过目"),
    "15": ("gemma", "2", "吉玛·冰结之心", "待老板过目"),
    "16": ("gemma", "3", "吉玛·欢愉之焰", "待老板过目"),
    "17": ("thea", "1", "希雅·众神之伟智", "待老板过目"),
    "18": ("thea", "2", "希雅·众神之化身", "待老板过目·未锁"),
    "19": ("thea", "3", "希雅·渎神", "待老板过目"),
    "20": ("moto", "1", "莫托·号令征召", "待老板过目"),
    "21": ("moto", "2", "莫托·冲锋征召", "待老板过目"),
    "22": ("bing", "1", "宾·爆破新星", "待老板过目·红点例外"),
    "23": ("bing", "2", "宾·创想鬼才", "待老板过目"),
    "24": ("iris", "1", "伊瑞斯·生长的微风", "待老板过目"),
    "25": ("iris", "2", "伊瑞斯·守望的暖风", "待老板过目"),
    "26": ("rosa", "1", "罗莎·圣庭战车", "待老板过目"),
    "27": ("rosa", "2", "罗莎·无垢之刃", "待老板过目"),
    "28": ("selena", "1", "赛琳娜·与海潮同歌", "待老板过目"),
    "29": ("selena", "2", "赛琳娜·与深海共舞", "待老板过目"),
    "30": ("sage", "1.cn", "赛琪·甘草前调-和谐版", "待老板过目"),
    "31": ("sage", "1", "赛琪·甘草前调-原版", "待老板过目"),
}

CANDIDATE_REPLACE = {"05", "08", "10"}  # 现役动态3套·候选替换·待老板目视决定


def resolve_rigs():
    rigs = {}
    for num, rel in FIRST_BATCH.items():
        rigs[num] = MAIN_PROJ / ".studio-work" / rel
    snap = REPO / ".studio-work/scratch/live-31-preview/batch-state-snapshot.json"
    data = json.loads(snap.read_text())
    for it in data.get("items", []):
        num = str(it["character"])
        job = it["job_id"]
        rev = it["canvas_revision"]
        rigs[num] = (MAIN_PROJ / ".cindy-worktrees/steady-hodgkin/.studio-work"
                     / job / f"canvas-r{rev}" / "rig")
    return {k: rigs[k] for k in sorted(rigs)}


def motion_dir(pkg_root: Path, hero: str, sub: str) -> Path:
    base = pkg_root / "heroes" / hero / "motion"
    return base / sub if sub else base


def run_batch(chars, pkg_root: Path, staging_root: Path, *, fps=60, workers=2,
              pc_target_visible_h=1120):
    ff = find_ffmpeg()
    rigs = resolve_rigs()
    target_dirs = []
    for num in chars:
        hero, sub, _label, _lock = TRAIT_MAP[num]
        target_dirs.append(str(motion_dir(pkg_root, hero, sub)))
    assert len(set(target_dirs)) == len(target_dirs), (
        f"target dir collision: {sorted(target_dirs)}")
    results = {}
    progress = staging_root / "progress.json"
    prog = json.loads(progress.read_text()) if progress.is_file() else {"done": []}
    for num in chars:
        if num in prog.get("done", []):
            print(f"[{num}] skip (already done per progress.json)", flush=True)
            continue
        hero, sub, label, lock = TRAIT_MAP[num]
        rig = rigs[num]
        # render into staging first, then copy into package
        stage = staging_root / f"{num}-{hero}{('-' + sub) if sub else ''}"
        t0 = time.time()
        manifest = export_character_spec(
            rig, stage, ffmpeg_bin=ff, fps=fps, duration=8.0,
            workers=workers, pc_target_visible_h=pc_target_visible_h,
            char_label=f"{num} {label}")
        dest = motion_dir(pkg_root, hero, sub)
        dest.mkdir(parents=True, exist_ok=True)
        copied = []
        for name in ("poster.webp", "idle.pc.av1.webm", "idle.pc.mp4",
                     "idle.mobile.av1.webm", "idle.mobile.mp4"):
            src = stage / name
            if src.is_file():
                tgt = dest / name
                tgt.write_bytes(src.read_bytes())
                copied.append(name)
        # motion.json draft goes beside for now (positioning matrix TBD)
        draft = stage / "motion.params.draft.json"
        if draft.is_file():
            (dest / "motion.params.draft.json").write_bytes(draft.read_bytes())
        progress = staging_root / "progress.json"
        prog = json.loads(progress.read_text()) if progress.is_file() else {"done": []}
        if num not in prog["done"]:
            prog["done"].append(num)
            progress.write_text(json.dumps(prog, ensure_ascii=False, indent=1))
        results[num] = {
            "hero": hero, "trait_subdir": sub, "label": label, "lock": lock,
            "dest": str(dest), "copied": copied,
            "wall": round(time.time() - t0, 1),
            "sizes_mib": manifest["sizes_mib"],
            "master": manifest["master_size"],
            "crop": manifest["high_crop"],
            "candidate_replace": num in CANDIDATE_REPLACE,
        }
        print(f"[{num}] done in {results[num]['wall']}s -> {dest}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", default="",
                    help="comma list, e.g. 10,11; empty = all 01..31")
    ap.add_argument("--pkg", default=os.path.expanduser(
        "~/Documents/claude_code_ssz/tmp/torchlight-motion-20261216"))
    ap.add_argument("--staging", default=os.path.expanduser(
        "~/Documents/claude_code_ssz/tmp/torchlight-motion-staging/batch"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pc-target-visible-h", type=int, default=1120)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    chars = [c.strip().zfill(2) for c in args.chars.split(",") if c.strip()] or [
        f"{i:02d}" for i in range(1, 32)]
    if args.dry_run:
        rigs = resolve_rigs()
        for num in chars:
            hero, sub, label, lock = TRAIT_MAP[num]
            print(num, hero, sub or "(root)", label, lock, rigs[num])
        return
    pkg = Path(args.pkg)
    staging = Path(args.staging)
    staging.mkdir(parents=True, exist_ok=True)
    results = run_batch(
        chars, pkg, staging, workers=args.workers,
        pc_target_visible_h=args.pc_target_visible_h)
    out_path = staging / "batch-results.json"
    merged = {}
    if out_path.is_file():
        merged = json.loads(out_path.read_text())
    merged.update(results)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
