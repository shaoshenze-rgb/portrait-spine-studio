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

# Trait catalog verified against torchlight-web official portraits.
# value: (hero_id, trait_subdir or "" for root motion, label)
# Operational data (rig source paths, lock states, candidate-replacement
# selection) is deliberately NOT in this public repository: it lives in a
# machine-local operations JSON passed via --ops. Schema:
#   {"characters": {"01": {"rig": "/abs/path/to/canvas-rN/rig",
#                          "lock": "已锁", "candidate_replace": false}, ...}}
TRAIT_MAP = {
    "01": ("savier", "1", "灾痕·萨维尔_逐星暗影"),
    "02": ("youga", "1", "时空见证者·尤加_时空幻象"),
    "03": ("youga", "2", "时空见证者·尤加_时空流逝"),
    "04": ("youga", "3", "时空见证者·尤加_最终之人"),
    "05": ("erika", "", "猫眼·艾瑞卡_疾风追猎"),
    "06": ("erika", "2", "猫眼·艾瑞卡_电光猫影"),
    "07": ("erika", "3", "猫眼·艾瑞卡_寻仇之刺"),
    "08": ("rehan", "", "狂人·雷恩_怒火"),
    "09": ("rehan", "2", "狂人·雷恩_怒影"),
    "10": ("carino", "", "圣枪·卡里诺_荣光游侠"),
    "11": ("carino", "2", "卡里诺·至暗掠影"),
    "12": ("carino", "3.cn", "卡里诺·战火狂徒-国内版"),
    "13": ("carino", "3.global", "卡里诺·战火狂徒-国际版"),
    "14": ("gemma", "1", "吉玛·冰火融合"),
    "15": ("gemma", "2", "吉玛·冰结之心"),
    "16": ("gemma", "3", "吉玛·欢愉之焰"),
    "17": ("thea", "1", "希雅·众神之伟智"),
    "18": ("thea", "2", "希雅·众神之化身"),
    "19": ("thea", "3", "希雅·渎神"),
    "20": ("moto", "1", "莫托·号令征召"),
    "21": ("moto", "2", "莫托·冲锋征召"),
    "22": ("bing", "1", "宾·爆破新星"),
    "23": ("bing", "2", "宾·创想鬼才"),
    "24": ("iris", "1", "伊瑞斯·生长的微风"),
    "25": ("iris", "2", "伊瑞斯·守望的暖风"),
    "26": ("rosa", "1", "罗莎·圣庭战车"),
    "27": ("rosa", "2", "罗莎·无垢之刃"),
    "28": ("selena", "1", "赛琳娜·与海潮同歌"),
    "29": ("selena", "2", "赛琳娜·与深海共舞"),
    "30": ("sage", "1.cn", "赛琪·甘草前调-和谐版"),
    "31": ("sage", "1", "赛琪·甘草前调-原版"),
}


def load_ops(ops_path) -> dict:
    """Read the machine-local operations file (rig paths, lock states,
    candidate-replacement selection). Missing file or missing character
    entries fail loudly — silent falls back would export the wrong rig."""
    path = Path(ops_path).expanduser()
    data = json.loads(path.read_text(encoding="utf-8"))
    characters = data.get("characters")
    if not isinstance(characters, dict) or not characters:
        raise ValueError(f"ops 文件缺少 characters 映射：{path}")
    return characters


def resolve_rigs(ops: dict) -> dict:
    rigs = {}
    for num in TRAIT_MAP:
        entry = ops.get(num) or {}
        rig = entry.get("rig")
        if not rig:
            raise ValueError(f"ops 文件缺少 {num} 号的 rig 路径")
        rigs[num] = Path(rig).expanduser()
    return {k: rigs[k] for k in sorted(rigs)}


def motion_dir(pkg_root: Path, hero: str, sub: str) -> Path:
    base = pkg_root / "heroes" / hero / "motion"
    return base / sub if sub else base


def run_batch(chars, pkg_root: Path, staging_root: Path, ops: dict, *, fps=60, workers=2,
              pc_target_visible_h=1120):
    ff = find_ffmpeg()
    rigs = resolve_rigs(ops)
    target_dirs = []
    for num in chars:
        hero, sub, _label = TRAIT_MAP[num]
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
        hero, sub, label = TRAIT_MAP[num]
        entry = ops.get(num) or {}
        lock = entry.get("lock", "")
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
            "candidate_replace": bool(entry.get("candidate_replace")),
            "extra_notes": list(entry.get("extra_notes") or []),
        }
        print(f"[{num}] done in {results[num]['wall']}s -> {dest}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", default="",
                    help="comma list, e.g. 10,11; empty = all 01..31")
    ap.add_argument("--ops", required=True,
                    help="machine-local operations JSON with per-character rig paths and lock states")
    ap.add_argument("--pkg", required=True, help="delivery package root directory")
    ap.add_argument("--staging", required=True, help="render/encode staging directory")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pc-target-visible-h", type=int, default=1120)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    ops = load_ops(args.ops)
    chars = [c.strip().zfill(2) for c in args.chars.split(",") if c.strip()] or [
        f"{i:02d}" for i in range(1, 32)]
    if args.dry_run:
        rigs = resolve_rigs(ops)
        for num in chars:
            hero, sub, label = TRAIT_MAP[num]
            entry = ops.get(num) or {}
            print(num, hero, sub or "(root)", label, entry.get("lock", ""), rigs[num])
        return
    pkg = Path(args.pkg).expanduser()
    staging = Path(args.staging).expanduser()
    staging.mkdir(parents=True, exist_ok=True)
    results = run_batch(
        chars, pkg, staging, ops, workers=args.workers,
        pc_target_visible_h=args.pc_target_visible_h)
    out_path = staging / "batch-results.json"
    merged = {}
    if out_path.is_file():
        merged = json.loads(out_path.read_text())
    merged.update(results)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
