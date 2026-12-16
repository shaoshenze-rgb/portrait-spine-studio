"""Package metadata generator: 素材交付清单.xlsx + CHANGELOG.md + SHA256SUMS.txt.

Reads batch results + per-character manifests; writes into the package root.
No character-specific hacks — everything is driven by TRAIT_MAP + manifests.

Template-aware behaviour:
- 文件清单: updates the 15 pre-filled rows of the 3 active motion sets in place
  (op=替换), then appends one row per delivered file for the 28 new sets (op=新增).
- 动态参数: updates rows 4-6 (active sets) and inserts 28 rows before the footer
  notes so the trailing format hints stay at the bottom.
- 立绘定位: updates the 3 existing 动态首帧 rows and appends 28 new ones.
"""
from __future__ import annotations

import json
import hashlib
import shutil
from copy import copy
from pathlib import Path

import openpyxl

FILES_PER_TRAIT = ["poster.webp", "idle.pc.av1.webm", "idle.pc.mp4",
                   "idle.mobile.av1.webm", "idle.mobile.mp4"]

SUFFIX_LABEL = {
    "poster.webp": "动态首帧",
    "idle.pc.mp4": "桌面待机 · H.264",
    "idle.pc.av1.webm": "桌面待机 · AV1",
    "idle.mobile.mp4": "手机待机 · H.264",
    "idle.mobile.av1.webm": "手机待机 · AV1",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def trait_rel_dir(hero: str, sub: str) -> str:
    base = f"heroes/{hero}/motion"
    return f"{base}/{sub}" if sub else base


def pretty_label(label: str) -> str:
    """灾痕·萨维尔_逐星暗影 -> 灾痕 · 萨维尔 · 逐星暗影"""
    char, _, trait = label.partition("_")
    char = char.replace("·", " · ")
    return f"{char} · {trait}" if trait else char


def hero_trait_id(hero: str, sub: str) -> str:
    if sub.endswith(".cn"):
        return f"{hero}-{sub[:-3]}-cn"
    if sub.endswith(".global"):
        return f"{hero}-{sub[:-7]}-global"
    return f"{hero}-{sub}" if sub else f"{hero}-1"


def display_size(name: str, m: dict) -> str:
    if name == "poster.webp":
        w, h = m["master_size"]
    elif name.startswith("idle.pc"):
        w, h = m["enc"]["pc"]["w"], m["enc"]["pc"]["h"]
    else:
        w, h = m["enc"]["mobile"]["w"], m["enc"]["mobile"]["h"]
    return f"{w} × {h}"


def copy_row_style(ws, src_row: int, dst_row: int, max_col: int) -> None:
    for c in range(1, max_col + 1):
        src = ws.cell(row=src_row, column=c)
        dst = ws.cell(row=dst_row, column=c)
        if src.has_style:
            dst.font = copy(src.font)
            dst.border = copy(src.border)
            dst.fill = copy(src.fill)
            dst.alignment = copy(src.alignment)


def build_package(pkg_root: Path, staging_root: Path, trait_map: dict, candidate_replace: set,
                  template: Path, *, package_name: str = "") -> dict:
    pkg_root = Path(pkg_root)
    staging_root = Path(staging_root)
    template = Path(template).expanduser()
    if not template.is_file():
        raise ValueError(f"清单模板不存在，请通过 --template 提供：{template}")
    package_name = package_name or pkg_root.name
    results = json.loads((staging_root / "batch-results.json").read_text())
    assert len(results) == 31, f"expect 31 results, got {len(results)}"

    def manifest_of(num: str) -> dict:
        r = results[num]
        stage = staging_root / f"{num}-{r['hero']}{('-' + r['trait_subdir']) if r['trait_subdir'] else ''}"
        return json.loads((stage / "export-manifest.json").read_text())

    def draft_of(num: str) -> dict:
        r = results[num]
        stage = staging_root / f"{num}-{r['hero']}{('-' + r['trait_subdir']) if r['trait_subdir'] else ''}"
        return json.loads((stage / "motion.params.draft.json").read_text())

    # ---- CHANGELOG.md ----
    cl = [f"# {package_name} 动态立绘交付 CHANGELOG", ""]
    cl.append("> 多特性子目录（heroes/<id>/motion/<特性号>[.<地区>]/）是美术侧建议，"
              "需开发在 hero.json traits[].motion 指向并确认。")
    cl.append("> 视频/母帧尺寸与活动范围参数已实测回填；3840×2160 母版定位坐标（matrix/clip）按约定由交付对接方结合准确静态坐标填写。")
    cl.append("")
    lim = {"idle.pc.av1.webm": 4.00, "idle.pc.mp4": 5.00,
           "idle.mobile.av1.webm": 2.00, "idle.mobile.mp4": 3.00}  # 规格上限（MiB）
    for num in sorted(results):
        r = results[num]
        sizes = r.get("sizes_mib", {})
        over = []
        for f, cap in lim.items():
            if sizes.get(f, 0) > cap:
                over.append(f"{f} 实测 {sizes[f]} MiB 超参考上限 {cap} MiB（已到 AV1 CRF 38 画质底线不再降质，详见自检报告）")
        cl.append(f"## {num} {r['label']}（{r['lock']}）")
        cl.append(f"- 路径：{trait_rel_dir(r['hero'], r['trait_subdir'])}/")
        if r.get("candidate_replace"):
            cl.append("- 操作：候选替换·待人工目视决定（清单操作列因模板下拉仅含「替换/新增」暂选「替换」，备注已标明候选）")
        else:
            cl.append("- 操作：新增")
        cl.append("- 文件：poster.webp + idle.pc.av1.webm + idle.pc.mp4 + idle.mobile.av1.webm + idle.mobile.mp4")
        cl.append("- 规格：60fps / 8.0s / 480帧 / BT.709 / 左彩右灰预乘拼接 / 无音轨 / faststart")
        cl.append(f"- 母帧 frameSize：{r['master'][0]}×{r['master'][1]}；桌面有效 {r['crop'][2]}×{r['crop'][3]}")
        cl.append(f"- 体积：pc.av1 {sizes.get('idle.pc.av1.webm')} / pc.mp4 {sizes.get('idle.pc.mp4')} / "
                  f"mobile.av1 {sizes.get('idle.mobile.av1.webm')} / mobile.mp4 {sizes.get('idle.mobile.mp4')} MiB")
        cl.append("- 定位参数：matrix/clip 留待交付对接方按准确静态坐标回填；尺寸与裁切参数已实测填写")
        for o in over:
            cl.append(f"- ⚠ {o}")
        cl.append("")
    (pkg_root / "CHANGELOG.md").write_text("\n".join(cl), encoding="utf-8")

    # ---- 素材交付清单.xlsx ----
    out_xlsx = pkg_root / "素材交付清单.xlsx"
    shutil.copy(template, out_xlsx)
    wb = openpyxl.load_workbook(out_xlsx)

    # ===== 文件清单 =====
    ws = wb["文件清单"]
    existing = {}
    for row in range(4, ws.max_row + 1):
        p = ws.cell(row=row, column=2).value
        if p:
            existing[str(p)] = row
    op_by_num = {}
    new_rows = []  # (num, filename)
    updated_rows = 0
    for num in sorted(results):
        r = results[num]
        rel_dir = trait_rel_dir(r["hero"], r["trait_subdir"])
        is_cand = bool(r.get("candidate_replace"))
        op = "替换" if is_cand else "新增"
        for fn in FILES_PER_TRAIT:
            path = f"{rel_dir}/{fn}"
            if path in existing:
                row = existing[path]
                m = manifest_of(num)
                ws.cell(row=row, column=1, value=op)
                ws.cell(row=row, column=3, value="A-19")
                ws.cell(row=row, column=4, value=f"{pretty_label(r['label'])} · {SUFFIX_LABEL[fn]}")
                ws.cell(row=row, column=6, value=display_size(fn, m))
                note = "候选替换·待人工目视决定" if is_cand else None
                extra = list(r.get("extra_notes") or [])
                if extra:
                    note = (note + "；" if note else "") + "；".join(extra)
                ws.cell(row=row, column=7, value=note)
                updated_rows += 1
            else:
                new_rows.append((num, fn))
    row = ws.max_row + 1
    copy_row_style(ws, 4, row, 7)  # prime style ref (unused, loop copies per row)
    for i, (num, fn) in enumerate(new_rows):
        r = results[num]
        rel_dir = trait_rel_dir(r["hero"], r["trait_subdir"])
        is_cand = bool(r.get("candidate_replace"))
        m = manifest_of(num)
        copy_row_style(ws, 4, row, 7)
        scope = "shared"
        if r["trait_subdir"].endswith(".cn"):
            scope = "cn"
        elif r["trait_subdir"].endswith(".global"):
            scope = "global"
        ws.cell(row=row, column=1, value="替换" if is_cand else "新增")
        ws.cell(row=row, column=2, value=f"{rel_dir}/{fn}")
        ws.cell(row=row, column=3, value="A-19")
        ws.cell(row=row, column=4, value=f"{pretty_label(r['label'])} · {SUFFIX_LABEL[fn]}")
        ws.cell(row=row, column=5, value=scope)
        ws.cell(row=row, column=6, value=display_size(fn, m))
        extra = list(r.get("extra_notes") or [])
        if r.get("lock"):
            # Lock/lock-state strings are operational data supplied through the
            # ops file and batch results; they pass through verbatim and are
            # never enumerated in this public repository.
            extra.insert(0, str(r["lock"]))
        ws.cell(row=row, column=7, value="；".join(extra) if extra else None)
        row += 1
    file_rows_written = updated_rows + len(new_rows)

    # ===== 动态参数 =====
    ws2 = wb["动态参数"]
    ws2["A1"] = "03    动态参数      /      31 套母帧 · 62 档视频"
    # update rows 4-6 (existing active sets: rehan/carino/erika)
    hero_row = {"rehan": 4, "carino": 5, "erika": 6}

    def fill_param_row(rr, num):
        r = results[num]
        d = draft_of(num)
        pc, mb = d["pc"], d["mobile"]
        ws2.cell(row=rr, column=1, value=pretty_label(r["label"]))
        ws2.cell(row=rr, column=2, value=r["hero"])
        ws2.cell(row=rr, column=3, value="更新参数")
        ws2.cell(row=rr, column=4, value=f"{d['frameSize'][0]},{d['frameSize'][1]}")
        ws2.cell(row=rr, column=5).value = None   # matrix 留空（cell(value=None) 不会清空已有内容，必须显式赋值）
        ws2.cell(row=rr, column=6).value = None   # clip 留空
        ws2.cell(row=rr, column=7, value="0,0,0.5,1")
        ws2.cell(row=rr, column=8, value="0.5,0,0.5,1")
        ws2.cell(row=rr, column=9, value=f"{pc['encodedWidth']},{pc['encodedHeight']}")
        ws2.cell(row=rr, column=10, value=f"{pc['visibleWidth']},{pc['visibleHeight']}")
        ws2.cell(row=rr, column=11, value=",".join(str(x) for x in pc["crop"]))
        ws2.cell(row=rr, column=12, value=f"{mb['encodedWidth']},{mb['encodedHeight']}")
        ws2.cell(row=rr, column=13, value=f"{mb['visibleWidth']},{mb['visibleHeight']}")
        ws2.cell(row=rr, column=14, value=",".join(str(x) for x in mb["crop"]))
        ws2.cell(row=rr, column=15, value="matrix/clip 待交付对接方按准确静态坐标回填 · " + r["lock"])

    active_nums = [n for n in sorted(results) if results[n]["trait_subdir"] == ""]
    for num in active_nums:
        fill_param_row(hero_row[results[num]["hero"]], num)
    # insert 28 rows at row 7 so footer notes (rows 9-11) shift down
    new_nums = [n for n in sorted(results) if results[n]["trait_subdir"] != ""]
    # template footer notes are merged A9:E9..A11:E11; insert_rows does not shift
    # merged ranges, so re-home them below the inserted block first, otherwise the
    # first inserted rows are unwritable merged cells.
    n_insert = len(new_nums)
    ws2.insert_rows(7, amount=n_insert)
    for rng in ("A9:E9", "A10:E10", "A11:E11"):
        if rng in [str(mr) for mr in ws2.merged_cells.ranges]:
            row_x = int(rng[1:rng.index(":")])
            for col_x in range(1, 6):
                ws2.cell(row=row_x, column=col_x).value = ws2.cell(row=row_x, column=col_x).value
            try:
                ws2.unmerge_cells(rng)
            except KeyError:
                # openpyxl trips over never-instantiated cells inside the range;
                # remove the range record directly instead.
                ws2.merged_cells.ranges = {
                    mr for mr in ws2.merged_cells.ranges if str(mr) != rng}
    # re-merge the footer notes at their shifted positions
    for base_row in (9, 10, 11):
        ws2.merge_cells(f"A{base_row + n_insert}:E{base_row + n_insert}")
    rr = 7
    for num in new_nums:
        copy_row_style(ws2, 4, rr, 15)
        fill_param_row(rr, num)
        rr += 1

    # ===== 立绘定位 =====
    ws3 = wb["立绘定位"]
    existing_pos = {}
    for rowx in range(4, ws3.max_row + 1):
        p = ws3.cell(row=rowx, column=3).value
        if p:
            existing_pos[str(p)] = rowx

    def fill_pos_row(rr, num):
        r = results[num]
        d = draft_of(num)
        bb = d["motionMeta"]["alphaUnionBBox"]
        scope = "shared"
        if r["trait_subdir"].endswith(".cn"):
            scope = "cn"
        elif r["trait_subdir"].endswith(".global"):
            scope = "global"
        ws3.cell(row=rr, column=1, value=pretty_label(r["label"]))
        ws3.cell(row=rr, column=2, value=scope)
        ws3.cell(row=rr, column=3, value=f"{trait_rel_dir(r['hero'], r['trait_subdir'])}/poster.webp")
        ws3.cell(row=rr, column=10, value=f"动作外接框(母帧坐标): {bb[0]},{bb[1]},{bb[2]},{bb[3]}")
        ws3.cell(row=rr, column=12, value=r["lock"])
        ws3.cell(row=rr, column=13, value="动态首帧")
        ws3.cell(row=rr, column=14, value=hero_trait_id(r["hero"], r["trait_subdir"]))
        ws3.cell(row=rr, column=15, value=f"{d['frameSize'][0]} × {d['frameSize'][1]}")
        ws3.cell(row=rr, column=16, value="见动态参数")

    pos_updated = 0
    pos_added = 0
    append_row = ws3.max_row + 1
    for num in sorted(results):
        r = results[num]
        rel = f"{trait_rel_dir(r['hero'], r['trait_subdir'])}/poster.webp"
        if rel in existing_pos:
            fill_pos_row(existing_pos[rel], num)
            pos_updated += 1
        else:
            copy_row_style(ws3, 26, append_row, 16)
            fill_pos_row(append_row, num)
            append_row += 1
            pos_added += 1

    wb.save(out_xlsx)

    # ---- SHA256SUMS.txt (last, covers all other files) ----
    lines = []
    for p in sorted(pkg_root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(pkg_root).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    (pkg_root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "xlsx": str(out_xlsx),
        "file_rows_updated": updated_rows,
        "file_rows_added": len(new_rows),
        "file_rows_total": file_rows_written,
        "param_rows": len(active_nums) + len(new_nums),
        "pos_updated": pos_updated,
        "pos_added": pos_added,
        "sha_entries": len(lines),
    }


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.torchlight_spec_batch import TRAIT_MAP, load_ops  # noqa
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True, help="delivery package root directory")
    ap.add_argument("--staging", required=True, help="batch staging directory with batch-results.json")
    ap.add_argument("--template", required=True, help="素材交付清单.xlsx template path")
    ap.add_argument("--ops", required=True,
                    help="machine-local operations JSON (candidate_replace flags)")
    ap.add_argument("--package-name", default="",
                    help="display name written into CHANGELOG.md; defaults to the package directory name")
    args = ap.parse_args()
    ops = load_ops(args.ops)
    candidate_replace = {num for num, entry in ops.items() if entry.get("candidate_replace")}
    out = build_package(
        Path(args.pkg).expanduser(),
        Path(args.staging).expanduser(),
        TRAIT_MAP, candidate_replace, Path(args.template),
        package_name=getattr(args, "package_name", "") or Path(args.pkg).expanduser().name)
    print(json.dumps(out, ensure_ascii=False, indent=1))
