"""Issue #18 hard gates: required splits and rigid zero-deformation.

Either failure refuses preview and export. Soft chain meshes stay allowed.
A grouped rigid arm (one piece for the whole limb) satisfies that side when a
clean upper/forearm split is not available. A missing arm does not.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFORMING_RECIPES = {
    "limb", "dual_limb", "planted", "contact_dist", "linear_x", "linear_y", "radial",
}
SOFT_RECIPES = {"chain"}
ARM_SIDES = (
    ("左", "l", "left"),
    ("右", "r", "right"),
)


def _text(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _part_row(part: Any) -> Dict[str, str]:
    if isinstance(part, str):
        return {"name": _text(part), "role": "", "side": "", "label": part}
    name = _text(part.get("name") or part.get("id") or part.get("label"))
    role = _text(part.get("role") or part.get("semantic_role") or part.get("part_class"))
    side = _text(part.get("side"))
    label = str(part.get("label") or part.get("name") or part.get("id") or "")
    return {"name": name, "role": role, "side": side, "label": label}


def _side(row: Dict[str, str]) -> str:
    blob = " ".join((row["name"], row["side"], row["label"].lower()))
    if row["side"] in {"l", "left", "左"} or blob.endswith("_l") or "_l_" in blob or blob.startswith("l_") or "左" in row["label"]:
        return "l"
    if row["side"] in {"r", "right", "右"} or blob.endswith("_r") or "_r_" in blob or blob.startswith("r_") or "右" in row["label"]:
        return "r"
    return ""


def _is_armor(row: Dict[str, str]) -> bool:
    blob = row["name"] + " " + row["role"] + " " + row["label"]
    return any(token in blob for token in ("肩甲", "pauldron", "armor", "护甲", "胸甲", "腰甲"))


def _is_head(row: Dict[str, str]) -> bool:
    return row["role"] in {"head", "face"} or row["name"] in {"head", "face"} or "头" in row["label"]


def _is_torso(row: Dict[str, str]) -> bool:
    return row["role"] in {"torso", "body", "chest", "trunk"} or row["name"] in {"torso", "body", "chest"} or "躯干" in row["label"]


def _is_leg(row: Dict[str, str]) -> bool:
    blob = row["name"] + " " + row["role"]
    return any(token in blob for token in ("leg", "thigh", "shin", "脚", "腿"))


def _is_arm_piece(row: Dict[str, str]) -> bool:
    if _is_armor(row):
        return False
    blob = row["name"] + " " + row["role"] + " " + row["label"]
    return any(token in blob for token in ("arm", "forearm", "upper_arm", "lower_arm", "手", "臂"))


def _arm_level(row: Dict[str, str]) -> str:
    blob = row["name"] + " " + row["role"] + " " + row["label"]
    if any(token in blob for token in ("forearm", "lower_arm", "前臂", "小臂")):
        return "fore"
    if any(token in blob for token in ("upper_arm", "上臂", "大臂")):
        return "upper"
    if "hand" == row["role"] or row["name"] in {"hand", "hand_l", "hand_r"}:
        return "fore"
    return "group"


def _full_body(rows: Sequence[Dict[str, str]], spec: Dict[str, Any]) -> bool:
    if spec.get("requiredSplit") is True:
        return True
    if _text(spec.get("anatomy")) in {"full", "humanoid_full"}:
        return True
    has_torso = any(_is_torso(row) for row in rows)
    has_leg = any(_is_leg(row) for row in rows)
    has_arm = any(_is_arm_piece(row) for row in rows)
    return bool(has_torso and has_leg) or bool(has_torso and has_arm and spec.get("requiredSplit") is not False)


def required_split_gaps(parts: Optional[Iterable[Any]], spec: Optional[Dict[str, Any]] = None) -> List[str]:
    spec = spec or {}
    rows = [_part_row(part) for part in (parts or ())]
    if not _full_body(rows, spec):
        return []
    gaps: List[str] = []
    if not any(_is_head(row) for row in rows):
        gaps.append("缺了头")
    if not any(_is_torso(row) for row in rows):
        gaps.append("缺了躯干")
    for label, side, _english in ARM_SIDES:
        owned = [row for row in rows if _is_arm_piece(row) and _side(row) == side]
        levels = {_arm_level(row) for row in owned}
        if "group" in levels or {"upper", "fore"} <= levels:
            continue
        gaps.append(f"缺了{label}上臂")
        gaps.append(f"缺了{label}前臂（含手）")
    if not any(_is_leg(row) for row in rows):
        gaps.append("缺了腿")
    return gaps


def _soft_skin(name: str, row: Dict[str, Any]) -> bool:
    recipe = row.get("recipe")
    if recipe in SOFT_RECIPES:
        return True
    role = _text(row.get("semantic_role") or row.get("role"))
    kind = _text(row.get("kind") or row.get("motion_type"))
    if role in {"soft", "hair", "cloth", "cape", "ribbon"} or kind == "soft":
        return True
    blob = _text(name)
    return any(token in blob for token in ("hair", "cape", "cloth", "ribbon", "scarf", "skirt"))


def _scale_bad(value: Any) -> bool:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return abs(float(value) - 1.0) > 1e-3
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return any(_scale_bad(item) for item in value[:2])
    return False


def rigid_deformation_gaps(spec: Dict[str, Any], scales: Optional[Dict[str, Any]] = None) -> List[str]:
    gaps: List[str] = []
    skin = spec.get("skin") or {}
    extra = scales or spec.get("rigidScales") or {}
    for name, row in skin.items():
        if not isinstance(row, dict) or _soft_skin(str(name), row):
            continue
        recipe = row.get("recipe")
        label = str(row.get("label") or name)
        if row.get("type") == "mesh" and recipe not in (None, "rigid"):
            gaps.append(f"{label}不能套软网，也不能拉伸")
            continue
        if any(_scale_bad(row.get(key)) for key in ("scale", "scaleX", "scaleY", "sx", "sy")):
            gaps.append(f"{label}不能套软网，也不能拉伸")
        elif _scale_bad(extra.get(name)):
            gaps.append(f"{label}不能套软网，也不能拉伸")
    for bone in spec.get("bones") or []:
        if not isinstance(bone, dict):
            continue
        role = _text(bone.get("role"))
        if role == "soft":
            continue
        if any(_scale_bad(bone.get(key)) for key in ("scale", "scaleX", "scaleY")):
            gaps.append(f"{bone.get('name') or '骨骼'}不能拉伸")
    return gaps


def evaluate_v2(spec: Optional[Dict[str, Any]], parts: Optional[Iterable[Any]] = None,
                scales: Optional[Dict[str, Any]] = None,
                diagnostics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    spec = spec or {}
    split = required_split_gaps(parts if parts is not None else spec.get("parts"), spec)
    deformed = rigid_deformation_gaps(spec, scales)
    diagnostics = diagnostics or {}
    rest = diagnostics.get("original_rest")
    if rest is None:
        rest_check = (diagnostics.get("hardGates") or {}).get("rest_diff") or {}
        if "passed" in rest_check:
            rest = bool(rest_check.get("passed"))
    holes = diagnostics.get("no_gaps")
    motion = diagnostics.get("visible_motion")
    lights = [
        {"id": "split", "label": "该拆的都拆开了", "pass": not split},
        {"id": "rigid", "label": "硬的部位没有被拉变形", "pass": not deformed},
        {"id": "rest", "label": "静帧还能对上原画", "pass": rest},
        {"id": "gaps", "label": "没有成块露底、滑步或首尾跳帧", "pass": holes},
        {"id": "motion", "label": "主体真的在动", "pass": motion},
    ]
    reasons = split + deformed
    note = "硬的部位整块跟着骨头转，头发披风才允许飘。"
    if reasons:
        note = "；".join(reasons)
    return {"pass": not reasons, "reasons": reasons, "lights": lights, "note": note,
            "preview": not reasons, "export": not reasons}


def admission_error(spec: Optional[Dict[str, Any]], parts: Optional[Iterable[Any]] = None,
                    scales: Optional[Dict[str, Any]] = None) -> Optional[str]:
    report = evaluate_v2(spec, parts, scales)
    if report["pass"]:
        return None
    return "还不能进预览，也不能导出：" + "；".join(report["reasons"])
