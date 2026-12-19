"""Early merged overview: classified parts on the left, pivots on the right."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASS_COLOR = {
    "rigid": (64, 132, 255, 255),
    "soft": (62, 176, 104, 255),
    "static": (150, 150, 150, 255),
}
_FONT_CANDIDATES = (
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
)


def _klass(part: Dict[str, Any]) -> str:
    raw = str(part.get("klass") or part.get("part_class") or part.get("kind") or part.get("motion_type") or "").lower()
    if raw in {"group", "grouped"}:
        return "rigid"
    if raw in CLASS_COLOR:
        return raw
    if raw in {"soft", "cloth", "hair", "cape"}:
        return "soft"
    if raw in {"static", "ground", "shadow"}:
        return "static"
    return "rigid"


def _rgba(part: Dict[str, Any]) -> Optional[np.ndarray]:
    image = part.get("rgba")
    if image is None and part.get("image"):
        with Image.open(part["image"]) as handle:
            image = np.asarray(handle.convert("RGBA"))
    if image is None:
        return None
    return np.asarray(image)


def _tint(image: np.ndarray, color: Tuple[int, int, int, int]) -> Image.Image:
    out = np.array(image, copy=True)
    rgb = np.array(color[:3], dtype=np.float32)
    out[..., :3] = np.clip(out[..., :3].astype(np.float32) * 0.45 + rgb * 0.55, 0, 255).astype(np.uint8)
    out[..., 3] = image[..., 3]
    return Image.fromarray(out, "RGBA")


def _font(size: int) -> ImageFont.ImageFont:
    size = max(8, int(size))
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size, index=0)
    return ImageFont.load_default()


def _metrics(width: int, height: int) -> Dict[str, int]:
    """Scale type, skeleton lines and pivot dots with the source canvas."""
    unit = max(width, height) / 1024.0
    return {
        "title": max(16, int(round(22 * unit))),
        "label": max(12, int(round(15 * unit))),
        "line": max(2, int(round(5 * unit))),
        "dot": max(4, int(round(10 * unit))),
        "margin": max(48, int(round(36 * unit))),
    }


def render_overview(parts: Sequence[Dict[str, Any]], out_path: str | Path, *,
                    canvas: Sequence[int], bones: Optional[Iterable[Dict[str, Any]]] = None,
                    background: Tuple[int, int, int, int] = (22, 24, 28, 255)) -> Path:
    """Write one static sheet. Left tiles are classified; right side is in place."""
    width, height = int(canvas[0]), int(canvas[1])
    if width < 8 or height < 8:
        raise ValueError("总览画布太小")
    metrics = _metrics(width, height)
    title_font = _font(metrics["title"])
    label_font = _font(metrics["label"])
    tiles = []
    for part in parts:
        image = _rgba(part)
        if image is None:
            continue
        tiles.append((part, _tint(image, CLASS_COLOR[_klass(part)])))
    columns = max(1, min(4, int(len(tiles) ** 0.5 + 0.999)))
    rows = max(1, (len(tiles) + columns - 1) // columns)
    cell_w = max(64, width // columns)
    cell_h = max(64, height // max(rows, 1))
    left_w = cell_w * columns
    margin = metrics["margin"]
    sheet_h = max(height, cell_h * rows) + margin + metrics["title"]
    sheet = Image.new("RGBA", (left_w + width + margin, sheet_h), background)
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 12), "部件：蓝=刚体  绿=柔体  灰=静止", font=title_font, fill=(230, 232, 236, 255))
    for index, (part, image) in enumerate(tiles):
        column = index % columns
        row = index // columns
        fitted = image.copy()
        fitted.thumbnail((cell_w - 16, max(16, cell_h - metrics["label"] - 20)))
        x = column * cell_w + 8
        y = margin + row * cell_h
        sheet.alpha_composite(fitted, (x, y))
        draw.text((x, y + fitted.size[1] + 4), str(part.get("label") or part.get("name") or ""),
                  font=label_font, fill=(220, 220, 220, 255))
    origin_x = left_w + margin // 2
    draw.text((origin_x, 12), "原位骨架与旋转支点", font=title_font, fill=(230, 232, 236, 255))
    placed = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ordered = sorted(tiles, key=lambda item: int(item[0].get("z", 0)))
    for part, _image in ordered:
        bbox = part.get("bbox") or [0, 0, _image.size[0], _image.size[1]]
        raw = _rgba(part)
        if raw is None:
            continue
        sprite = Image.fromarray(np.asarray(raw), "RGBA")
        x0 = max(0, int(bbox[0]))
        y0 = max(0, int(bbox[1]))
        if x0 >= width or y0 >= height:
            continue
        placed.alpha_composite(sprite, (x0, y0))
    sheet.alpha_composite(placed, (origin_x, margin))
    overlay = ImageDraw.Draw(sheet)
    bone_pos = {}
    bone_label = {}
    for bone in bones or []:
        pos = bone.get("pos") or bone.get("pivot")
        if not pos or len(pos) < 2:
            continue
        name = str(bone.get("name"))
        bone_pos[name] = (origin_x + float(pos[0]), margin + float(pos[1]))
        if bone.get("label"):
            bone_label[name] = str(bone["label"])
    line_w = metrics["line"]
    for bone in bones or []:
        name = str(bone.get("name"))
        pos = bone_pos.get(name)
        parent = bone_pos.get(str(bone.get("parent")))
        if pos and parent:
            overlay.line([parent, pos], fill=(255, 214, 120, 255), width=line_w)
    dot = metrics["dot"]
    taken = []
    label_h = metrics["label"] + 4
    for name, pos in sorted(bone_pos.items(), key=lambda item: (item[1][1], item[1][0])):
        x, y = pos
        overlay.ellipse((x - dot, y - dot, x + dot, y + dot), fill=(255, 70, 70, 255), outline=(255, 255, 255, 255), width=max(1, line_w // 3))
        label = bone_label.get(name)
        if not label:
            continue
        tx, ty = x + dot + 6, y - metrics["label"] / 2
        for _ in range(8):
            if not any(abs(tx - ox) < label_h * 3 and abs(ty - oy) < label_h for ox, oy in taken):
                break
            ty += label_h
        taken.append((tx, ty))
        overlay.text((tx, ty), label, font=label_font, fill=(255, 236, 210, 255))
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)
    return destination
