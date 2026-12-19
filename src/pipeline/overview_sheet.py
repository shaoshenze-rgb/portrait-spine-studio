"""Early merged overview: classified parts on the left, pivots on the right."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

CLASS_COLOR = {
    "rigid": (64, 132, 255, 255),
    "soft": (62, 176, 104, 255),
    "static": (150, 150, 150, 255),
}


def _klass(part: Dict[str, Any]) -> str:
    raw = str(part.get("klass") or part.get("part_class") or part.get("kind") or part.get("motion_type") or "").lower()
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


def render_overview(parts: Sequence[Dict[str, Any]], out_path: str | Path, *,
                    canvas: Sequence[int], bones: Optional[Iterable[Dict[str, Any]]] = None,
                    background: Tuple[int, int, int, int] = (22, 24, 28, 255)) -> Path:
    """Write one static sheet. Left tiles are classified; right side is in place."""
    width, height = int(canvas[0]), int(canvas[1])
    if width < 8 or height < 8:
        raise ValueError("总览画布太小")
    tiles = []
    for part in parts:
        image = _rgba(part)
        if image is None:
            continue
        tiles.append((part, _tint(image, CLASS_COLOR[_klass(part)])))
    columns = max(1, min(4, int(len(tiles) ** 0.5 + 0.999)))
    rows = max(1, (len(tiles) + columns - 1) // columns)
    cell_w = max(64, width // columns)
    cell_h = max(64, height // rows)
    left_w = cell_w * columns
    sheet = Image.new("RGBA", (left_w + width + 48, max(height, cell_h * rows) + 72), background)
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 12), "部件：蓝=刚体  绿=柔体  灰=静止", fill=(230, 232, 236, 255))
    for index, (part, image) in enumerate(tiles):
        column = index % columns
        row = index // columns
        fitted = image.copy()
        fitted.thumbnail((cell_w - 16, cell_h - 28))
        x = column * cell_w + 8
        y = 40 + row * cell_h
        sheet.alpha_composite(fitted, (x, y))
        draw.text((x, y + fitted.size[1] + 2), str(part.get("label") or part.get("name") or ""), fill=(220, 220, 220, 255))
    origin_x = left_w + 32
    draw.text((origin_x, 12), "原位骨架与旋转支点", fill=(230, 232, 236, 255))
    placed = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for part, image in tiles:
        bbox = part.get("bbox") or [0, 0, image.size[0], image.size[1]]
        raw = _rgba(part)
        if raw is None:
            continue
        sprite = Image.fromarray(np.asarray(raw), "RGBA")
        placed.alpha_composite(sprite, (int(bbox[0]), int(bbox[1])))
    sheet.alpha_composite(placed, (origin_x, 40))
    overlay = ImageDraw.Draw(sheet)
    bone_pos = {}
    for bone in bones or []:
        pos = bone.get("pos") or bone.get("pivot")
        if not pos or len(pos) < 2:
            continue
        bone_pos[str(bone.get("name"))] = (origin_x + float(pos[0]), 40 + float(pos[1]))
    for bone in bones or []:
        pos = bone_pos.get(str(bone.get("name")))
        parent = bone_pos.get(str(bone.get("parent")))
        if pos and parent:
            overlay.line([parent, pos], fill=(255, 214, 120, 255), width=2)
    for pos in bone_pos.values():
        x, y = pos
        overlay.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 90, 90, 255))
    for part, _image in tiles:
        pivot = part.get("pivot")
        if not pivot:
            continue
        x = origin_x + float(pivot[0])
        y = 40 + float(pivot[1])
        overlay.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(255, 255, 255, 255))
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)
    return destination
