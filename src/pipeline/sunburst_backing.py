"""Occluded backing crops for GPT Image 2.6 Sunburst.

The model is not trusted with visible pixels. Callers send a 16-multiple crop
with the front layer already hollowed out, then this module locks the original
visible lower layer (max channel delta 0) and keeps only solid generated pixels
that sit in the occlusion and touch the lower layer.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

SUNBURST_MODEL = "gpt-image-2.6-sunburst"
SUNBURST_PARAMS: Dict[str, str] = {
    "quality": "max",
    "complexity": "high",
    "background": "transparent",
}
MAX_PIXELS = 8_294_400
MULTIPLE = 16


def align_crop_box(x: int, y: int, width: int, height: int, image_width: int, image_height: int,
                   *, multiple: int = MULTIPLE, max_pixels: int = MAX_PIXELS) -> Tuple[int, int, int, int]:
    """Return an in-image 1:1 crop whose sides are multiples of 16."""
    if min(image_width, image_height, width, height, multiple) < 1:
        raise ValueError("裁块尺寸不合法")
    x0 = max(0, int(x))
    y0 = max(0, int(y))
    x1 = min(image_width, x0 + max(1, int(width)))
    y1 = min(image_height, y0 + max(1, int(height)))
    x0 -= x0 % multiple
    y0 -= y0 % multiple
    x1 += (multiple - (x1 - x0) % multiple) % multiple
    y1 += (multiple - (y1 - y0) % multiple) % multiple
    x1 = min(image_width - (image_width % multiple), x1)
    y1 = min(image_height - (image_height % multiple), y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("画面容不下 16 倍数裁块")
    while (x1 - x0) * (y1 - y0) > max_pixels:
        if x1 - x0 >= y1 - y0 and x1 - x0 > multiple:
            x1 -= multiple
        elif y1 - y0 > multiple:
            y1 -= multiple
        else:
            raise ValueError("裁块超过像素上限")
    if (x1 - x0) % multiple or (y1 - y0) % multiple:
        raise ValueError("裁块没有对齐 16 倍数")
    return x0, y0, x1 - x0, y1 - y0


def hollow_front(crop: np.ndarray, front_mask: np.ndarray) -> np.ndarray:
    """Drop every front-layer pixel before the crop is sent to the model."""
    if crop.shape[:2] != front_mask.shape[:2]:
        raise ValueError("前层遮罩和裁块尺寸不一致")
    out = np.array(crop, copy=True)
    out[front_mask.astype(bool)] = 0
    return out


def _touching(zone: np.ndarray, seed: np.ndarray) -> np.ndarray:
    import cv2
    work = zone.astype(np.uint8)
    count, labels = cv2.connectedComponents(work, connectivity=8)
    keep = np.zeros(work.shape, dtype=bool)
    if count <= 1:
        return keep
    marked = np.unique(labels[seed.astype(bool) & (labels > 0)])
    for label in marked:
        keep[labels == int(label)] = True
    return keep


def composite_backing(lower: np.ndarray, generated: np.ndarray, occlusion: np.ndarray,
                      *, solid_alpha: int = 200) -> Dict[str, np.ndarray]:
    """Lock original visible pixels and write only connected solid fill."""
    if lower.shape != generated.shape or occlusion.shape[:2] != lower.shape[:2]:
        raise ValueError("补底图、原图和遮挡域尺寸不一致")
    lower = np.asarray(lower)
    generated = np.asarray(generated)
    hole = occlusion.astype(bool)
    visible = lower[..., 3] > 0
    solid = (generated[..., 3] >= solid_alpha) & hole & ~visible
    seed = visible & hole
    # Grow the seed by one pixel so fill that touches the visible edge counts.
    import cv2
    kernel = np.ones((3, 3), np.uint8)
    edge = cv2.dilate(visible.astype(np.uint8), kernel, iterations=1).astype(bool) & hole
    accepted = _touching(solid, edge | seed)
    result = np.array(lower, copy=True)
    result[accepted] = generated[accepted]
    # Visible original pixels stay byte-identical even if the model repainted them.
    result[visible] = lower[visible]
    halo = (generated[..., 3] > 0) & ~hole & ~visible
    return {
        "image": result,
        "accepted": accepted,
        "halo_rejected": halo,
        "visible_locked": visible,
    }
