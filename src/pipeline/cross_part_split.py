"""Generic cross-body-part component reassignment for zero-canvas intake.

A single artist layer sometimes carries disconnected paint belonging to
several anatomically distinct parts (rim-light/highlight strokes collected in
one layer). The zero-canvas intake extracts it as ONE piece and the bind step
would rigidly assign the whole piece to ONE module, so strokes belonging to
other parts detach when that module moves. This module implements the purely
geometric correction — no piece names, module names or roles are consulted:

1. Significant connected components of the piece's present alpha (alpha > 2)
   are measured. A component is negligible speck only when it is BOTH
   absolutely tiny (< 64px at 4K scale, scale-aware) AND relatively tiny
   (< 0.5% of the piece's present pixels): either test alone passing means
   the component carries real paint — a 5% stroke of a small piece is never
   dust, and a 200px stroke of a huge piece is never dust either.
2. Each significant component is overlap-tested against the mildly dilated
   (8px at 4K, scale-aware) alpha union of every module's pieces at rest,
   excluding the piece itself from its own module's union. When the component
   predominantly (>= 60% of its pixels) overlaps ONE other module and that
   overlap exceeds its own module's overlap, the component is reassigned to
   that module. Everything else keeps the original assignment.
3. Pieces with at most one significant component, or whose components all
   keep the original assignment, are returned unchanged — a correctly painted
   single-object piece is a strict no-op here.
4. When a split happens every present pixel (alpha > 0) of the original piece
   is assigned to exactly one child through nearest-significant-component
   distance assignment: specks and the alpha 1-2 fringe merge into the
   geometrically nearest significant component's group. The children are an
   EXACT pixel partition of the parent — no pixel added, lost or altered.

The majority threshold 0.60 is documented as a predominance margin, not a
coincidence detector: 8px of dilation makes adjacent-but-unrelated strokes
overlap neighbouring modules by a few percent at most, while a stroke truly
painted on another part sits almost entirely inside that part's silhouette.
"""
from __future__ import annotations

import cv2
import numpy as np

# Component connectivity is measured on alpha > 2: the alpha 1-2 fringe is
# anti-aliasing dust that must never seed a component of its own.
PRESENT_ALPHA = 2
# Predominant-overlap majority fraction (see module docstring).
MAJORITY_OVERLAP = 0.60
# Speck tests (BOTH required for negligible, see module docstring).
SPECK_REL = 0.005
SPECK_ABS_PX_4K = 64
# Overlap dilation of module unions at 4K, scale-aware.
DILATION_PX_4K = 8
# Reference frame the absolute pixel constants are written for.
REFERENCE_DIM = 4096.0


def _scaled_px(base, size):
    scale = max(size) / REFERENCE_DIM
    return max(1, int(round(base * scale)))


def _dilate(mask, px):
    if px <= 0:
        return mask.astype(bool)
    kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def analyze_piece(rgba, own_module, dilated_unions, *, size, majority=MAJORITY_OVERLAP,
                  speck_rel=SPECK_REL, own_excl_dilated=None):
    """Decide the per-component module assignment of one piece.

    rgba: full-canvas uint8 RGBA of the piece. own_module: its bound module.
    dilated_unions: module -> dilated boolean union of that module's pieces
    (the piece itself NOT excluded — use own_excl_dilated for the own module
    when the piece participates in its module union).
    Returns dict component label -> module id, or None when the piece has at
    most one significant component (never split).
    """
    alpha = rgba[..., 3]
    present_count = int(np.count_nonzero(alpha > 0))
    if not present_count:
        return None
    core = (alpha > PRESENT_ALPHA).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, 8)
    speck_abs = _scaled_px(SPECK_ABS_PX_4K, size)
    rel_threshold = speck_rel * present_count
    significant = [c for c in range(1, count)
                   if stats[c, cv2.CC_STAT_AREA] >= speck_abs
                   or stats[c, cv2.CC_STAT_AREA] >= rel_threshold]
    if len(significant) <= 1:
        return None
    own_region = own_excl_dilated if own_excl_dilated is not None else dilated_unions.get(own_module)
    assignment = {}
    for comp in significant:
        comp_mask = labels == comp
        area = float(stats[comp, cv2.CC_STAT_AREA])
        fractions = {}
        if own_region is not None:
            fractions[own_module] = np.count_nonzero(comp_mask & own_region) / area
        for module, region in dilated_unions.items():
            if module == own_module:
                continue
            hit = np.count_nonzero(comp_mask & region)
            if hit:
                fractions[module] = hit / area
        # Deterministic predominance: highest overlap fraction wins, ties
        # prefer the original module then the lexicographically smaller id.
        best = sorted(fractions.items(),
                      key=lambda kv: (-kv[1], kv[0] != own_module, kv[0]))[0]
        if best[0] != own_module and best[1] >= majority:
            own_fraction = fractions.get(own_module, 0.0)
            if best[1] > own_fraction:
                assignment[comp] = best[0]
                continue
        assignment[comp] = own_module
    if all(module == own_module for module in assignment.values()):
        return None
    return {'labels': labels, 'significant': significant, 'assignment': assignment}


def partition_piece(rgba, analysis):
    """Partition a piece's pixels exactly along the analyzed assignment.

    Returns {module_id: bool mask} covering exactly the present (alpha > 0)
    pixels, pairwise disjoint. Specks and fringe pixels join the geometrically
    nearest significant component's group via exact Euclidean distance.
    """
    from scipy.ndimage import distance_transform_edt
    labels = analysis['labels']
    significant = analysis['significant']
    assignment = analysis['assignment']
    present = rgba[..., 3] > 0
    seed = np.isin(labels, significant)
    # Nearest significant-component pixel for every canvas pixel.
    _, indices = distance_transform_edt(~seed, return_indices=True)
    nearest_label = labels[indices[0], indices[1]]
    groups = {}
    for comp in significant:
        module = assignment[comp]
        member = present & (nearest_label == comp)
        if module in groups:
            groups[module] |= member
        else:
            groups[module] = member
    return groups


def split_plan(piece_alpha, load_rgba, assignments, *, size, majority=MAJORITY_OVERLAP):
    """Compute the cross-body split plan for a whole intake, purely geometric.

    piece_alpha: piece name -> uint8 present mask (alpha > 0) full-canvas.
    load_rgba: piece name -> full-canvas uint8 RGBA (loaded lazily so only
    pieces with several significant components pay the memory).
    assignments: piece name -> module id.
    Returns {piece name: {module id: bool mask}} for pieces that split;
    pieces absent from the result are unchanged.
    """
    kernel_px = _scaled_px(DILATION_PX_4K, size)
    by_module = {}
    for piece, module in assignments.items():
        by_module.setdefault(module, []).append(piece)
    unions = {}
    for module, members in by_module.items():
        union = np.zeros_like(next(iter(piece_alpha.values())))
        for piece in members:
            union |= piece_alpha[piece]
        unions[module] = union
    dilated = {module: _dilate(union, kernel_px) for module, union in unions.items()}
    plan = {}
    for piece in sorted(piece_alpha):
        own = assignments[piece]
        others = [p for p in by_module[own] if p != piece]
        if others:
            own_union = np.zeros_like(piece_alpha[piece])
            for other in others:
                own_union |= piece_alpha[other]
            own_excl = _dilate(own_union, kernel_px)
        else:
            own_excl = np.zeros_like(dilated[own])
        rgba = load_rgba(piece)
        analysis = analyze_piece(rgba, own, dilated, size=size, majority=majority,
                                 own_excl_dilated=own_excl)
        if analysis is None:
            continue
        groups = partition_piece(rgba, analysis)
        if len(groups) > 1:
            plan[piece] = groups
    return plan


def extract_child(rgba, mask):
    """Exact child texture: parent bytes inside the group mask, zero outside."""
    child = np.zeros_like(rgba)
    child[mask] = rgba[mask]
    return child
