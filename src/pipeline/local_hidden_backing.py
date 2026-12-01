"""Complete only measured, opaque-occluded material behind a rigid part."""
import os
from pathlib import Path

import numpy as np

from src.gates.review_binding import read_evidence_mask, read_evidence_rgba


BACKING_ROLES_EXCLUDED = {'effect_group', 'ground', 'prop', 'pet', 'weapon'}


def opaque_interior(mask):
    import cv2

    return cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT,
                     borderValue=0) > 0


def backing_domain(covered, demand, baseline_alpha, margin):
    import cv2

    if type(margin) is not int or not 1 <= margin <= 12:
        raise ValueError('Invalid hidden backing margin')
    safe = opaque_interior(covered) & (baseline_alpha == 0)
    measured = demand & safe
    return cv2.dilate(measured.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)).astype(bool) & safe


def slot_canvas_motion(renderer, bone, time, gain=1.):
    def matrix(instant, ratio):
        renderer.pose(instant, gain=ratio)
        return np.vstack((renderer.sk.by_name[bone].matrix(), [0, 0, 1]))

    setup = matrix(0., 1.)
    posed = matrix(time, gain)
    sx, sy = renderer._canvas_sx, renderer._canvas_sy
    screen = np.array([[sx, 0, sx * renderer.origin_x], [0, -sy, sy * renderer.origin_y], [0, 0, 1]])
    return screen @ posed @ np.linalg.inv(setup) @ np.linalg.inv(screen)


def fill_opaque_backing(rear, covered, demand, margin):
    """Generate low-frequency color only in empty, fully covered source space."""
    import cv2

    if (rear.dtype != np.uint8 or rear.ndim != 3 or rear.shape[2] != 4
            or covered.shape != rear.shape[:2] or covered.dtype != np.bool_
            or demand.shape != covered.shape or demand.dtype != np.bool_
            or type(margin) is not int or not 1 <= margin <= 12):
        raise ValueError('Invalid hidden backing domain')
    patch = backing_domain(covered, demand, rear[..., 3], margin)
    result = rear.copy()
    if not patch.any():
        return result, patch
    solid = (rear[..., 3] == 255).astype(np.uint8)
    donors = cv2.erode(solid, np.ones((7, 7), np.uint8)) > 0
    if not donors.any():
        return result, np.zeros_like(patch)
    sigma = max(3., margin * 1.5)
    alpha = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), sigma)
    colors = cv2.GaussianBlur(rear[..., :3].astype(np.float32) * solid[..., None], (0, 0), sigma)
    colors = np.divide(colors, alpha[..., None], out=np.zeros_like(colors), where=alpha[..., None] > .001)
    _, labels = cv2.distanceTransformWithLabels((~donors).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    donor_colors = np.zeros((int(labels.max()) + 1, 3), np.float32)
    donor_colors[labels[donors]] = colors[donors]
    fill = np.zeros_like(colors)
    fill[patch] = donor_colors[labels[patch]]
    weights = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), sigma)[patch]
    smoothed = cv2.GaussianBlur(fill, (0, 0), sigma)[patch] / weights[:, None]
    result[patch, :3] = np.clip(np.rint(smoothed), 0, 255).astype(np.uint8)
    result[patch, 3] = 255
    return result, patch


def read_hidden_backing_masks(parts_dir, parts, modules):
    roles = {row['id']: row for row in modules}
    declared = []
    for part in parts['parts']:
        layer = part.get('canvasLayer') or {}
        provenance = layer.get('provenance') or {}
        derived = provenance.get('local_derivation') or {}
        if 'hidden_backing' in derived and part.get('enabled', True):
            declared.append((part, layer, provenance, derived['hidden_backing']))
    if not declared:
        return []
    root = Path(parts['originalSource']).resolve().parent
    parts_root = Path(parts_dir).resolve()
    root = Path(os.path.commonpath([root, parts_root]))
    size = parts['canvas']
    masks = []
    for part, layer, provenance, backing in declared:
        module = roles.get(part['moduleId']) or {}
        if (provenance.get('operation') != 'local-direct-split' or module.get('shape') != 'rigid'
                or module.get('role') in BACKING_ROLES_EXCLUDED or not module.get('bone') or not isinstance(backing, dict)):
            raise ValueError('Hidden backing requires a local rigid body layer; effects cannot be filled')
        _, _, mask = read_evidence_mask(backing.get('mask'), backing.get('sha256'), size, root=root)
        _, _, rgba = read_evidence_rgba(layer['image'], layer['sha256'], size, root=root)
        _, _, baseline = read_evidence_rgba(backing.get('baseline_image'), backing.get('baseline_layer_sha256'), size, root=root)
        if (not mask.any() or not (rgba[mask, 3] == 255).all() or baseline[mask, 3].any()
                or not np.array_equal(rgba[~mask], baseline[~mask])):
            raise ValueError('Hidden backing mask does not match the opaque layer')
        higher = {other['name'] for other in parts['parts'] if other.get('enabled', True)
                  and other['drawOrder'] > part['drawOrder']}
        cover = np.zeros_like(mask)
        for other in parts['parts']:
            if (other['name'] not in higher or (roles.get(other['moduleId']) or {}).get('role')
                    in BACKING_ROLES_EXCLUDED):
                continue
            front = other['canvasLayer']
            _, _, front_rgba = read_evidence_rgba(front['image'], front['sha256'], size, root=root)
            cover |= front_rgba[..., 3] == 255
        _, _, demand = read_evidence_mask(backing.get('demand'), backing.get('demand_sha256'), size, root=root)
        if not np.array_equal(mask, backing_domain(cover, demand, baseline[..., 3], backing.get('margin_px'))):
            raise ValueError('Hidden backing must match the bounded occluded demand')
        masks.append((module['bone'], mask, higher))
    return masks


def hard_backing_edges(pose, exposed):
    """Count an opaque abrupt color step on the visible edge of generated backing."""
    opaque = pose[..., 3] >= 220
    rgb = pose[..., :3].astype(np.int16)
    hard = np.zeros_like(exposed)
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        jump = np.abs(rgb[left] - rgb[right]).max(axis=2) >= 48
        boundary = opaque[left] & opaque[right] & jump & (exposed[left] != exposed[right])
        hard[left] |= boundary & exposed[left]
        hard[right] |= boundary & exposed[right]
    return hard
