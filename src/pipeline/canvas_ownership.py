"""Replay source-pixel ownership from registered Canvas masks."""
from __future__ import annotations

import json
import math

import numpy as np
from PIL import Image

from src.gates.review_binding import read_evidence_rgba, resolve_evidence_path
from .canvas_layer_parts import _registration_matrix, _sha, load_canvas_intake

MAX_REGISTRATION_RESIDUAL_PX = 3.0


def _bounds(value, size):
    if (not isinstance(value, list) or len(value) != 4
            or any(type(number) is not int for number in value)):
        raise ValueError('Canvas registration requires bounded integer crop coordinates')
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise ValueError('Canvas registration crop is outside the image')
    return np.s_[y0:y1, x0:x1]


def _read_png(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGBA'))


def _registered_mask(node, layer, report_path, target, original, parent_matrix):
    """Validate a measured transform, including the recipe for local refinements."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    from scripts.canvas_handoff import register_layer, warp_rgba

    raw = _read_png(report_path.parent / 'canvas-originals' / (node['node_id'] + '.png'))
    recipe = node['registration']
    method = recipe['method']
    root_size = original.shape[1::-1]
    parent_scale = float(np.linalg.norm(parent_matrix[:2, 0]))
    if method == 'features':
        matrix, measured = register_layer(raw, target)
    elif method == 'cropped-features':
        raw_crop = _bounds(recipe['raw_crop'], raw.shape[1::-1])
        target_crop = _bounds(recipe['target_crop'], target.shape[1::-1])
        matrix, measured = register_layer(raw[raw_crop], target[target_crop])
        if matrix is not None:
            matrix[:, 2] += np.array(recipe['target_crop'][:2]) - matrix[:, :2] @ recipe['raw_crop'][:2]
    elif method == 'alpha-template':
        if parent_scale != 1.0 or target is not original or layer['status'] != 'needs_canvas_registration':
            raise ValueError('Alpha-template registration is limited to unmatched root layers')
        search = _bounds(recipe['search'], root_size)
        scale = recipe['scale']
        if type(scale) not in (int, float) or not .03 < scale < 2.0:
            raise ValueError('Invalid Canvas alpha-template scale')
        resized = cv2.resize(raw[..., 3], None, fx=scale, fy=scale)
        ys, xs = np.where(resized > 64)
        if not len(xs):
            raise ValueError('Empty Canvas alpha template')
        x, y = xs.min(), ys.min()
        template = np.uint8(resized[y:ys.max()+1, x:xs.max()+1] > 64)
        observed = np.uint8(original[search][..., 3] > 0)
        if (template.shape[0] > observed.shape[0] or template.shape[1] > observed.shape[1]
                or any(a-b > 160 for a, b in zip(observed.shape, template.shape))):
            raise ValueError('Invalid Canvas alpha search domain')
        corr = cv2.matchTemplate(observed, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(corr)
        if score < .35 or not math.isfinite(score):
            raise ValueError('Canvas alpha-template registration score too low')
        guess = observed[dy:dy+template.shape[0], dx:dx+template.shape[1]]
        residual = float(np.median(distance_transform_edt(guess == 0)[template > 0]))
        measured = {'median_residual_px': residual}
        matrix = np.array([[scale, 0., recipe['search'][0]+dx-x],
                           [0., scale, recipe['search'][1]+dy-y]])
    else:
        raise ValueError('Unknown Canvas registration method')
    if matrix is None:
        raise ValueError('Canvas registration could not be reproduced')
    actual = (parent_matrix @ np.vstack((matrix, [0, 0, 1])))[:2]
    declared = _registration_matrix(recipe['transform'])
    residual = recipe['residual_px']
    actual_residual = measured['median_residual_px'] * parent_scale
    if (type(residual) not in (int, float) or not 0 <= residual <= MAX_REGISTRATION_RESIDUAL_PX
            or not math.isclose(residual, actual_residual, abs_tol=.05)
            or not np.allclose(actual, declared, rtol=0, atol=.05)
            or abs(math.degrees(math.atan2(actual[1, 0], actual[0, 0]))) > 3):
        raise ValueError('Canvas registration transform or residual exceeds tolerance')
    if method == 'features' and (layer.get('status') != 'aligned_pending_review'
            or not np.allclose(actual, layer['transform'], rtol=0, atol=.05)):
        raise ValueError('Canvas feature transform differs from the accepted import')
    return warp_rgba(raw, actual, root_size)


def _assign(domain, nodes, alpha, threshold):
    from scipy.ndimage import distance_transform_edt

    owner = np.zeros(domain.shape, dtype=np.uint8)
    for label, node in enumerate(nodes, 1):
        owner[domain & (alpha[node['node_id']][..., 3] > threshold)] = label
    missing = domain & (owner == 0)
    if not np.any(missing):
        return owner
    if not np.any(owner):
        raise ValueError('Canvas attribution has no registered support')
    distance, indices = distance_transform_edt(owner == 0, return_indices=True)
    # Limit extrapolation to a small fraction of the source edge, even for 4K.
    limit = max(8., max(domain.shape) / 32.)
    outside = missing & (distance > limit)
    if outside.any():
        raise ValueError('Canvas attribution leaves a gap beyond the supported neighborhood '
                         f'({int(np.count_nonzero(outside))} px; '
                         f'maximum distance {distance[missing].max():.1f} px)')
    owner[missing] = owner[indices[0][missing], indices[1][missing]]
    return owner


def replay_canvas_ownership(evidence, *, original, source_sha256, root, cache, hashes):
    """Return piece masks and registered attachments from an archived recipe."""
    if (evidence['version'] != 1 or evidence['source_sha256'] != source_sha256):
        raise ValueError('Canvas attribution does not match the working source')
    parent_ref = evidence['root']
    child_ref = evidence['subsplit']
    common = dict(source_sha256=source_sha256, original=original, root=root, cache=cache, hashes=hashes)
    parent_path = resolve_evidence_path(parent_ref['report'], root=root)
    child_path = resolve_evidence_path(child_ref['report'], root=root)
    parent_report, parent_layers, _, _ = load_canvas_intake(parent_path, parent_ref['sha256'], **common)
    child_report, child_layers, _, _ = load_canvas_intake(
        child_path, child_ref['sha256'], parent_ref=parent_ref, **common)
    parent_id = child_report['source_node_id']
    if not child_report.get('lineage') or parent_report['operation'] != 'split-layers':
        raise ValueError('Canvas attribution requires a verified parent and subsplit')
    first, children = evidence['root_order'], evidence['child_order']
    for nodes, layers in ((first, parent_layers), (children, child_layers)):
        ids = [node['node_id'] for node in nodes]
        if len(ids) != len(layers) or set(ids) != layers.keys():
            raise ValueError('Canvas attribution must account for each receipt layer exactly once')
    if next(node for node in first if node['node_id'] == parent_id)['registration']['method'] != 'features':
        raise ValueError('Canvas subsplit requires the accepted parent registration')
    alpha = {}
    parent_pixels = _read_png(child_path.parent / 'canvas-input.png')
    parent_matrix = np.vstack((_registration_matrix(parent_layers[parent_id]['transform']), [0., 0., 1.]))
    for nodes, layers, path, target, transform in (
        (first, parent_layers, parent_path, original, np.eye(3)),
        (children, child_layers, child_path, parent_pixels, parent_matrix),
    ):
        for node in nodes:
            node_id = node['node_id']
            if node_id in alpha:
                raise ValueError('Canvas ancestry reuses a node identity')
            alpha[node_id] = _registered_mask(node, layers[node_id], path, target, original, transform)

    foreground = original[..., 3] > 0
    root_owner = _assign(foreground, first, alpha, 16)
    parent_label = next(i for i, node in enumerate(first, 1) if node['node_id'] == parent_id)
    child_owner = _assign(root_owner == parent_label, children, alpha, 64)
    masks = {}
    for nodes, owners in ((first, root_owner), (children, child_owner)):
        for label, node in enumerate(nodes, 1):
            name = node.get('piece')
            if node['node_id'] == parent_id:
                if name is not None:
                    raise ValueError('Canvas parent cannot also own subsplit pixels')
                continue
            if not isinstance(name, str) or not name:
                raise ValueError('Canvas layer has no destination piece')
            if name not in masks:
                masks[name] = np.zeros(foreground.shape, bool)
            masks[name] |= owners == label
    return masks, alpha, child_path.parent


def verify_canvas_ownership(entries, *, source_sha256, original, visible_source=None, root, cache, hashes):
    """Require byte-identical visible source pixels and verified, opaque underlap."""
    visible = original if visible_source is None else visible_source
    first = entries[0]['canvasLayer']['provenance']
    binding = first['ownership']
    path = resolve_evidence_path(binding['file'], root=root)
    if path.stat().st_size > 2 * 1024 * 1024 or _sha(path) != binding['sha256']:
        raise ValueError('Canvas ownership recipe digest mismatch')
    evidence = json.loads(path.read_text(encoding='utf-8'))
    masks, aligned, directory = replay_canvas_ownership(evidence, original=original,
        source_sha256=source_sha256, root=root, cache=cache, hashes=hashes)
    if path.parent != directory or set(masks) != {entry['name'] for entry in entries}:
        raise ValueError('Canvas ownership pieces or evidence directory mismatch')
    owner_path = resolve_evidence_path(evidence['owner_map']['file'], root=directory)
    owner_digest = evidence['owner_map']['sha256']
    if owner_path.stat().st_size > 24 * 1024 * 1024 or _sha(owner_path) != owner_digest:
        raise ValueError('Canvas ownership image digest mismatch')
    order = sorted(entries, key=lambda entry: entry['drawOrder'])
    replay = np.zeros(original.shape[:2], np.uint8)
    front = np.zeros(original.shape[:2], bool)
    for label, entry in reversed(list(enumerate(order, 1))):
        part = entry['canvasLayer']
        prov = part['provenance']
        if prov.get('operation') != 'canvas-source-attribution' or prov.get('ownership') != binding or not entry.get('enabled', True):
            raise ValueError('Canvas ownership requires one complete enabled group')
        name = entry['name']
        mask = masks[name]
        texture_path, texture_sha, rgba = read_evidence_rgba(
            part['image'], part['sha256'], original.shape[1::-1], root=root)
        if not mask.any() or (replay[mask] != 0).any() or not np.array_equal(rgba[mask], visible[mask]):
            raise ValueError('Canvas ownership overlaps or changes visible source pixels')
        extra = (rgba[..., 3] != 0) & ~mask
        if np.any(extra):
            refs = [node['node_id'] for key in ('root_order', 'child_order')
                    for node in evidence[key] if node.get('piece') == name]
            supported = np.zeros(extra.shape, bool)
            for ref in refs:
                supported[extra] |= np.all(rgba[extra] == aligned[ref][extra], axis=1)
            if (extra & ~(front & supported)).any():
                raise ValueError('Canvas pixels are not verified stationary underlap')
        replay[mask] = label
        front |= mask & (visible[..., 3] == 255)
        hashes[str(texture_path)] = texture_sha
    with Image.open(owner_path) as im:
        if im.mode != 'L' or not np.array_equal(np.array(im), replay):
            raise ValueError('Canvas ownership map differs from registered masks')
    if not np.array_equal(replay > 0, original[..., 3] > 0):
        raise ValueError('Canvas ownership leaves uncovered source pixels')
    hashes[str(path)] = binding['sha256']
    hashes[str(owner_path)] = owner_digest
