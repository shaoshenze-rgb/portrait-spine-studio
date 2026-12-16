"""Replay a Canvas edit against its verified, unmodified source crop."""
import json
import math

import numpy as np
from PIL import Image

from src.gates.review_binding import resolve_evidence_path
from .canvas_layer_parts import _sha


def replay_occluded_backing(record, piece, references, original, *, root, hashes, return_domain=False):
    from scripts.canvas_handoff import register_layer, warp_rgba
    from .canvas_edit_patch import estimate_edit_foreground_alpha, register_edit_to_source

    def checked(ref, limit):
        path = resolve_evidence_path(ref['file'], root=root)
        if path.stat().st_size > limit or _sha(path) != ref['sha256']:
            raise ValueError('Canvas backing evidence digest mismatch')
        hashes[str(path)] = ref['sha256']
        return path

    def image(ref, modes):
        with Image.open(checked(ref, 24 * 1024 * 1024)) as im:
            if im.format != 'PNG' or im.mode not in modes or im.width * im.height > 64_000_000:
                raise ValueError('Invalid Canvas backing PNG')
            return np.array(im if im.mode == 'L' else im.convert('RGBA'))

    receipt = json.loads(checked(record['receipt'], 2 * 1024 * 1024).read_text())
    if (receipt['version'] != 1 or receipt['operation'] != 'occluded-backing'
            or receipt['purpose'] != piece
            or any(not isinstance(receipt[k], str) or not receipt[k].strip()
                   for k in ('canvas_scene', 'task_id', 'input_node_id', 'node_id'))
            or receipt['input_node_id'] == receipt['node_id']):
        raise ValueError('Invalid Canvas backing receipt')
    parents = receipt['parents']
    if not isinstance(parents, list):
        raise ValueError('Canvas backing parent does not match verified attribution')
    if parents and any(len(parent) != 3 or (*parent, receipt['canvas_scene']) not in references for parent in parents):
        raise ValueError('Canvas backing parent does not match verified attribution')
    if not parents and references:
        raise ValueError('Canvas backing parent does not match verified attribution')
    if any(parent[0] in (receipt['input_node_id'], receipt['node_id']) for parent in parents):
        raise ValueError('Canvas backing receipt reuses a parent node')
    x, y, w, h = receipt['crop_bbox']
    if (any(type(n) is not int for n in (x, y, w, h)) or w <= 0 or h <= 0
            or not 0 <= x <= original.shape[1] - w or not 0 <= y <= original.shape[0] - h):
        raise ValueError('Canvas backing crop is outside the source')
    roi = np.s_[y:y+h, x:x+w]
    before = image(receipt['input'], ('RGBA', 'RGB'))
    raw = image(receipt['output'], ('RGBA', 'RGB'))
    if not np.array_equal(before, original[roi]):
        raise ValueError('Canvas backing input differs from the source crop')
    safe = image(record['mask'], ('L',))
    if safe.shape != original.shape[:2] or not np.isin(safe, (0, 255)).all():
        raise ValueError('Canvas backing requires an original-size binary mask')
    recipe = record['registration']
    if recipe['method'] == 'sift_affine':
        aligned, measured = register_edit_to_source(raw, before)
    elif recipe['method'] == 'cropped-features':
        from .canvas_ownership import _bounds
        source_crop, crop = recipe['raw_crop'], recipe['target_crop']
        affine, measured = register_layer(raw[_bounds(source_crop, raw.shape[1::-1])],
                                          before[_bounds(crop, before.shape[1::-1])])
        if affine is None:
            raise ValueError('Canvas backing registration could not be reproduced')
        affine[:, 2] += np.asarray(crop[:2]) - affine[:, :2] @ source_crop[:2]
        aligned = warp_rgba(raw, affine, (w, h))
        measured['method'] = recipe['method']
    else:
        raise ValueError('Unknown Canvas backing registration method')
    if (measured.get('method') != recipe['method'] or abs(measured['rotation_degrees']) > 3
            or not 0 <= recipe['residual_px'] <= 3
            or not math.isclose(measured['median_residual_px'], recipe['residual_px'], abs_tol=.05)):
        raise ValueError('Canvas backing registration exceeds tolerance')
    mask = safe[roi] == 255
    opacity, _ = estimate_edit_foreground_alpha(aligned, np.zeros_like(before), before, mask,
                                               source_has_native_alpha=measured.get('source_has_native_alpha', False))
    aligned[~(mask & (opacity == 255))] = 0
    candidate = np.zeros_like(original)
    candidate[roi] = aligned
    generation = receipt.get('input_generation')
    if isinstance(generation, dict) and generation.get('mode') == 'solid_cutout':
        hole = np.asarray(generation.get('hole_rgb') or [255, 0, 255], dtype=np.int16)
        hole_hits = (candidate[..., 3] > 0) & (
            np.abs(candidate[..., :3].astype(np.int16) - hole).max(axis=2) <= 8)
        if int(hole_hits.sum()) > 8:
            raise ValueError('Canvas backing retains chroma-hole pixels')
    if return_domain:
        domain = np.zeros(original.shape[:2], dtype=bool)
        domain[roi] = mask
        return candidate, domain
    return candidate
