"""Extend adjacent rear material beneath opaque, animated contours."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts

ANTIALIAS_PX = 2
MAX_LOCAL_WIDTH_PX = 24


def measure_slot_travel(skeleton, duration, fps):
    """Sample native-pixel vertex travel, including parent transforms and soft meshes."""
    skeleton.apply('idle', 0.)
    slots = skeleton.slots
    rest = [skeleton.attachment_vertices(slot)[0] for slot in slots]
    peaks = [0.] * len(slots)
    for frame in range(1, math.ceil(duration * fps) + 1):
        skeleton.apply('idle', min(duration, frame / fps))
        for i, (slot, start) in enumerate(zip(slots, rest)):
            posed = skeleton.attachment_vertices(slot)[0]
            if len(posed):
                peaks[i] = max(peaks[i], float(np.linalg.norm(posed - start, axis=1).max()))
    return {slot['name']: peak for slot, peak in zip(slots, peaks)}


def extend_under_contour(rear, front_alpha, width):
    """Copy nearest opaque rear material into empty areas under the opaque front."""
    donors = rear[..., 3] == 255
    if not donors.any():
        return np.zeros(rear.shape[:2], dtype=bool)
    distance, labels = cv2.distanceTransformWithLabels(
        (~donors).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    patch = (distance <= width) & (rear[..., 3] == 0) & (front_alpha == 255)
    if patch.any():
        samples = np.zeros((int(labels.max()) + 1, 4), dtype=np.uint8)
        samples[labels[donors]] = rear[donors]
        rear[patch] = samples[labels[patch]]
    return patch


def prepare_contour_backing(parts_dir, travel, out, *, evidence_root):
    """Create separate material. Rest-visible pixels and existing rear pixels are immutable."""
    material = json.loads((parts_dir / 'parts.json').read_text())
    size = material['canvas']
    manifest = {'version': 1, 'material_mode': 'canvas_layers', 'image_size': size,
                'source_image': material['originalSource'], 'source_sha256': material['originalSourceSHA256'],
                'pieces': []}
    if 'solidAlphaNormalization' in material:
        manifest['solidAlphaNormalization'] = material['solidAlphaNormalization']
    if 'per_character_override' in material:
        manifest['per_character_override'] = material['per_character_override']
    parts = sorted(material['parts'], key=lambda part: part['drawOrder'])
    patches, needs_review = [], []
    for i, rear in enumerate(parts):
        name = rear['name']
        layer = rear['canvasLayer']
        path, digest = layer['image'], layer['sha256']
        provenance = dict(layer['provenance'])
        if rear.get('enabled', True):
            with Image.open(path) as image:
                texture = image.convert('RGBA')
            changed = False
            # Source-only donors prevent recursive growth through newly painted pixels.
            original = texture.copy()
            rx, ry, rw, rh = rear['bbox']
            for front in parts[i + 1:]:
                front_name = front['name']
                front_travel = travel.get(front_name, 0.)
                rear_travel = travel.get(name, 0.)
                if not front.get('enabled', True) or max(front_travel, rear_travel) < .01:
                    continue
                width = math.ceil(front_travel + rear_travel) + ANTIALIAS_PX
                fx, fy, fw, fh = front['bbox']
                reach = width
                x0, y0 = max(0, fx - reach, rx - reach), max(0, fy - reach, ry - reach)
                x1, y1 = min(size[0], fx + fw + reach, rx + rw + reach), min(size[1], fy + fh + reach, ry + rh + reach)
                if x0 >= x1 or y0 >= y1:
                    continue
                box = x0, y0, x1, y1
                with Image.open(front['canvasLayer']['image']) as front_image:
                    alpha = np.asarray(front_image.crop(box).convert('RGBA'))[..., 3]
                region = np.array(original.crop(box))
                if width > MAX_LOCAL_WIDTH_PX:
                    donors = region[..., 3] == 255
                    target = (region[..., 3] == 0) & (alpha == 255)
                    if donors.any() and target.any():
                        distance = cv2.distanceTransform((~donors).astype(np.uint8), cv2.DIST_L2,
                                                         cv2.DIST_MASK_PRECISE)
                        if np.any(target & (distance <= width)):
                            needs_review.append({'front': front_name, 'rear': name, 'required_width_px': width})
                    continue
                patch = extend_under_contour(region, alpha, width)
                if not patch.any():
                    continue
                updated = np.array(texture.crop(box))
                patch &= updated[..., 3] == 0
                if patch.any():
                    updated[patch] = region[patch]
                    texture.paste(Image.fromarray(updated), box[:2])
                    changed = True
                    patches.append({'front': front_name, 'rear': name, 'width_px': width,
                                    'pixels': int(patch.sum())})
            if changed:
                assets = out / 'layers'
                assets.mkdir(parents=True, exist_ok=True)
                path = str(assets / f'{name}.png')
                texture.save(path)
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                provenance['contour_backing_baseline_sha256'] = layer['sha256']
                if provenance.get('operation') in ('local-direct-split', 'canvas-source-attribution'):
                    provenance['result_asset_sha256'] = digest
        manifest['pieces'].append({
            'id': name, 'module_id': rear['moduleId'], 'kind': rear['kind'], 'parent': rear['parent'],
            'pivot': rear['pivot'], 'draw_order': rear['drawOrder'], 'label': rear.get('label'),
            'enabled': rear.get('enabled', True), 'image': path, 'sha256': digest, 'provenance': provenance,
        })
    report = {'patches': patches, 'needs_review': needs_review}
    if not patches:
        return parts_dir, report
    destination = out / 'material'
    result = materialize_canvas_layer_parts(manifest, destination, evidence_root=evidence_root)
    with Image.open(material['source']) as previous, Image.open(result['source']) as candidate:
        comparison = compare_premultiplied_rgba(premultiply_rgba(candidate), premultiply_rgba(previous))
    report['material_delta'] = comparison
    if not rest_difference_pass(comparison):
        report['rejected'] = 'material_rest_changed'
        return parts_dir, report
    return destination, report
