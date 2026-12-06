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
MAX_LOCAL_WIDTH_RATIO = 0.012
MAX_LOCAL_WIDTH_CAP_PX = 48


def local_backing_limit_px(size) -> int:
    """Resolution-adaptive backing width bound: 24px below 2000px, up to 48px at 4K+.

    The width budget must cover legitimate silhouette swings of an animated
    part; on high-resolution artwork a hard-coded 24px is smaller than a
    normal limb swing, while still bounding unacceptable exposure.
    """
    long_side = max(int(size[0]), int(size[1]))
    return min(MAX_LOCAL_WIDTH_CAP_PX, max(MAX_LOCAL_WIDTH_PX, round(long_side * MAX_LOCAL_WIDTH_RATIO)))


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


def _anatomical_neighbours(rear, front):
    """Direct kinematic neighbours: same module, parent/child or siblings.
    Rigid pieces outside this relation either never touch (no seam to back)
    or separate far beyond the local backing envelope — backing them would
    smear foreign material across open air. Pieces without any parent link
    of their own are independent floaters (wings, effects, loose props):
    they share no anatomical seam with anything and never get backing."""
    if rear.get('moduleId') == front.get('moduleId'):
        return True
    rp, fp = rear.get('parent'), front.get('parent')
    if rp == front.get('moduleId') or fp == rear.get('moduleId'):
        # Direct parent/child — a kinematic-chain root (parent=None) is
        # included here through its child's parent link, while independent
        # floaters never reach this clause.
        return True
    if rp is None or fp is None:
        return False
    return rp == fp


def _painted_canvas_piece(part):
    """Canvas-attributed pieces carry artist-painted hidden backing verified
    by the ownership workflow — hidden material that PSD-native pieces never
    have, because the artist only painted what is visible."""
    return part['canvasLayer']['provenance'].get('operation') == 'canvas-source-attribution'


def _backing_eligible(rear, front):
    """Backing only covers real seams: anatomically adjacent pieces whose
    shared boundary deforms coherently, plus artist-painted canvas backing
    (the verified painted underlap the Canvas workflow was built for).
    Soft chains deform non-rigidly and never receive rigid seam backing —
    neighbouring soft pieces shear apart far beyond the local envelope.
    Incidental overlaps of independently
    moving layers (capes over wings, props over drifting effects) are not
    seams: their solid rest composite needs no hidden material, and
    motion-torn gaps at such contacts lie far outside the local backing
    envelope."""
    rk, fk = rear.get('kind'), front.get('kind')
    if rk != 'rigid' or fk != 'rigid':
        # Soft chains deform non-rigidly: even anatomically neighbouring
        # soft pieces shear against each other far beyond the local backing
        # envelope (measured on soft skirt/sash contacts), so rigid backing
        # can only cover rigid seams.
        return False
    if _anatomical_neighbours(rear, front):
        return True
    return _painted_canvas_piece(rear) and _painted_canvas_piece(front)


# Backwards-compatible alias for tests written against the kinematic half.
def _kinematic_backing_eligible(rear, front):
    if rear.get('kind') != 'rigid' or front.get('kind') != 'rigid':
        return False
    return _anatomical_neighbours(rear, front)


def _contact_weights(points, rest, triangles):
    """Locate native image pixel centers in the rest triangles."""
    vertices = np.full((len(points), 3), -1, dtype=np.int32)
    weights = np.zeros((len(points), 3))
    for triangle in triangles:
        corners = rest[triangle]
        low, high = corners.min(axis=0), corners.max(axis=0)
        inside = np.flatnonzero((vertices[:, 0] < 0) &
            np.all((points >= low - 1e-6) & (points <= high + 1e-6), axis=1))
        if not len(inside):
            continue
        system = (corners[1:] - corners[0]).T
        if abs(np.linalg.det(system)) < 1e-9:
            continue
        uv = (points[inside] - corners[0]) @ np.linalg.inv(system).T
        barycentric = np.column_stack((1 - uv.sum(axis=1), uv))
        valid = (barycentric >= -1e-6).all(axis=1)
        vertices[inside[valid]] = triangle
        weights[inside[valid]] = barycentric[valid]
    if (vertices < 0).any():
        return None
    return vertices, weights


def measure_contact_travel(skeleton, origin, duration, fps, parts_dir, travel, *,
                           evidence_root=None, source_parts_dir=None):
    """Measure paired opaque seam samples where local backing can be needed."""
    from scipy.ndimage import distance_transform_edt

    material = json.loads((parts_dir / 'parts.json').read_text())
    reviewed_air = (_verified_canvas_air(material, evidence_root, source_parts_dir)
                    if evidence_root is not None else {})
    parts = sorted((p for p in material['parts'] if p.get('enabled', True)), key=lambda p: p['drawOrder'])
    slots = {slot['name']: slot for slot in skeleton.slots}
    if set(travel) != set(slots):
        raise ValueError('Slot measurements do not match the baked rig')
    skeleton.apply('idle', 0.)
    rest = {name: skeleton.attachment_vertices(slot) for name, slot in slots.items()}
    tracks = {name: [] for name in slots}
    for frame in range(1, math.ceil(duration * fps * 2) + 1):
        skeleton.apply('idle', min(duration, frame / (fps * 2)))
        for name, slot in slots.items():
            tracks[name].append(skeleton.attachment_vertices(slot)[0] - rest[name][0])
    alphas = {}
    for part in parts:
        with Image.open(part['canvasLayer']['image']) as image:
            alphas[part['name']] = np.array(image.getchannel('A'))
    pairs = {}
    for i, rear in enumerate(parts):
        name = rear['name']
        rx, ry, rw, rh = rear['bbox']
        for front in parts[i+1:]:
            other = front['name']
            peak = travel[name] + travel[other]
            if peak < .01:
                continue
            fx, fy, fw, fh = front['bbox']
            reach = math.ceil(peak) + ANTIALIAS_PX
            x0, y0 = max(0, fx-reach, rx-reach), max(0, fy-reach, ry-reach)
            x1, y1 = min(material['canvas'][0], fx+fw+reach, rx+rw+reach), min(material['canvas'][1], fy+fh+reach, ry+rh+reach)
            if x0 >= x1 or y0 >= y1:
                continue
            box = np.s_[y0:y1, x0:x1]
            if not _backing_eligible(rear, front):
                continue
            donors = alphas[name][box] == 255
            front_alpha = _exclude_reviewed_air(alphas[other][box], reviewed_air.get(name), box)
            targets = (front_alpha == 255) & (alphas[name][box] == 0)
            if not donors.any() or not targets.any():
                continue
            distance, indices = distance_transform_edt(~donors, return_indices=True)
            # Include every disjoint contour within reach; a nearer seam does
            # not bound the motion at any other seam of the same pair.
            boundary = targets & ~cv2.erode(targets.astype('uint8'), np.ones((3, 3), np.uint8)).astype(bool)
            y, x = np.where(boundary & (distance <= reach))
            if not len(x):
                continue
            paired = indices[:, y, x]
            front_points = np.column_stack((x+x0, y+y0))
            rear_points = np.column_stack((paired[1]+x0, paired[0]+y0))
            def weights_for(slot_name, points):
                vertices, _, triangles, _ = rest[slot_name]
                world = (points + .5) * [1, -1] + [-origin[0], origin[1]]
                return _contact_weights(world, vertices, triangles)
            f = weights_for(other, front_points)
            r = weights_for(name, rear_points)
            if f is None or r is None:
                pairs[name, other] = dict(relative_travel_px=peak, measurement='conservative_vertex_bound',
                    contact_bbox=[int(x.min())+x0, int(y.min())+y0, int(x.max())+x0+1, int(y.max())+y0+1])
                continue
            fr, fw = f
            rr, rear_weights = r
            maximum, sample, frame_at = 0., 0, 0
            for frame, (a, b) in enumerate(zip(tracks[other], tracks[name]), 1):
                delta = np.sum(a[fr] * fw[..., None], axis=1) - np.sum(b[rr] * rear_weights[..., None], axis=1)
                square = np.sum(delta * delta, axis=1)
                at = int(square.argmax())
                if square[at] > maximum:
                    maximum, sample, frame_at = float(square[at]), at, frame
            pairs[name, other] = dict(relative_travel_px=math.sqrt(maximum), measurement='paired_seam',
                front_point=front_points[sample].tolist(), rear_point=rear_points[sample].tolist(),
                time_s=frame_at/(fps*2),
                contact_bbox=[int(x.min())+x0, int(y.min())+y0, int(x.max())+x0+1, int(y.max())+y0+1])
    return pairs


def extend_under_contour(rear, front_alpha, width, *, outline_inset_px=2):
    """Copy nearest opaque rear material into empty areas under the opaque front.

    Anime-style linework wraps filled regions in a dark 1-2px outline, so a
    verbatim nearest-donor copy smears that outline tens of pixels into the
    backing (visible as grey-black debris when motion exposes the seam).
    When the nearest donor is such a dark outline pixel and the mass behind
    it continues into a lighter interior, the backing copies that interior
    colour instead. Every other donor — coloured fills, halos, thin strokes —
    keeps its verbatim colour: the fix targets only the outline-smearing
    artifact and never repaints legitimate material."""
    donors = rear[..., 3] == 255
    if not donors.any():
        return np.zeros(rear.shape[:2], dtype=bool)
    # All nearest-donor lookups use the exact euclidean coordinate transform:
    # OpenCV's fixed-size masks and scanline labels can pick different donor
    # coordinates in near-equidistant multi-colour regions, and its label ids
    # never identify donor pixels at all.
    from scipy.ndimage import distance_transform_edt
    donor_distance, indices = distance_transform_edt(~donors, return_indices=True)
    distance = donor_distance
    patch = (distance <= width) & (rear[..., 3] == 0) & (front_alpha == 255)
    if not patch.any():
        return patch
    patch_y, patch_x = np.nonzero(patch)
    donor_y = indices[0][patch_y, patch_x]
    donor_x = indices[1][patch_y, patch_x]
    fill = rear[donor_y, donor_x].copy()
    inset = max(0, int(outline_inset_px))
    if inset > 0:
        # Interior depth needs the transform of the donor mass itself
        # (the forward transform is zero at every donor pixel).
        depth = cv2.distanceTransform(donors.astype(np.uint8), cv2.DIST_L2,
                                      cv2.DIST_MASK_PRECISE)
        interior = depth >= inset + 1
        if interior.any():
            inner_distance, interior_indices = distance_transform_edt(
                ~interior, return_indices=True)
            inner_y = interior_indices[0][patch_y, patch_x]
            inner_x = interior_indices[1][patch_y, patch_x]
            # Interior colours come from the exact same coordinates so
            # tie-breaking can never pair a donor with a foreign interior.
            inner_fill = rear[inner_y, inner_x]
            # Replacement is restricted to dark outline donors whose interior
            # continuation is both lighter and reasonably close — interior
            # behind distant thin strokes belongs to another mass. The donor
            # must itself sit inside the outline depth band, and donor and
            # interior sample must belong to the same opaque connected
            # component: a black stroke of one part must never borrow the
            # bright interior of a neighbouring independent piece, and wide
            # dark shading must never be mistaken for linework.
            dark_donor = (fill[:, 0] < 96) & (fill[:, 1] < 96) & (fill[:, 2] < 96)
            lighter_inner = ~((inner_fill[:, 0] < 96) & (inner_fill[:, 1] < 96) & (inner_fill[:, 2] < 96))
            nearby = inner_distance[patch_y, patch_x] <= donor_distance[patch_y, patch_x] + inset + 4.0
            components = cv2.connectedComponents(
                donors.astype(np.uint8), connectivity=8)[1]
            donor_depth = depth[donor_y, donor_x]
            in_band = donor_depth <= float(inset)
            same_part = components[donor_y, donor_x] == components[inner_y, inner_x]
            use_inner = dark_donor & lighter_inner & nearby & in_band & same_part
            fill[use_inner] = inner_fill[use_inner]
    rear[patch] = fill
    return patch



def _verified_canvas_air(material, root, source_parts_dir):
    from src.gates.review_binding import resolve_evidence_path
    from .canvas_layer_cleanup import read_canvas_source
    from .canvas_ownership import verify_canvas_ownership

    parts = material['parts']
    if not parts:
        return {}
    attributed = [part for part in parts if part['canvasLayer']['provenance'].get('operation')
                  == 'canvas-source-attribution']
    native_only = [part for part in parts if part['canvasLayer']['provenance'].get('operation')
                   == 'psd-native-layer']
    if not attributed and not (len(native_only) == len(parts) and native_only):
        return {}
    first_row = attributed[0] if attributed else native_only[0]
    provenance = first_row['canvasLayer']['provenance']
    recipe = resolve_evidence_path(provenance['ownership']['file'], root=root)
    if recipe.stat().st_size > 2 * 1024 * 1024:
        return {}
    normalization = material.get('solidAlphaNormalization')
    prepared_layers = {}
    from src.gates.review_binding import read_evidence_rgba
    for part in material['parts']:
        layer = part['canvasLayer']
        try:
            _, _, texture = read_evidence_rgba(layer['image'], layer['sha256'],
                                               tuple(material['canvas']), root=root)
        except (ValueError, OSError):
            continue
        prepared_layers[part['name']] = {
            'effect_mode': part.get('effect_mode', 'keep'),
            'rgba': texture,
        }
    if source_parts_dir is not None:
        # Cleanup may reattribute tiny visible fragments. Reverify the intake
        # textures before cleanup, retaining only the same active layer stack.
        source_manifest = resolve_evidence_path(source_parts_dir / 'parts.json', root=root)
        intake = json.loads(source_manifest.read_text())
        def stack(document):
            return [(p['name'], p.get('enabled', True), p['canvasLayer']['provenance'].get('ownership'))
                    for p in sorted(document['parts'], key=lambda p: p['drawOrder'])]
        if (intake['originalSourceSHA256'] != material['originalSourceSHA256']
                or intake['canvas'] != material['canvas'] or stack(intake) != stack(material)):
            return {}
        material = intake
        parts = intake['parts']
    raw = read_canvas_source(material, root, raw=True)
    source = read_canvas_source(material, root) if 'solidAlphaNormalization' in material else raw
    native = [part for part in parts if part['canvasLayer']['provenance'].get('operation') == 'psd-native-layer']
    canvas = [part for part in parts if part['canvasLayer']['provenance'].get('operation')
              == 'canvas-source-attribution']
    if len(canvas) + len(native) != len(parts):
        raise ValueError('Reviewed air requires a verified attribution stack')
    return verify_canvas_ownership(canvas, source_sha256=material['originalSourceSHA256'],
                                   original=raw, visible_source=source, root=root, cache={}, hashes={},
                                   native_entries=native, normalization=normalization,
                                   prepared_layers=prepared_layers)


def _exclude_reviewed_air(front_alpha, air_mask, box):
    return front_alpha if air_mask is None else np.where(air_mask[box], 0, front_alpha)


def prepare_contour_backing(parts_dir, travel, out, *, evidence_root, contact_travel=None, source_parts_dir=None):
    """Create separate material. Rest-visible pixels and existing rear pixels are immutable."""
    material = json.loads((parts_dir / 'parts.json').read_text())
    size = material['canvas']
    limit = local_backing_limit_px(size)
    reviewed_air = _verified_canvas_air(material, evidence_root, source_parts_dir)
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
                contact = {} if contact_travel is None else contact_travel.get((name, front_name))
                if contact is None:
                    continue
                relative = contact.get('relative_travel_px', front_travel + rear_travel)
                if relative < .01:
                    continue
                width = math.ceil(relative) + ANTIALIAS_PX
                fx, fy, fw, fh = front['bbox']
                reach = width
                x0, y0 = max(0, fx - reach, rx - reach), max(0, fy - reach, ry - reach)
                x1, y1 = min(size[0], fx + fw + reach, rx + rw + reach), min(size[1], fy + fh + reach, ry + rh + reach)
                if x0 >= x1 or y0 >= y1:
                    continue
                box = x0, y0, x1, y1
                with Image.open(front['canvasLayer']['image']) as front_image:
                    alpha = np.asarray(front_image.crop(box).convert('RGBA'))[..., 3]
                alpha = _exclude_reviewed_air(alpha, reviewed_air.get(name), np.s_[y0:y1, x0:x1])
                region = np.array(original.crop(box))
                if width > limit:
                    donors = region[..., 3] == 255
                    target = (region[..., 3] == 0) & (alpha == 255)
                    if donors.any() and target.any():
                        distance = cv2.distanceTransform((~donors).astype(np.uint8), cv2.DIST_L2,
                                                         cv2.DIST_MASK_PRECISE)
                        if np.any(target & (distance <= width)):
                            needs_review.append({'front': front_name, 'rear': name, 'required_width_px': width, **contact})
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
                                    'pixels': int(patch.sum()), **contact})
            if changed:
                assets = out / 'layers'
                assets.mkdir(parents=True, exist_ok=True)
                path = str(assets / f'{name}.png')
                texture.save(path)
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                provenance['contour_backing_baseline_sha256'] = layer['sha256']
                if provenance.get('operation') in ('local-direct-split', 'canvas-source-attribution', 'psd-native-layer'):
                    provenance['result_asset_sha256'] = digest
        manifest['pieces'].append({
            'id': name, 'module_id': rear['moduleId'], 'kind': rear['kind'], 'parent': rear['parent'],
            'pivot': rear['pivot'], 'draw_order': rear['drawOrder'], 'label': rear.get('label'),
            'effect_mode': rear.get('effect_mode', 'keep'),
            'enabled': rear.get('enabled', True), 'image': path, 'sha256': digest, 'provenance': provenance,
        })
    report = {'patches': patches, 'needs_review': needs_review, 'limit_px': limit}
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
