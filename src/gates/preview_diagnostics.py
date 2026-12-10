"""Sixteen-pose visual review aids. Candidates are warnings, not semantic proof."""
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from src.pipeline.canvas_layer_cleanup import check_missing_original_regions
from src.pipeline.split_parts import _components as _numpy_components
from src.render.renderer import over_bg
from src.pipeline.local_body_split import _bounds, _components as _mask_spans, _set_spans


def _material_masks(parts_dir, material, size, native_size):
    width, height = size
    native_width, native_height = native_size
    covered = np.zeros((height, width), dtype=bool)
    masks = []
    for part in sorted(material.get('parts', []), key=lambda part: part['drawOrder'], reverse=True):
        if not part.get('enabled', True):
            continue
        x, y, crop_width, crop_height = part['bbox']
        x0, y0 = x * width // native_width, y * height // native_height
        x1 = math.ceil((x + crop_width) * width / native_width)
        y1 = math.ceil((y + crop_height) * height / native_height)
        with Image.open(Path(parts_dir) / part['image']) as image:
            alpha = image.convert('RGBA').getchannel('A').resize((x1 - x0, y1 - y0), Image.Resampling.BOX)
        opaque = np.zeros_like(covered)
        opaque[y0:y1, x0:x1] = np.asarray(alpha) >= 120
        visible = opaque & ~covered
        covered |= opaque
        if visible.any():
            provenance = part.get('canvasLayer', {}).get('provenance', {})
            band = _dilated(visible, 2)
            masks.append((part['name'], part.get('kind') == 'soft',
                          isinstance(provenance.get('local_derivation'), dict), band, visible))
    return masks


def _frame_change(frames, times, size):
    def features(frame):
        rgb = Image.fromarray(over_bg(frame, (125, 125, 125))).resize(size, Image.Resampling.BOX)
        channels = np.asarray(rgb, dtype=np.int16)
        edges = np.zeros(channels.shape[:2], dtype=np.int16)
        edges[:, 1:] = np.max(np.abs(channels[:, 1:] - channels[:, :-1]), axis=2)
        edges[1:] = np.maximum(edges[1:], np.max(np.abs(channels[1:] - channels[:-1]), axis=2))
        return channels, edges

    base, base_edges = features(frames[0.])
    changes = []
    for time in times:
        channels, edges = features(frames[time])
        differences = np.max(np.abs(channels - base), axis=2)
        changes.append((.55 * differences + .45 * np.abs(edges - base_edges)).astype(np.float32))
    return np.stack(changes)


def _intersection_ratio(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))
    area = min((box[2] - box[0]) * (box[3] - box[1]) for box in (first, second))
    return intersection / max(1, area)


def _material_seams(frames, times, parts_dir, material, *, limit=4):
    height, width = frames[0.].shape[:2]
    scale = min(1., 660 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    module_by_part = {p['name']: p.get('moduleId') for p in (material.get('parts') or [])}
    masks = _material_masks(parts_dir, material, size, (width, height))
    if len(masks) < 2 or not any(soft or local for _, soft, local, _, _ in masks):
        return []
    changes = _frame_change(frames, times, size)
    candidates = []
    tile = max(24, round(min(size) * .12))
    for index, (front, front_soft, front_local, front_band, front_mask) in enumerate(masks):
        front_mod = module_by_part.get(front)
        for back, back_soft, back_local, back_band, back_mask in masks[index + 1:]:
            back_mod = module_by_part.get(back)
            if front_mod is not None and front_mod == back_mod:
                continue
            soft, local = front_soft or back_soft, front_local or back_local
            if not soft and not local:
                continue
            rows, columns = np.nonzero((front_band & back_band) & (front_mask | back_mask))
            if len(rows) < 5:
                continue
            bins = (rows // tile) * (1 + size[0] // tile) + columns // tile
            best = None
            for group in np.unique(bins):
                members = bins == group
                count = int(members.sum())
                if count < 5:
                    continue
                sample_rows, sample_columns = rows[members], columns[members]
                scores = changes[:, sample_rows, sample_columns].mean(axis=1) * min(1., count / 24.)
                instant = int(np.argmax(scores))
                score = float(scores[instant])
                if best is not None and score <= best['risk_score']:
                    continue
                pad = max(10, tile // 3)
                bbox = [max(0, math.floor((sample_columns.min() - pad) / scale)),
                        max(0, math.floor((sample_rows.min() - pad) / scale)),
                        min(width, math.ceil((sample_columns.max() + 1 + pad) / scale)),
                        min(height, math.ceil((sample_rows.max() + 1 + pad) / scale))]
                basis = [kind for kind, active in [('soft_layer', soft), ('local_split', local)] if active]
                best = {'pair': [back, front], 'time': times[instant], 'bbox': bbox, 'risk_score': score, 'basis': basis}
            if best is not None:
                candidates.append(best)
    selected = []
    for record in sorted(candidates, key=lambda item: item['risk_score'], reverse=True):
        if any(_intersection_ratio(record['bbox'], other['bbox']) >= .55 for other in selected):
            continue
        record['risk_score'] = round(record['risk_score'], 3)
        selected.append(record)
        if len(selected) == limit:
            break
    return selected


_EXCLUDED_STRESS_ROLES = frozenset({'prop', 'weapon', 'effect_group', 'pet', 'ground'})


def _dilated(mask, radius):
    if radius <= 0 or not mask.any():
        return mask
    try:
        import cv2
        k = 2 * int(radius) + 1
        return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    except Exception:
        return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                          .filter(ImageFilter.MaxFilter(2 * radius + 1))) > 0


def _eroded_u8(arr, radius):
    if radius <= 0:
        return arr
    try:
        import cv2
        k = 2 * int(radius) + 1
        return cv2.erode(arr, np.ones((k, k), np.uint8))
    except Exception:
        return np.asarray(Image.fromarray(arr).filter(ImageFilter.MinFilter(2 * radius + 1)))


def _rest_contacts(parts_dir, material, part_names, reference):
    height, width = reference.shape
    selected = [p for p in material['parts'] if p['name'] in part_names]
    module_by_part = {p['name']: p.get('moduleId') for p in selected}
    masks = _material_masks(parts_dir, {'parts': selected},
                            (width, height), (width, height))
    reach = max(6, round(min(height, width) * .019))
    contacts = []
    sweep = np.zeros_like(reference)
    for index, (front, _, _, front_near, front_core) in enumerate(masks):
        front_mod = module_by_part.get(front)
        for back, _, _, back_near, back_core in masks[index + 1:]:
            # Pieces rigidly welded to the same module/bone move identically and cannot open a seam.
            back_mod = module_by_part.get(back)
            if front_mod is not None and front_mod == back_mod:
                continue
            boundary = (front_near & back_core) | (back_near & front_core)
            if not boundary.any():
                continue
            rows, cols = np.nonzero(boundary)
            box = np.s_[max(0, rows.min()-reach):min(height, rows.max()+reach+1),
                        max(0, cols.min()-reach):min(width, cols.max()+reach+1)]
            band = _dilated(boundary[box], reach) & reference[box]
            sweep[box] |= band
            contacts.append(([back, front], box, band))
    return contacts, sweep


def _exposure_regions(missing, contacts, *, include_mask=False):
    result = []
    for spans, area in _mask_spans(missing):
        if area < 4:
            continue
        left, top, right, bottom = _bounds(spans)
        crop = np.zeros((bottom-top, right-left), bool)
        _set_spans(crop, [(row-top, start-left, stop-left) for row, start, stop in spans], True)
        ranks = []
        for pair, box, band in contacts:
            x0, y0 = max(left, box[1].start), max(top, box[0].start)
            x1, y1 = min(right, box[1].stop), min(bottom, box[0].stop)
            if x0 >= x1 or y0 >= y1:
                continue
            overlap = band[y0-box[0].start:y1-box[0].start, x0-box[1].start:x1-box[1].start]
            score = int((overlap & crop[y0-top:y1-top, x0-left:x1-left]).sum())
            if score:
                ranks.append((score, pair))
        layers = list(dict.fromkeys(name for _, pair in sorted(ranks, reverse=True)[:3] for name in pair))
        record = {'area_px':area, 'bbox':[left,top,right,bottom], 'layers':layers}
        if include_mask:
            record['mask'] = crop
        result.append(record)
    return sorted(result,key=lambda item:item['area_px'],reverse=True)


def _morph_close(mask, radius):
    """Close open seam notches between moving parts without filling vacated outer silhouette motion."""
    if radius <= 0 or not mask.any():
        return mask
    try:
        import cv2
        k = 2 * int(radius) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    except Exception:
        k = 2 * int(radius) + 1
        im = Image.fromarray(mask.astype(np.uint8) * 255)
        closed = im.filter(ImageFilter.MaxFilter(k)).filter(ImageFilter.MinFilter(k))
        return np.asarray(closed) > 0


def _interior_transparency(alpha, threshold=40):
    """Return transparent components enclosed by a frame's opaque silhouette."""
    transparent = np.asarray(alpha) < threshold
    labels = _components(transparent)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return transparent & ~np.isin(labels, border), labels


def _components(mask):
    try:
        import cv2
    except ImportError:
        return _numpy_components(mask)
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return labels


def _hole_records(holes_mask, labels):
    rows, cols = np.nonzero(holes_mask)
    if not len(rows):
        return []
    ids = labels[rows, cols]
    order = np.argsort(ids, kind='stable')
    ids, rows, cols = ids[order], rows[order], cols[order]
    ends = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    records = []
    for start, stop in zip([0, *ends], [*ends, len(ids)]):
        cid, area = ids[start], stop - start
        hole_rows, hole_cols = rows[start:stop], cols[start:stop]
        r0, r1 = int(hole_rows.min()), int(hole_rows.max()) + 1
        c0, c1 = int(hole_cols.min()), int(hole_cols.max()) + 1
        crop = (labels[r0:r1, c0:c1] == cid)
        records.append((int(cid), int(area), r0, r1, c0, c1, float(hole_rows.mean()), float(hole_cols.mean()), crop))
    return records


def _hole_axis(crop):
    rows, cols = np.nonzero(crop)
    rows = rows - rows.mean()
    cols = cols - cols.mean()
    return 0.5 * math.atan2(2 * np.dot(rows, cols), np.dot(cols, cols) - np.dot(rows, rows))


def _rotated_hole_prediction(rest, current, angle):
    _, _, rt, _, rl, _, rest_row, rest_col, rest_crop = rest
    _, _, ct, cb, cl, cr, curr_row, curr_col, _ = current
    rows, cols = np.ogrid[ct:cb, cl:cr]
    rows = rows - curr_row
    cols = cols - curr_col
    cosine, sine = math.cos(angle), math.sin(angle)
    source_rows = np.rint(-sine * cols + cosine * rows + rest_row - rt).astype(np.intp)
    source_cols = np.rint(cosine * cols + sine * rows + rest_col - rl).astype(np.intp)
    height, width = rest_crop.shape
    valid = (source_rows >= 0) & (source_rows < height) & (source_cols >= 0) & (source_cols < width)
    predicted = np.zeros(valid.shape, dtype=bool)
    predicted[valid] = rest_crop[source_rows[valid], source_cols[valid]]
    return predicted


def _followed_rest_holes(rest_records, current_holes, current_labels, *, max_shift):
    """Match only high-confidence rigid copies of pre-existing enclosed alpha holes.

    Requires similar area/aspect and >=88% overlap after bounded rigid registration so any
    new, widened, or merged crack remains visible to the stress gate.
    """
    if not rest_records or not current_holes.any():
        return np.zeros_like(current_holes)
    current_records = _hole_records(current_holes, current_labels)
    matched = np.zeros_like(current_holes)
    used_rest = set()
    for current in current_records:
        _, c_area, ct, cb, cl, cr, crow, ccol, ccrop = current
        best = None
        for r_idx, rest in enumerate(rest_records):
            _, r_area, rt, rb, rl, rr, rrow, rcol, rcrop = rest
            if r_idx in used_rest:
                continue
            area_ratio = c_area / max(1, r_area)
            if not 0.65 <= area_ratio <= 1.55:
                continue
            if not 0.55 <= (cb - ct) / max(1, rb - rt) <= 1.8:
                continue
            if not 0.55 <= (cr - cl) / max(1, rr - rl) <= 1.8:
                continue
            dy = int(round(crow - rrow))
            dx = int(round(ccol - rcol))
            if abs(dy) > max_shift or abs(dx) > max_shift:
                continue
            sr0, sr1 = rt + dy, rb + dy
            sc0, sc1 = rl + dx, rr + dx
            iy0, iy1 = max(ct, sr0), min(cb, sr1)
            ix0, ix1 = max(cl, sc0), min(cr, sc1)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            prediction = np.zeros_like(ccrop)
            prediction[iy0 - ct : iy1 - ct, ix0 - cl : ix1 - cl] = rcrop[
                iy0 - sr0 : iy1 - sr0, ix0 - sc0 : ix1 - sc0
            ]
            overlap = int((prediction & ccrop).sum())
            if overlap < 0.88 * max(c_area, r_area):
                angle = (_hole_axis(ccrop) - _hole_axis(rcrop) + math.pi / 2) % math.pi - math.pi / 2
                if 0 < abs(angle) <= math.radians(15):
                    rotated = _rotated_hole_prediction(rest, current, angle)
                    rotated_overlap = int((rotated & ccrop).sum())
                    if rotated_overlap > overlap:
                        prediction, overlap = rotated, rotated_overlap
            if overlap / max(1, c_area) < 0.88 or overlap / max(1, r_area) < 0.88:
                continue
            score = overlap / max(c_area, r_area)
            if best is None or score > best[0]:
                best = (score, r_idx, prediction)
        if best is not None:
            used_rest.add(best[1])
            # Exempt only the predicted old-hole pixels that are still present in
            # the current component. Any expansion or newly attached crack pixels
            # must remain in the stress mask.
            matched[ct:cb, cl:cr] |= best[2] & ccrop
    return matched


def _build_anchor_unwarper(renderer, modules):
    """Return ``(anchor_bone, unwarp_fn)`` registering pose alpha back to rest anchor frame.

    Eliminates false positives caused by rigid whole-body breathing/floating translation
    of pre-existing artwork holes and concave silhouettes, while preserving 100% of
    relative seam tears between moving child parts.
    """
    sk = getattr(renderer, 'sk', None)
    if (
        sk is None
        or not hasattr(sk, 'by_name')
        or not hasattr(renderer, 'pose')
        or not hasattr(renderer, 'origin_x')
        or not hasattr(renderer, 'origin_y')
        or not hasattr(renderer, '_canvas_sx')
        or not hasattr(renderer, '_canvas_sy')
    ):
        return None, lambda alpha, _t, _g: alpha

    anchor_roles = ('torso', 'body', 'pelvis', 'lower_body')
    anchor_mod = next(
        (m for m in modules if m.get('parent') is None and m.get('role') in anchor_roles and m.get('bone') in sk.by_name),
        None,
    )
    if anchor_mod is None:
        anchor_mod = next(
            (m for m in modules if m.get('role') in anchor_roles and m.get('bone') in sk.by_name),
            None,
        )
    if anchor_mod is None:
        anchor_mod = next(
            (
                m for m in modules
                if m.get('parent') is None
                and m.get('role') not in _EXCLUDED_STRESS_ROLES
                and m.get('role') != 'foot'
                and m.get('bone') in sk.by_name
            ),
            None,
        )
    if anchor_mod is None:
        return None, lambda alpha, _t, _g: alpha

    anchor_bone = anchor_mod['bone']
    ox, oy = float(renderer.origin_x), float(renderer.origin_y)
    sx, sy = float(renderer._canvas_sx), float(renderer._canvas_sy)
    F = np.array([[sx, 0.0, ox * sx], [0.0, -sy, oy * sy], [0.0, 0.0, 1.0]], dtype=np.float64)
    F_inv = np.linalg.inv(F)

    def _bone_mat(t, g):
        renderer.pose(t, gain=g)
        b = sk.by_name[anchor_bone]
        return np.array([[b.a, b.b, b.worldX], [b.c, b.d, b.worldY], [0.0, 0.0, 1.0]], dtype=np.float64)

    M0 = _bone_mat(0.0, 1.0)

    def _unwarp(alpha_2d, t, g):
        Mt = _bone_mat(t, g)
        try:
            P_inv = F @ M0 @ np.linalg.inv(Mt) @ F_inv
        except np.linalg.LinAlgError:
            return alpha_2d
        if np.allclose(P_inv, np.eye(3), atol=1e-3):
            return alpha_2d
        h, w = alpha_2d.shape[:2]
        try:
            import cv2
            return cv2.warpAffine(
                alpha_2d,
                P_inv[:2, :],
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        except Exception:
            try:
                P_fwd = np.linalg.inv(P_inv)
            except np.linalg.LinAlgError:
                return alpha_2d
            coeffs = (
                float(P_fwd[0, 0]), float(P_fwd[0, 1]), float(P_fwd[0, 2]),
                float(P_fwd[1, 0]), float(P_fwd[1, 1]), float(P_fwd[1, 2]),
            )
            return np.asarray(
                Image.fromarray(alpha_2d).transform((w, h), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR)
            )

    return anchor_bone, _unwarp


def _is_two_sided_exterior_notch(renderer, unwarp_fn, region, time, gain, border_px, enclosed_mask):
    """Verify that an exterior notch > threshold actually borders >=2 layers in the moved pose.

    Enclosed holes are always real and never filtered. For exterior open notches on a real
    SpineRenderer, if <=1 of the matched contact layers borders the region in the moved pose
    (e.g., two free-hanging ribbons swaying the same way leaving vacated exterior air),
    it is vacated outer air rather than a torn seam between two layers.
    """
    x0, y0, x1, y1 = region['bbox']
    if enclosed_mask[y0:y1, x0:x1].any():
        return True
    if getattr(renderer, 'sk', None) is None:
        return True
    layers = region.get('layers') or []
    if len(layers) < 2:
        return True
    h, w = enclosed_mask.shape[:2]
    pad = 12
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    touching = 0
    for lname in layers:
        try:
            layer_frame = renderer.frame(time, gain=gain, slot_names={lname})
        except Exception:
            return True
        layer_alpha = unwarp_fn(layer_frame[..., 3], time, gain)
        if int((layer_alpha[ry0:ry1, rx0:rx1] >= 120).sum()) >= 16:
            touching += 1
            if touching >= 2:
                return True
    return False


def primary_pressure_status(report, *, optional=False):
    if not report:
        return 'not_applicable' if optional else 'missing'
    level = (report.get('levels') or {}).get('1.0x')
    if level is not None:
        return 'fail' if level['largest_region_px'] > report['threshold_px'] else 'pass'
    return report.get('status', 'missing')


def inspect_exposure_stress(renderer, parts_dir, material, modules, times, *, threshold=None, gains=(1., 1.5),
                            observe_gap=None):
    """Measure missing opaque interior and open seams near material contacts at both gains."""
    roles = {m['id']:m.get('role') for m in modules}
    body = {part['name'] for part in material['parts'] if part.get('enabled', True)
            and roles.get(part.get('moduleId')) not in _EXCLUDED_STRESS_ROLES}
    from src.pipeline.local_hidden_backing import hard_backing_edges, read_hidden_backing_masks, slot_canvas_motion
    backings = read_hidden_backing_masks(parts_dir, material, modules)
    if not body:
        return {'status':'not_applicable', 'warnings':[], 'levels':{}}, None
    rest = renderer.frame(0., slot_names=body)
    rest_alpha = rest[...,3]
    long_edge = max(rest_alpha.shape)
    if threshold is None:
        scale = max(1.0, long_edge / 1800.0)
        threshold = int(round(120 * scale * scale))
    edge_guard = max(2, round(min(rest_alpha.shape)*.006))
    close_radius = max(12, round(min(rest_alpha.shape)*.02))
    interior = _eroded_u8(rest_alpha, edge_guard) >= 180
    max_hole_shift = max(12, round(min(rest_alpha.shape) * .18))
    rest_holes_mask, rest_holes_labels = _interior_transparency(rest_alpha)
    rest_hole_records = _hole_records(rest_holes_mask, rest_holes_labels)
    contacts, sweep = _rest_contacts(parts_dir, material, body, interior)
    anchor_bone, unwarp_fn = _build_anchor_unwarper(renderer, modules)
    levels, warnings, worst = {}, [], None
    extreme = None
    largest_motion = -1
    for gain in gains:
        frames = []
        for time in times:
            if time == 0:
                continue
            pose = renderer.frame(time, gain=gain, slot_names=body)
            aligned_alpha = unwarp_fn(pose[...,3], time, gain)
            transparent = aligned_alpha < 40
            spans = _components(transparent)
            exterior = np.unique(np.concatenate((spans[0], spans[-1], spans[:,0], spans[:,-1])))
            enclosed = transparent & ~np.isin(spans, exterior)
            # Only flag exterior transparent pixels inside sweep when they form a genuine seam notch/gap
            # between moving body parts (filled by closing the moved silhouette), not normal outer drift.
            closed_pose = _morph_close(~transparent, close_radius)
            followed_holes = _followed_rest_holes(rest_hole_records, enclosed, spans, max_shift=max_hole_shift)
            missing = ((transparent & sweep & closed_pose) | (enclosed & interior)) & ~followed_holes
            raw_regions = _exposure_regions(missing, contacts, include_mask=observe_gap is not None)
            regions = []
            for region in raw_regions:
                if region['area_px'] > threshold and not _is_two_sided_exterior_notch(
                    renderer, unwarp_fn, region, time, gain, edge_guard, enclosed & interior
                ):
                    continue
                region['time'] = time
                if observe_gap is not None:
                    mask = region.pop('mask')
                    if gain == 1.:
                        observe_gap(region, mask, anchor_bone)
                region['kind'] = 'transparent_gap'
                regions.append(region)
            if backings:
                import cv2
                visible = np.zeros(rest_alpha.shape, dtype=bool)
                for bone, mask, higher in backings:
                    transform = slot_canvas_motion(renderer, bone, time, gain)
                    projected = cv2.warpAffine(mask.astype(np.uint8), transform[:2], rest_alpha.shape[::-1],
                                               flags=cv2.INTER_NEAREST) > 0
                    occluders = higher & body
                    if projected.any() and occluders:
                        projected &= renderer.frame(time, gain=gain, slot_names=occluders)[..., 3] < 220
                    visible |= projected
                hard = unwarp_fn(hard_backing_edges(pose, visible).astype(np.uint8) * 255, time, gain) >= 128
                regions.extend({**region, 'time':time, 'kind':'hard_backing_edge'}
                               for region in _exposure_regions(hard & ~transparent, contacts))
                regions.sort(key=lambda region: region['area_px'], reverse=True)
            area = sum(region['area_px'] for region in regions)
            if gain == 1.5:
                motion = int(((pose[...,3] >= 120) != (rest_alpha >= 120)).sum())
                if motion > largest_motion:
                    largest_motion = motion
                    extreme = time, pose
            if area:
                frames.append({'time':time, 'area_px':area, 'regions':regions})
                if gain == 1.5 and (worst is None or regions[0]['area_px'] > worst[0]['area_px']):
                    worst = regions[0], pose
        key = f'{gain:.1f}x'
        peak = max((frame['area_px'] for frame in frames), default=0)
        largest = max((region['area_px'] for frame in frames for region in frame['regions']), default=0)
        levels[key] = {'peak_exposure_px':peak, 'largest_region_px':largest, 'frames':frames}
        if largest > threshold:
            warnings.append({'code':'max_slider_exposure','gain':gain,'peak_exposure_px':peak,'largest_region_px':largest})
    return {'status':primary_pressure_status({'levels':levels,'threshold_px':threshold}),'threshold_px':threshold,'sample_times':list(times),
            'levels':levels,'warnings':warnings,'contact_pairs':[pair for pair, _, _ in contacts],
            'edge_guard_px':edge_guard,'body_layer_count':len(body),
            'anchor_registered':anchor_bone is not None,'anchor_bone':anchor_bone}, worst or (
                ({'time':extreme[0], 'area_px':0, 'bbox':[0,0,rest.shape[1],rest.shape[0]], 'layers':[]},extreme[1])
                if extreme else None)

def render_layer_sheet(parts_dir, material, out_dir):
    parts = sorted(material['parts'], key=lambda part: part['drawOrder'])
    tile, header, columns = 220, 27, min(5, max(1, len(parts)))
    sheet = Image.new('RGB', (columns*tile, math.ceil(len(parts)/columns)*(tile+header)), (38,38,40))
    tile_bg = Image.new('RGB',(tile,tile),(112,112,112))
    checker = ImageDraw.Draw(tile_bg)
    for y in range(0,tile,14):
        for x in range(0,tile,14):
            if (x//14+y//14)%2:
                checker.rectangle((x,y,x+13,y+13), fill=(150,150,150))
    draw = ImageDraw.Draw(sheet)
    for index, part in enumerate(parts):
        x, y = index%columns*tile, index//columns*(tile+header)
        sheet.paste(tile_bg,(x,y+header))
        with Image.open(Path(parts_dir)/part['image']) as source:
            rgba = source.convert('RGBA');rgba.thumbnail((tile-12,tile-12),Image.Resampling.LANCZOS)
            sheet.paste(rgba,(x+(tile-rgba.width)//2,y+header+(tile-rgba.height)//2),rgba)
        draw.text((x+7,y+7),f"{index+1:02d}  {part['name']}",fill='white')
    sheet.save(Path(out_dir)/'all-layers-sheet.jpg',quality=94)


def inspect_dynamic_silhouette_ghost(renderer, parts_dir, material, modules, times, *, threshold=None):
    """Detect hidden moving back-layer pixels poking out past static front silhouettes into open air."""
    sk = getattr(renderer, 'sk', None)
    if sk is None or not hasattr(sk, 'by_name'):
        return {'status': 'not_applicable', 'warnings': [], 'levels': {}}, None
    mod_by_id = {m['id']: m for m in modules}
    static_mods, moving_mods = set(), set()
    for m in modules:
        bname = m.get('bone')
        if not bname or bname not in sk.by_name:
            continue
        renderer.pose(0., gain=1.5)
        b0 = sk.by_name[bname]
        m0 = np.array([b0.a, b0.b, b0.c, b0.d, b0.worldX, b0.worldY], dtype=np.float64)
        max_delta = 0.0
        for t in times:
            if t == 0:
                continue
            renderer.pose(t, gain=1.5)
            bt = sk.by_name[bname]
            mt = np.array([bt.a, bt.b, bt.c, bt.d, bt.worldX, bt.worldY], dtype=np.float64)
            max_delta = max(max_delta, float(np.abs(mt - m0).max()))
        role = str(m.get('role') or '').lower()
        if max_delta < 1e-3 and role in ('lower_body', 'foot', 'ground'):
            static_mods.add(m['id'])
        elif max_delta >= 1e-3 and role not in _EXCLUDED_STRESS_ROLES:
            moving_mods.add(m['id'])

    enabled = [p for p in material.get('parts') or [] if p.get('enabled', True)]
    static_slots = {p['name'] for p in enabled if p.get('moduleId') in static_mods}
    moving_slots = {p['name'] for p in enabled if p.get('moduleId') in moving_mods}
    if not static_slots or not moving_slots:
        return {'status': 'not_applicable', 'warnings': [], 'levels': {}}, None

    all_slots = static_slots | moving_slots
    rest_all = renderer.frame(0., slot_names=all_slots)
    rest_static = renderer.frame(0., slot_names=static_slots)
    rest_moving = renderer.frame(0., slot_names=moving_slots)
    rest_alpha = rest_all[..., 3]
    static_alpha = rest_static[..., 3] >= 180
    long_edge = max(rest_alpha.shape)
    if threshold is None:
        scale = max(1.0, long_edge / 1800.0)
        threshold = int(round(60 * scale * scale))

    band_px = max(10, round(long_edge * 0.015))
    guard_px = max(10, round(long_edge * 0.018))
    open_r = max(2, round(long_edge * 0.0025))
    moving_vis = (rest_moving[..., 3] >= 32) & (~static_alpha)
    try:
        import cv2
        k = open_r * 2 + 1
        moving_sub = cv2.morphologyEx(moving_vis.astype(np.uint8), cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    except Exception:
        moving_sub = moving_vis
    static_outer_band = _dilated(static_alpha, band_px) & (rest_alpha < 16) & (~_dilated(moving_sub, guard_px))
    if not static_outer_band.any():
        return {'status': 'pass', 'threshold_px': threshold, 'warnings': [], 'levels': {},
                'static_slots': sorted(static_slots), 'moving_slots': sorted(moving_slots)}, None

    levels, warnings, worst = {}, [], None
    for gain in (1., 1.5):
        frames = []
        for t in times:
            if t == 0:
                continue
            pose_m = renderer.frame(t, gain=gain, slot_names=moving_slots)
            ghost = static_outer_band & (pose_m[..., 3] >= 40)
            regions = []
            for spans, area in _mask_spans(ghost):
                if area < 4:
                    continue
                l, top, r, b = _bounds(spans)
                regions.append({'area_px': int(area), 'bbox': [int(l), int(top), int(r), int(b)], 'time': t})
            regions.sort(key=lambda item: item['area_px'], reverse=True)
            total_area = sum(item['area_px'] for item in regions)
            if total_area:
                frames.append({'time': t, 'area_px': total_area, 'regions': regions[:8]})
                if gain == 1.5 and regions and (worst is None or regions[0]['area_px'] > worst[0]['area_px']):
                    worst = regions[0], renderer.frame(t, gain=gain)
        key = f'{gain:.1f}x'
        peak = max((f['area_px'] for f in frames), default=0)
        largest = max((r['area_px'] for f in frames for r in f['regions']), default=0)
        levels[key] = {'peak_ghost_px': peak, 'largest_region_px': largest, 'frames': frames}
        if largest > threshold:
            warnings.append({'code': 'dynamic_silhouette_ghost', 'gain': gain,
                             'peak_ghost_px': peak, 'largest_region_px': largest})
    return {
        'status': primary_pressure_status({'levels': levels, 'threshold_px': threshold}),
        'threshold_px': threshold,
        'levels': levels,
        'warnings': warnings,
        'static_slots': sorted(static_slots),
        'moving_slots': sorted(moving_slots),
    }, worst


def _rigid_gap_groups(renderer, modules, times):
    """Group rigid region slots whose actual canvas transforms agree at every inspected pose."""
    from src.pipeline.local_hidden_backing import slot_canvas_motion

    sk = getattr(renderer, 'sk', None)
    if sk is None or not hasattr(renderer, '_canvas_sx'):
        return []
    rigid_bones = {m['bone'] for m in modules if m.get('shape') == 'rigid' and m.get('bone')}
    groups = []
    motions = {}
    for slot in sk.slots:
        name, bone = slot['name'], slot['bone']
        if bone not in rigid_bones:
            continue
        attachment = sk.attachments.get(name, {}).get(slot.get('attachment'), {})
        if not attachment or attachment.get('type', 'region') != 'region':
            continue
        if bone not in motions:
            motions[bone] = np.stack([slot_canvas_motion(renderer, bone, time) for time in times])
        motion = motions[bone]
        linear = motion[:, :2, :2]
        if not np.allclose(np.linalg.det(linear), 1, atol=1e-5) or not np.allclose(
            linear @ linear.transpose(0, 2, 1), np.eye(2), atol=1e-5
        ):
            continue
        for group_motion, names in groups:
            if np.allclose(group_motion, motion, atol=1e-6, rtol=0):
                names.add(name)
                break
        else:
            groups.append((motion, {name}))
    return [(motion, names) for motion, names in groups
            if not np.allclose(motion, np.eye(3), atol=1e-6, rtol=0)]


def _rigid_voids(renderer, groups, time_index, time, rest_alpha, missing):
    """Subtract only old transparent pixels carried inside an independently enclosed rigid group."""
    height, width = missing.shape
    size = (width, height)
    native_size = rest_alpha.shape[::-1]
    rest_image = Image.fromarray(rest_alpha)
    for motion, names in groups:
        transform = motion[time_index]
        if np.allclose(transform, np.eye(3), atol=1e-6, rtol=0):
            continue
        # Move the native alpha before downsampling, as for the posed render.
        # Moving quarter-resolution alpha first can close a thin original void.
        moved = rest_image.transform(
            native_size, Image.Transform.AFFINE, np.linalg.inv(transform)[:2].ravel(),
            resample=Image.Resampling.BILINEAR, fillcolor=255,
        )
        transported = np.asarray(moved.resize(size)) < 40
        if not (transported & missing).any():
            continue
        isolated = renderer.frame(time, slot_names=names)[..., 3]
        enclosed, _ = _interior_transparency(Image.fromarray(isolated).resize(size))
        missing &= ~(transported & enclosed)
    return missing


def inspect_dynamic(renderer, frames, original, out_dir, *, parts_dir=None, material=None, stress_renderer=None):
    out=Path(out_dir);times=sorted(frames);base=frames[0.]
    report={'sample_times':times,'gap_detection_scope':'new enclosed transparent holes after rigid void transport; open contacts are shown by angle and material seam crops',
            'new_gap':{'area_px':0,'time':0.,'bbox':None},'relative_angles':[]}
    contract=renderer.build_report.get('moduleContract',{}) if hasattr(renderer,'build_report') else {}
    if not contract:
        import json
        contract=json.loads((renderer.rig_dir/'rig-build-report.json').read_text()).get('moduleContract',{})
    modules=contract.get('modules',[])
    groups = _rigid_gap_groups(renderer, modules, times)
    # Work at quarter resolution for detection, retain native crops for review.
    size = (max(1, base.shape[1] // 4), max(1, base.shape[0] // 4))
    initial = np.asarray(Image.fromarray(base[..., 3]).resize(size))
    interior = np.asarray(Image.fromarray(initial).filter(ImageFilter.MinFilter(5))) > 180
    reference = np.zeros((*interior.shape, 4), np.uint8)
    reference[..., 3] = interior * 255
    # Pre-existing enclosed holes/slits of the rest artwork move with their owner
    # part. Recognize their rigid-followed copy exactly as inspect_exposure_stress
    # does, so only genuinely new tears count as gaps; expansion beyond the
    # old-hole footprint still remains in the missing mask.
    rest_holes_mask, rest_holes_labels = _interior_transparency(initial)
    rest_hole_records = _hole_records(rest_holes_mask, rest_holes_labels)
    max_hole_shift = max(3, round(min(initial.shape) * .18))
    for index, t in enumerate(times):
        if t == 0.:
            continue
        alpha = Image.fromarray(frames[t][..., 3]).resize(size)
        enclosed, spans = _interior_transparency(alpha)
        # A closing silhouette can enclose pre-existing exterior air. Only
        # transparent pixels that replace solid rest interior are candidates.
        missing = enclosed & interior
        if not missing.any():
            continue
        missing = _rigid_voids(renderer, groups, index, t, base[..., 3], missing)
        followed = _followed_rest_holes(rest_hole_records, enclosed, spans, max_shift=max_hole_shift)
        missing &= ~followed
        if not missing.any():
            continue
        current = np.zeros_like(reference)
        current[..., 3] = np.where(missing, 0, 255)
        regions = check_missing_original_regions(reference, current, min_area=4)
        if regions and regions[0]['area_px']*16>report['new_gap']['area_px']:
            report['new_gap']={'area_px':regions[0]['area_px']*16,'time':t,
                               'bbox':[v*4 for v in regions[0]['bbox']]}
    arms=[m for m in modules if m.get('role') in ('arm','upper_arm','forearm','hand')]
    anchors=[m for m in modules if m.get('role') in ('head','torso','body')]
    rows=[];rigid_error=0.;rigid_where=None
    for arm in arms:
        for anchor in anchors:
            record={'pair':[anchor['id'],arm['id']],'max_relative_angle_degrees':0.,'time':0.}
            angles=[]
            for t in times:
                renderer.pose(t)
                bones=[renderer.sk.by_name[m['bone']] for m in (anchor,arm)]
                angles.append(math.degrees(math.atan2(bones[1].c,bones[1].a)-math.atan2(bones[0].c,bones[0].a)))
            values=[abs((angle-angles[0]+180)%360-180) for angle in angles]
            index=int(np.argmax(values));record.update(max_relative_angle_degrees=values[index],time=times[index])
            pivots=np.array([anchor['pivot'],arm['pivot']]);center=pivots.mean(axis=0)
            radius=max(80.,base.shape[0]*.10,float(np.linalg.norm(pivots[0]-pivots[1]))*.65)
            box=[max(0,int(center[0]-radius)),max(0,int(center[1]-radius)),
                 min(base.shape[1],int(center[0]+radius)),min(base.shape[0],int(center[1]+radius))]
            record['bbox']=box;report['relative_angles'].append(record)
            rows.append((anchor['id']+' / '+arm['id'],record))
    for t in times:
        renderer.pose(t)
        for m in modules:
            if m.get('shape')=='rigid' and m.get('partClass') != 'effect':
                matrix=renderer.sk.by_name[m['bone']].matrix()[:,:2]
                deviation=float(np.abs(np.linalg.svd(matrix,compute_uv=False)-1).max())
                if deviation>=rigid_error:
                    rigid_error=deviation
                    boxes=[]
                    for mask_path in m.get('visibleMasks') or []:
                        try:
                            with Image.open(mask_path) as mask_image:
                                alpha=np.asarray(mask_image.convert('L'))
                        except (OSError, ValueError):
                            continue
                        ys,xs=np.nonzero(alpha>8)
                        if xs.size:
                            boxes.append((int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1))
                    bbox=([min(box[0] for box in boxes),min(box[1] for box in boxes),
                           max(box[2] for box in boxes),max(box[3] for box in boxes)] if boxes else None)
                    rigid_where={'part':m.get('id'),'time':t,'bbox':bbox}
    report['rigid_max_singular_deviation']=rigid_error
    if rigid_where:
        report['rigid_max_singular_where']=rigid_where
    # Planted weapon tips must stay within 0.5px of their rest ground contact
    # for the whole loop. Drift is measured on the actual skinned mesh
    # vertices nearest the rest contact point, so an open lift-off gap cannot
    # hide behind enclosed-hole-only gap accounting.
    planted_report={}
    has_planted=any((m.get('plantedParts')or[])and isinstance(m.get('plantTip'),(list,tuple))and len(m.get('plantTip'))==2 for m in modules)
    slot_by_name={row['name']:row for row in renderer.sk.slots}if has_planted else {}
    alpha_nz=np.nonzero(base[...,3]>8)
    body_h=float(alpha_nz[0].max()-alpha_nz[0].min()+1)if alpha_nz[0].size else float(base.shape[0])
    tip_limit=max(0.5,0.5*body_h/1080.0)
    for m in modules:
        planted=[name for name in (m.get('plantedParts')or[])if name in slot_by_name]
        tip=m.get('plantTip')
        if not planted or not isinstance(tip,(list,tuple))or len(tip)!=2:
            continue
        tip_xy=np.asarray(tip,dtype=float)*np.array([float(getattr(renderer,'_canvas_sx',1.0)),float(getattr(renderer,'_canvas_sy',1.0))])
        record={'pieces':planted,'maxTipDriftPx':0.0,'time':0.0,'measuredPieces':[],'limitPx':tip_limit,'passed':True}
        renderer.pose(None)
        rest_vertices={}
        anchor_index={}
        plant_bi=renderer.sk.bone_index.get(m.get('plantBone'))
        for name in planted:
            slot=slot_by_name[name]
            world,_,_,att=renderer.sk.attachment_vertices(slot)
            rest=np.asarray(renderer.to_canvas(world),dtype=float)
            # Measure every fully pinned vertex (plant weight >= 0.99), independent
            # of any radius or the declared tip: a tampered plantTip cannot narrow
            # the anchor set, and render scale cannot cut vertices out.
            idx=np.array([],dtype=int)
            if plant_bi is not None and att.get('type')=='mesh' and len(att.get('vertices',[]))!=len(att.get('uvs',[])):
                data=att['vertices'];i=0;k=0
                n=len(rest)
                pw=np.zeros(n)
                while i<len(data) and k<n:
                    cnt=int(data[i]);i+=1
                    for _ in range(cnt):
                        bi,wt=int(data[i]),float(data[i+3]);i+=4
                        if bi==plant_bi:pw[k]=wt
                    k+=1
                idx=np.nonzero(pw>=0.99)[0]
            rest_vertices[name]=rest
            anchor_index[name]=idx
        for t in times:
            renderer.pose(t)
            for name in planted:
                if not len(anchor_index[name]):
                    continue
                world,_,_,_=renderer.sk.attachment_vertices(slot_by_name[name])
                cur=np.asarray(renderer.to_canvas(world),dtype=float)
                if cur.shape!=rest_vertices[name].shape:
                    continue
                idx=anchor_index[name]
                drift=float(np.linalg.norm(cur[idx]-rest_vertices[name][idx],axis=1).max())
                if drift>record['maxTipDriftPx']:
                    record['maxTipDriftPx']=drift;record['time']=t
                if name not in record['measuredPieces']:
                    record['measuredPieces'].append(name)
        # Every declared planted piece must contribute measured pin anchors:
        # a piece whose weights are all blended (< 0.99) is not anchored at all
        # and must not hide behind a sibling that is.
        record['passed']=(sorted(record['measuredPieces'])==sorted(planted))and record['maxTipDriftPx']<=tip_limit
        planted_report[m['id']]=record
    if planted_report:
        report['planted_tip']=planted_report
    report['material_seams'] = _material_seams(frames, times, parts_dir, material) if parts_dir is not None and material else []
    rows.extend(('Seam: ' + ' / '.join(record['pair']), record) for record in report['material_seams'])
    if stress_renderer is not None and parts_dir is not None and material:
        report['exposure_stress'], worst = inspect_exposure_stress(stress_renderer, parts_dir, material, modules, times)
        report['dynamic_silhouette_ghost'], worst_ghost = inspect_dynamic_silhouette_ghost(
            stress_renderer, parts_dir, material, modules, times
        )
        render_layer_sheet(parts_dir, material, out)
        if worst_ghost and worst_ghost[0]['area_px'] > int(report['dynamic_silhouette_ghost'].get('threshold_px') or 0):
            g_reg, g_frame = worst_ghost
            gl, gt, gr, gb = g_reg['bbox']
            g_border = max(28, round(max(gr - gl, gb - gt) * .45))
            rows.insert(0, ('150% silhouette ghost · ' + str(g_reg['area_px']) + ' px',
                {**g_reg, 'bbox': [max(0, gl - g_border), max(0, gt - g_border),
                                   min(base.shape[1], gr + g_border), min(base.shape[0], gb + g_border)], 'frame': g_frame}))
        if worst:
            region, frame = worst
            Image.fromarray(over_bg(frame,(125,125,125))).save(out/'stress-150-frame.jpg',quality=94)
            left, top, right, bottom = region['bbox']
            border = max(22, round(max(right-left, bottom-top)*.35))
            rows.insert(0, ('150% exposure · '+str(region['area_px'])+' px',
                {**region,'bbox':[max(0,left-border),max(0,top-border),min(base.shape[1],right+border),min(base.shape[0],bottom+border)],'frame':frame}))
    if report['new_gap']['bbox']: rows.insert(0,('Largest new alpha gap',report['new_gap']))
    if not rows:rows=[('Full character',{'time':times[-1],'bbox':[0,0,base.shape[1],base.shape[0]]})]
    tile=420;sheet=Image.new('RGB',(tile*3, (tile+34)*len(rows)),(115,115,115));draw=ImageDraw.Draw(sheet)
    original_image=Image.fromarray(original).convert('RGBA');bg=Image.new('RGBA',original_image.size,(125,125,125,255));bg.alpha_composite(original_image)
    for i,(label,record) in enumerate(rows):
        box=record['bbox'];t=record['time']
        for j,im in enumerate([bg.convert('RGB'),Image.fromarray(over_bg(base,(125,125,125))),Image.fromarray(over_bg(record.get('frame', frames[t]),(125,125,125)))]):
            crop=im.crop(box);scale=tile/max(crop.size);crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS);x=j*tile;y=i*(tile+34)
            sheet.paste(crop,(x+(tile-crop.width)//2,y+34))
            draw.text((x+6,y+8),label+' '+['original','t=0',f't={t:g}s'][j],fill='white')
    sheet.save(out/'seam-worst-crops.jpg',quality=94)
    return report
