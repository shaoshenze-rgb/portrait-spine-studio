"""Dynamic joint-dislocation measurement for the H4 motion-integrity gate.

For every parent/child module pair in the motion plan, the rest-pose exit
line is the band where the child's rest alpha meets the parent's rest alpha
(their shared contact region in the artwork frame). Along that line we
sample pairs of adjacent pixels straddling the border: one on the child
side, one on the parent side. At rest their separation is a few pixels.

During the loop both parts move. A joint stays glued when the child's border
region remains adjacent to the parent's body; a dislocation opens a visible
gap between them. Because exact per-pixel correspondence tracking through
mesh deformations is not invertible, separation is measured conservatively
in the rendered frames:

    separation(t) = distance from the child contact band (moved with the
    child) to the nearest parent pixel at time t, minus the same distance
    measured at rest.

The child contact band at time t is the rendered child mask eroded toward
the rest contact line: specifically, the rendered child alpha dilated by
the same radius used at rest and clipped to the neighborhood of the child's
rendered body. Pairs with no shared rest boundary (floating pieces by
design) are exempt; pairs whose contact band vanishes report not
measurable. No character ids or phenomenon-specific words here.
"""
from __future__ import annotations

import numpy as np

SAMPLE_TIMES = [i * 0.5 for i in range(16)]
_DILATE_RADIUS = 2
_MAX_SAMPLES = 96


def _dilate(mask, radius=_DILATE_RADIUS):
    from scipy import ndimage
    return ndimage.binary_dilation(mask, iterations=radius)


def _distance_to(mask):
    from scipy import ndimage
    if mask.all():
        return np.zeros(mask.shape, dtype=np.float32)
    return ndimage.distance_transform_edt(~mask)


def _contour_contact(child_mask, parent_mask):
    """Child contour pixels touching or slightly buried in the parent.

    Returns (xs, ys, burial, inside): burial is the depth into the parent and
    inside marks pixels geometrically within the parent mask. Both matter: a
    joint is where the child ENTERS the parent, and long parallel adjacency
    lines (a leg silhouette sliding past the torso edge) pollute the seam
    with pixels that never overlap the parent at all."""
    from scipy import ndimage
    overlap = child_mask & _dilate(parent_mask)
    if not overlap.any():
        return None
    depth_child = ndimage.distance_transform_edt(child_mask)
    contour = overlap & (depth_child <= 2.0)
    if not contour.any():
        contour = overlap
    depth_parent = ndimage.distance_transform_edt(parent_mask)
    ys, xs = np.nonzero(contour)
    burial = depth_parent[ys, xs].astype(np.float64)
    inside = parent_mask[ys, xs]
    return xs, ys, burial, inside


def select_hinge(child_mask, parent_mask, *, motion_type=None, role=None):
    """Pick the hinge cluster on the child's exit seam by part semantics.

    Rules (resolution-independent geometry, no character ids):
    - the exit seam is the least-buried quarter of the child contour contact;
    - lower-body rigid parts hinge at the TOP of the seam (the hip band, not
      the feet): the topmost 12% of seam points;
    - soft chains (hair/tails/capes) hinge at the root: the 15% of seam points
      nearest the parent centroid;
    - other rigid parts hinge at the seam's weighted centroid.
    Returns a dict with the hinge canvas position, selection spread and the
    full contact width, or None when there is no contact at all.
    """
    found = _contour_contact(child_mask, parent_mask)
    if found is None:
        return None
    xs, ys, burial, inside = found
    # The seam is selected from pixels geometrically INSIDE the parent only.
    # Adjacent-but-never-overlapping pixels (long parallel silhouettes) carry
    # burial 0 and would otherwise dominate the least-buried quarter, turning
    # a narrow true junction into a hundreds-of-pixels wide false contact
    # band. Contact width is likewise measured on the inside pixels: it
    # describes the anatomical junction, not the adjacency.
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    contact_width = max(bw, bh)
    if inside.any():
        xi, yi = xs[inside], ys[inside]
        contact_width = max(float(xi.max() - xi.min() + 1), float(yi.max() - yi.min() + 1))
        xs, ys, burial = xs[inside], ys[inside], burial[inside]
    q25 = float(np.quantile(burial, 0.25)) if len(burial) else 0.0
    keep = burial <= max(q25, 2.0)
    xs_s, ys_s, b_s = xs[keep].astype(np.float64), ys[keep].astype(np.float64), burial[keep]
    if not len(xs_s):
        return None

    weights = 1.0 / (1.0 + b_s)
    if role == 'lower_body':
        # Hip band: the topmost slice of the seam (smallest canvas y).
        order = np.argsort(ys_s)
        count = max(1, int(round(0.12 * len(xs_s))))
        pick = order[:count]
    elif motion_type == 'soft' or (role and 'arm' in str(role)):
        # Soft-chain roots and limbs hinge nearest the parent body centroid.
        pys, pxs = np.nonzero(parent_mask)
        pcx, pcy = float(pxs.mean()), float(pys.mean())
        dist = np.hypot(xs_s - pcx, ys_s - pcy)
        order = np.argsort(dist)
        count = max(1, int(round(0.15 * len(xs_s))))
        pick = order[:count]
    else:
        pick = np.arange(len(xs_s))

    px, py, pw = xs_s[pick], ys_s[pick], weights[pick]
    hx = float((px * pw).sum() / pw.sum())
    hy = float((py * pw).sum() / pw.sum())
    radius = np.hypot(px - hx, py - hy)
    p90 = float(np.quantile(radius, 0.9)) if len(radius) else 0.0
    return {
        'x': round(hx, 2), 'y': round(hy, 2),
        'samples': int(len(pick)),
        'p90_radius_px': round(p90, 2),
        'contact_width_px': round(contact_width, 2),
    }


def measure_hinge(skeleton, hinge_world, child_bone, parent_bone, times, *, animation='idle'):
    """Track one hinge point driven by the child bone against the parent bone.

    d(t) is the distance between where the child bone carries the hinge and
    where it would sit if glued to the parent bone — zero when the pivot is
    correct. Also returns the relative rotation span (degrees) and the
    parent translation span, so callers can judge measurability."""
    skeleton.setup_pose()
    skeleton.update_world()
    rest = {b.name: b.matrix().copy() for b in skeleton.bones}
    if child_bone not in rest or parent_bone not in rest:
        return None
    mc0, mp0 = rest[child_bone], rest[parent_bone]
    try:
        local_c = np.linalg.solve(mc0[:, :2], hinge_world - mc0[:, 2])
        local_p = np.linalg.solve(mp0[:, :2], hinge_world - mp0[:, 2])
    except np.linalg.LinAlgError:
        return None

    def rot_deg(m):
        return float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))

    base_angle = rot_deg(mc0) - rot_deg(mp0)
    base_translation = mp0[:, 2].copy()
    ds, angles, translations = [], [], []
    for t in times:
        skeleton.apply(animation, float(t))
        mc = skeleton.by_name[child_bone].matrix()
        mp = skeleton.by_name[parent_bone].matrix()
        carried = mc[:, :2] @ local_c + mc[:, 2]
        glued = mp[:, :2] @ local_p + mp[:, 2]
        ds.append(float(np.linalg.norm(carried - glued)))
        angles.append(rot_deg(mc) - rot_deg(mp) - base_angle)
        translations.append(float(np.linalg.norm(mp[:, 2] - base_translation)))
    ds = np.asarray(ds)
    angles = np.asarray(angles)
    theta_deg = float(np.abs(angles).max()) if len(angles) else 0.0
    d_max = float(ds.max()) if len(ds) else 0.0
    worst_time = times[int(ds.argmax())] if len(ds) else None
    theta_rad = np.radians(theta_deg)
    lever = float(d_max / theta_rad) if theta_rad > 1e-9 else None
    return {
        'd_max_px': round(d_max, 2),
        'theta_max_deg': round(theta_deg, 3),
        'lever_px': round(lever, 2) if lever is not None else None,
        'parent_translation_max_px': round(max(translations), 2) if translations else 0.0,
        'worst_time': worst_time,
    }


def _measure_hinge_pair(skeleton, frame, child_rest, parent_rest, module, modules,
                        child_id, parent_id, times):
    """Pivot-accuracy tracking for one joint: a HUMAN-REVIEW hint, never a red
    gate. Returns measurable:false with a reason whenever the geometry cannot
    prove the hinge — wide contact bands, excessive cluster spread, or a
    rotation too small for a 4px distance to expose a lever-arm error."""
    if skeleton is None or frame is None:
        return {'measurable': False, 'reason': 'skeleton unavailable'}
    role = module.get('role')
    if role == 'effect_group' or module.get('motion_type') == 'effect':
        return {'measurable': False, 'exempt': True, 'reason': 'effect module'}
    hinge = select_hinge(child_rest, parent_rest,
                         motion_type=module.get('motion_type'), role=role)
    if hinge is None:
        return {'measurable': False, 'exempt': True, 'reason': 'no shared boundary at rest'}
    if hinge['contact_width_px'] > 40:
        return {'measurable': False, 'exempt': True,
                'reason': 'contact band {:.0f}px wide — no single hinge provable'.format(
                    hinge['contact_width_px']),
                'hinge': hinge}
    if hinge['p90_radius_px'] > 40:
        return {'measurable': False, 'exempt': True,
                'reason': 'hinge cluster p90 spread {:.0f}px — no single hinge provable'.format(
                    hinge['p90_radius_px']),
                'hinge': hinge}

    child_bone = ('bend_{}1'.format(child_id) if module.get('motion_type') == 'soft'
                  else 'module_{}'.format(child_id))
    if child_bone not in skeleton.by_name:
        child_bone = 'module_{}'.format(child_id)
    parent_bone = 'module_{}'.format(parent_id)
    if child_bone not in skeleton.by_name or parent_bone not in skeleton.by_name:
        return {'measurable': False, 'reason': 'driver bones missing', 'hinge': hinge}

    # canvas pixel -> skeleton world (the document origin lives at -x/-y)
    cx, cy = hinge['x'], hinge['y']
    world = np.array([cx - frame['ox'], frame['oy'] - cy], dtype=np.float64)
    tracked = measure_hinge(skeleton, world, child_bone, parent_bone, times)
    if tracked is None:
        return {'measurable': False, 'reason': 'hinge solve failed', 'hinge': hinge}
    # Measurable rotation is required: below ~1 degree of swing a few pixels
    # of distance noise masks a lever-arm error of hundreds of pixels, so the
    # verdict would be noise rather than measurement.
    if tracked['theta_max_deg'] < 1.0:
        return {'measurable': False, 'exempt': True,
                'reason': 'rotation {:.2f}° too small to expose pivot error'.format(
                    tracked['theta_max_deg']),
                'hinge': hinge, **tracked}
    return {'measurable': True, 'hinge': hinge, **tracked}


def measure(renderer, motion_plan, prepared_dir, *, sample_times=None):
    """Measure joint separation for all parent/child module pairs.

    `renderer` is a SpineRenderer bound to the production rig; `motion_plan`
    is the baked motion-plan payload; `prepared_dir` holds the full-frame
    prepared layer PNGs used to derive rest masks. Returns
    {'measured': bool, 'pairs': [...]} where each measurable pair carries
    max_separation_px and worst_time.
    """
    from pathlib import Path
    from PIL import Image

    times = list(sample_times or SAMPLE_TIMES)
    frame_cache = {}
    modules = {m['id']: m for m in motion_plan.get('modules', [])}
    prepared_dir = Path(prepared_dir)

    # Hinge tracking runs on bone world matrices — no rasterization. The
    # skeleton is the authoritative animation source; canvas pixels convert
    # 1:1 through the spine document's origin metadata.
    skeleton = None
    hinge_frame = None
    try:
        from src.render.spine_runtime import Skeleton
        spine_dir = Path(renderer.rig_dir)
        spine_json = next((f for f in sorted(spine_dir.glob('*.spine.json')) if f.is_file()), None)
        if spine_json is not None:
            skeleton = Skeleton(spine_json)
            meta = skeleton.json.get('skeleton') or {}
            width = int(round(float(meta.get('width') or 0)))
            height = int(round(float(meta.get('height') or 0)))
            if width and height:
                hinge_frame = {
                    'ox': -float(meta.get('x', -width / 2.0)),
                    'oy': float(height) + float(meta.get('y', 0.0)),
                    'width': width, 'height': height,
                }
    except Exception:
        skeleton = None
        hinge_frame = None

    rest_masks = {}
    for png in sorted((prepared_dir / 'layers').glob('*.png')):
        arr = np.asarray(Image.open(png).convert('RGBA'))
        rest_masks[png.stem] = arr[..., 3] >= 128
    if not rest_masks:
        return {'measured': False, 'pairs': [], 'reason': 'no prepared layers'}

    module_pieces = {}
    # authoritative module->pieces mapping comes from the rig build report
    # (attachments carry moduleId/pieceId); fall back to plan fields.
    rig_report = Path(renderer.rig_dir) / 'rig-build-report.json'
    if rig_report.is_file():
        import json as _json
        try:
            rep = _json.loads(rig_report.read_text(encoding='utf-8'))
            for att in rep.get('attachments') or []:
                mid = att.get('moduleId')
                pid = att.get('pieceId') or att.get('part')
                if mid and pid:
                    module_pieces.setdefault(mid, [])
                    if pid not in module_pieces[mid]:
                        module_pieces[mid].append(pid)
        except Exception:
            pass
    for module in motion_plan.get('modules', []):
        if module['id'] not in module_pieces:
            pieces = module.get('pieces') or [module['id']]
            module_pieces[module['id']] = list(pieces)

    def module_slots(module_id):
        return [p for p in module_pieces.get(module_id, [module_id]) if p in rest_masks]

    pairs = []
    for module in motion_plan.get('modules', []):
        child_id = module['id']
        parent_id = module.get('parent')
        if not parent_id or parent_id not in modules:
            continue
        child_slots = module_slots(child_id)
        parent_slots = module_slots(parent_id)
        if not child_slots or not parent_slots:
            pairs.append({'child': child_id, 'parent': parent_id,
                          'measurable': False, 'reason': 'missing prepared masks'})
            continue

        frame = next(iter(rest_masks.values()))
        child_rest = np.zeros(frame.shape, dtype=bool)
        for piece in child_slots:
            child_rest |= rest_masks[piece]
        parent_rest = np.zeros_like(child_rest)
        for piece in parent_slots:
            parent_rest |= rest_masks[piece]

        # Contact samples: child-side pixels adjacent to the parent.
        contact_child = child_rest & _dilate(parent_rest)
        if not np.any(contact_child):
            pairs.append({'child': child_id, 'parent': parent_id,
                          'measurable': False, 'exempt': True,
                          'reason': 'no shared boundary at rest'})
            continue
        ys, xs = np.nonzero(contact_child)
        count = len(xs)
        if count > _MAX_SAMPLES:
            stride = int(np.ceil(count / _MAX_SAMPLES))
            ys, xs = ys[::stride], xs[::stride]

        rest_parent_dist = _distance_to(parent_rest)[ys, xs]
        rest_baseline = float(rest_parent_dist.max()) if rest_parent_dist.size else 0.0

        frame_h, frame_w = renderer.height, renderer.width
        scale_y = frame_h / frame.shape[0]
        scale_x = frame_w / frame.shape[1]

        # Joint ROI: the rest contact bounding box widened by a fixed margin,
        # scaled into render-frame coordinates. A healthy joint keeps child
        # texels adjacent to the parent inside this box for the whole loop;
        # a tear opens a gap between them here. The metric needs no pixel
        # correspondence tracking, so rigid rotation around the pivot (which
        # sweeps contact pixels through large legal displacements) does not
        # register as a dislocation.
        margin = 48
        ry0 = int(max(0, ys.min() - margin) * scale_y)
        ry1 = int(min(frame_h, (ys.max() + margin) * scale_y))
        rx0 = int(max(0, xs.min() - margin) * scale_x)
        rx1 = int(min(frame_w, (xs.max() + margin) * scale_x))

        child_slot_set = frozenset(child_slots)
        parent_slot_set = frozenset(parent_slots)
        worst = 0.0
        worst_time = None
        measurable = False
        for t in times:
            key_c = (t, child_slot_set)
            key_p = (t, parent_slot_set)
            if key_c not in frame_cache:
                frame_cache[key_c] = renderer.frame(t, slot_names=set(child_slot_set))
            if key_p not in frame_cache:
                frame_cache[key_p] = renderer.frame(t, slot_names=set(parent_slot_set))
            child_frame = frame_cache[key_c]
            parent_frame = frame_cache[key_p]
            child_mask = child_frame[..., 3] >= 32
            parent_mask = parent_frame[..., 3] >= 32
            roi_child = child_mask[ry0:ry1, rx0:rx1]
            if not roi_child.any():
                # The child body left its own joint region entirely: that is
                # the strongest possible dislocation evidence, not a frame to
                # skip. Report the ROI margin itself as a lower bound.
                measurable = True
                sep = float(margin * max(scale_x, scale_y))
                if sep > worst:
                    worst = sep
                    worst_time = t
                continue
            measurable = True
            parent_dist_full = _distance_to(parent_mask)
            roi_dist = parent_dist_full[ry0:ry1, rx0:rx1]
            # minimum distance from any child texel inside the joint ROI to
            # the parent body: ~0-2px while glued, growing with a tear.
            sep = float(roi_dist[roi_child].min())
            if sep > worst:
                worst = sep
                worst_time = t

        margin = 64
        joint_roi = [
            int(max(0, xs.min() - margin) * scale_x), int(max(0, ys.min() - margin) * scale_y),
            int(min(frame.shape[1], xs.max() + margin) * scale_x),
            int(min(frame.shape[0], ys.max() + margin) * scale_y),
        ]
        row = {
            'child': child_id, 'parent': parent_id,
            'motion_type': module.get('motion_type'),
            'measurable': measurable,
            'samples': int(len(xs)),
            'rest_baseline_px': round(rest_baseline, 2),
            'max_separation_px': round(worst, 2),
            'worst_time': worst_time,
            'joint_roi': joint_roi,
        }
        row['hinge'] = _measure_hinge_pair(
            skeleton, hinge_frame, child_rest, parent_rest, module, modules,
            child_id, parent_id, times)
        pairs.append(row)
    return {'measured': any(p.get('measurable') for p in pairs), 'pairs': pairs}
