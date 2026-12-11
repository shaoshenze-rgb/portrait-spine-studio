"""Measure bound, visible attachment motion over the baked 100% idle loop."""

import hashlib
import math
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.contact_motion import WEAPON_ROLES
from src.gates.review_binding import resolve_evidence_path
from src.render.spine_runtime import Skeleton
from src.studio.module_contract import HEAD_ROLES


CONTRACTS = Path(__file__).resolve().parents[2] / 'docs' / 'contracts'
REFERENCE = CONTRACTS / 'torchlight-2d-motion-reference.json'
INVENTORY = CONTRACTS / 'motion-source-inventory.json'
ROLES = {
    'limbs': {'upper_arm', 'forearm', 'arm', 'hand', 'upper_leg', 'lower_leg', 'leg', 'foot', 'lower_body', 'fish_tail'},
    'soft': {'hair', 'cloth', 'cape', 'soft_accessory', 'tail', 'fin'},
    'weapon': WEAPON_ROLES,
    'effects': {'effect_group'},
}
LABELS = {'limbs': '四肢／鱼尾', 'soft': '头发／衣摆／飘带／披风', 'weapon': '武器／道具', 'effects': '特效'}
EPSILON = 1e-6


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _source_inventory(source_sha):
    return _read(INVENTORY)['sources'].get(source_sha, {})


def requires_motion_floor(batch_id, character):
    scope = _read(REFERENCE)['acceptance']['motion_floor']['scope']
    return (batch_id == scope['batch_id'] and str(character).isdigit()
            and scope['from_number'] <= int(character) <= scope['through_number'])


def motion_floor_batch_id():
    return _read(REFERENCE)['acceptance']['motion_floor']['scope']['batch_id']


def _category(role):
    return next((key for key, roles in ROLES.items() if role in roles), None)


def _round(value):
    return round(float(value), 4)


def measure_screen_track(anchor, proximal, tip, visible=None):
    """Use the same image-space rulers for optical flow and projected texture tracks."""
    anchor, proximal, tip = (np.asarray(track, dtype=float) for track in (anchor, proximal, tip))
    axis = tip - proximal
    valid = np.isfinite(np.column_stack((anchor, proximal, tip))).all(axis=1)
    valid &= np.linalg.norm(axis, axis=1) > EPSILON
    if visible is not None:
        valid &= np.asarray(visible, dtype=bool)
    if not valid[0] or np.count_nonzero(valid) < 2:
        return None
    shifted = (tip - anchor) - (tip[0] - anchor[0])
    direction = axis[valid]
    angles = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
    return {
        'angle_peak_to_peak_deg': float(np.rad2deg(np.ptp(angles))),
        'tip_peak_from_rest_px': float(np.linalg.norm(shifted[valid], axis=1).max()),
        'absolute_tip_peak_px': float(np.linalg.norm(tip[valid] - tip[0], axis=1).max()),
        'visible_samples': int(np.count_nonzero(valid)),
    }


def _support_kind(module, pose_type):
    if (module.get('generalRig') and pose_type == 'grounded' and module['role'] == 'lower_body'
            and not module.get('parent') and _is_static(module)):
        return 'planted_lower_body'
    if module['role'] == 'ground':
        return 'ground_or_contact_shadow'
    if module['role'] == 'foot' and _is_static(module):
        return 'planted_foot' if pose_type == 'grounded' else 'static_foot'
    return None


def _is_static(module):
    return module.get('motion') == 'static' or module.get('motionProfile') == 'static'


def _general_support_exemptions(rig_spec, modules):
    contract = rig_spec.get('moduleContract', {})
    if not contract.get('generalRig'):
        return False, False
    active = {row['id']: row for row in modules if row.get('pieces') and not _is_static(row)}
    integrated = False
    for contact in contract.get('contacts', []):
        if contact.get('type') != 'grip':
            continue
        parent = active.get(contact['a']['module'], {})
        weapon = active.get(contact['b']['module'], {})
        if (parent.get('role') in {'torso', 'body'} and weapon.get('role') == 'weapon'
                and weapon.get('parent') == parent['id'] and weapon.get('shape') == 'rigid'
                and weapon.get('motionProfile') in {'follow', 'sway'}):
            integrated = True
            break
    grounded = rig_spec.get('pose_type') == 'grounded' and any(
        row.get('pieces') and row.get('role') == 'lower_body'
        and row.get('parent') is None and _is_static(row)
        and any(child.get('parent') == row['id'] and child.get('role') in {'torso', 'body'}
                for child in active.values())
        for row in modules)
    return integrated, grounded


def motion_structure_issues(rig_spec, modules, inventory):
    by_role = {}
    for module in modules:
        if module.get('pieces'):
            by_role.setdefault((module['role'], module.get('side')), []).append(module)
    absent = inventory.get('required_parts', {})
    issues = []

    def check(part, present):
        entry = absent.get(part, {})
        exempt = entry.get('status') == 'not_applicable' and bool(entry.get('reason', '').strip())
        if not present and not exempt:
            issues.append({'code': 'required_motion_structure_missing', 'part': part})

    def active(role, side):
        return [row for row in by_role.get((role, side), []) if not _is_static(row)]

    integrated, grounded_support = _general_support_exemptions(rig_spec, modules)
    check('head', any(active(role, side) for role in HEAD_ROLES for side in (None, 'L', 'R')))
    fish_tail = any(row.get('role') == 'fish_tail' and row.get('category') == 'limbs'
                    for row in inventory.get('substitutions', []))
    for side in ('L', 'R'):
        arms = {row['id'] for row in active('upper_arm', side)}
        check('arm_' + side, integrated or any(row.get('parent') in arms for row in active('forearm', side)))
        if fish_tail or grounded_support:
            continue
        thighs = active('upper_leg', side)
        shins = active('lower_leg', side)
        if rig_spec.get('pose_type') == 'grounded':
            feet = {row.get('bone') for row in by_role.get(('foot', side), []) if _is_static(row) and row.get('parent') is None}
            chains = {(upper.get('bone'), lower.get('bone')) for upper in thighs for lower in shins
                      if lower.get('parent') == upper['id']}
            present = any(tuple(ik.get('bones', [])) in chains and ik.get('target') in feet
                          for ik in rig_spec.get('ik', []))
        else:
            present = rig_spec.get('pose_type') == 'airborne' and bool(active('leg', side) or thighs)
        check('leg_' + side, present)
    if fish_tail:
        check('fish_tail', any(active('fish_tail', side) for side in (None, 'L', 'R')))
    return issues


def _slot_points(skeleton, slot, alpha, pivot):
    world, uv, triangles, _attachment = skeleton.attachment_vertices(slot)
    rows, cols = np.nonzero(alpha >= 32)
    stride = max(1, rows.size // 128)
    targets = np.stack(((cols[::stride] + .5) / alpha.shape[1], (rows[::stride] + .5) / alpha.shape[0]), axis=1)
    samples = []
    for triangle in triangles:
        coords = uv[triangle]
        matrix = (coords[1:] - coords[0]).T
        if abs(np.linalg.det(matrix)) < EPSILON:
            continue
        weights = (targets - coords[0]) @ np.linalg.inv(matrix).T
        inside = np.flatnonzero((weights >= -EPSILON).all(axis=1) & (weights.sum(axis=1) <= 1 + EPSILON))
        for index in inside:
            pair = weights[index]
            barycentric = np.array([1 - pair.sum(), *pair])
            point = barycentric @ world[triangle]
            samples.append((slot, triangle, barycentric, float(np.linalg.norm(point - pivot))))
    return samples


def _opacity_at(points, world, uv, triangles, image):
    opacity = np.zeros(len(points))
    corners_by_triangle = world[triangles]
    lower = corners_by_triangle.min(axis=1)
    upper = corners_by_triangle.max(axis=1)
    overlaps = ((points[None, :] >= lower[:, None]) & (points[None, :] <= upper[:, None])).all(axis=2)
    for index in np.flatnonzero(overlaps.any(axis=1)):
        triangle, corners = triangles[index], corners_by_triangle[index]
        nearby = np.flatnonzero(overlaps[index])
        matrix = (corners[1:] - corners[0]).T
        if abs(np.linalg.det(matrix)) < EPSILON:
            continue
        weights = (points[nearby] - corners[0]) @ np.linalg.inv(matrix).T
        inside = (weights >= -EPSILON).all(axis=1) & (weights.sum(axis=1) <= 1 + EPSILON)
        indices, weights = nearby[inside], weights[inside]
        uv_corners = uv[triangle]
        coords = uv_corners[0] + weights @ (uv_corners[1:] - uv_corners[0])
        pixels = (coords * image.shape[::-1]).astype(int).clip(0, np.array(image.shape[::-1]) - 1)
        opacity[indices] = image[pixels[:, 1], pixels[:, 0]] / 255
    return opacity


def _visibility(tips, vertices, depths, depth, textures, canvas, origin):
    xy = np.column_stack((tips[:, 0] + origin[0], origin[1] - tips[:, 1]))
    visible = ((xy >= 0) & (xy < canvas)).all(axis=1).astype(float)
    for name, (world, uv, triangles) in vertices.items():
        behind = np.flatnonzero((depths < depth[name]) & (visible >= .125))
        if behind.size:
            visible[behind] *= 1 - _opacity_at(tips[behind], world, uv, triangles, textures[name])
    return visible


def _piece_island_masks(piece, image_dir):
    """Connected opaque islands of one part's texture in canvas coordinates.

    Uses the same >=120 alpha rule and connectivity as the cleanup-time
    separated_soft_islands probe so coherence bookkeeping covers exactly the
    islands that probe reports."""
    try:
        import cv2
    except ImportError:
        return []
    with Image.open(image_dir / piece['image']) as image:
        alpha = np.asarray(image.convert('RGBA'))[..., 3]
    x, y, w, h = piece['bbox']
    mask = alpha[:max(0, min(h, alpha.shape[0])), :max(0, min(w, alpha.shape[1]))] >= 120
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    islands = []
    for island in range(1, count):
        rows, cols = np.nonzero(labels == island)
        if len(rows) < 300:
            continue
        points = np.stack([cols + x + .5, rows + y + .5], axis=1)
        islands.append({'area': int(len(rows)), 'points': points,
                        'bbox': (int(cols.min() + x), int(rows.min() + y),
                                 int(cols.max() + x + 1), int(rows.max() + y + 1))})
    islands.sort(key=lambda item: -item['area'])
    return islands



def _kd_nearest_deterministic(tree, points, k=8):
    """Nearest-neighbour query with array-order tie-breaking.

    cKDTree returns any equidistant leaf for exact ties, while the quadratic
    broadcast this replaces used argmin — i.e. the lowest array index. Island
    pixels are half-open integer lattice points, so exact distance ties are
    routine (every vertex centred between two pixels). To keep the pairing
    bit-compatible with the broadcast version, query a small neighbourhood
    and among candidates tied at the best distance pick the lowest index."""
    count = len(tree.data)
    k = min(k, count)
    if k <= 1:
        dist, idx = tree.query(points, k=1)
        return np.atleast_1d(dist), np.atleast_1d(idx)
    dist, idx = tree.query(points, k=k)
    best = dist[:, 0].copy()
    pick = idx[:, 0].copy()
    for row in range(len(points)):
        tied = dist[row] <= best[row] + 1e-12
        pick[row] = idx[row][tied].min()
    return best, pick


def measure_island_coherence(skeleton, parts_dir, modules, active_slots, duration, canvas, origin, parts):
    """Measure whether separated islands of one cloth part move as one cloth.

    Rationale: the geometry probe (separated_soft_islands) cannot tell cloth
    that continues behind an occluder from accidentally shredded material,
    and a static count proves nothing about the binding. What physically
    makes islands the same cloth is coherent motion where they meet: vertices
    on opposite rims of the occlusion gap must track each other through the
    idle loop, and no sizeable island may freeze while the main body moves.
    This samples rest-position mesh vertices per island, replays the baked
    loop, and reports per-island centroid amplitudes plus the worst rim-pair
    displacement divergence normalized by the pair's own amplitude. The gate
    consumes only these measured quantities, never the binding metadata."""
    slot_by_piece = {}
    for slot in skeleton.slots:
        slot_by_piece[slot['name']] = slot
    pieces_by_name = {item['name']: item for item in parts.get('parts', [])}
    by_piece = {}
    for module in modules:
        if _category(module['role']) != 'soft':
            continue
        for piece in module.get('pieces', []):
            if piece in by_piece or piece not in active_slots or piece not in pieces_by_name:
                continue
            islands = _piece_island_masks(pieces_by_name[piece], parts_dir)
            if len(islands) < 2:
                continue
            by_piece[piece] = islands
    if not by_piece:
        return {}
    times = np.linspace(0, duration, max(2, round(duration * 30) + 1))
    canvas = np.asarray(canvas, dtype=float)
    report = {}
    for piece, islands in by_piece.items():
        slot = slot_by_piece.get(piece)
        if slot is None:
            continue
        skeleton.apply('idle', 0.0, gain=1)
        world0, uv0, _tris, _att = skeleton.attachment_vertices(slot)
        xy0 = np.column_stack((world0[:, 0] + origin[0], origin[1] - world0[:, 1]))
        main = islands[0]
        from scipy.spatial import cKDTree
        selected = []
        for island in islands:
            # cKDTree nearest-neighbour: identical membership to the quadratic
            # broadcast (dist <= 1.5 hit test, ties broken by array order) but
            # linear in memory — a 200k-pixel island against 3k mesh vertices
            # used to allocate ~10GB of broadcast temporaries and kill the
            # preview on real 4K cloth pieces.
            tree = cKDTree(island['points'])
            nearest, _nearest_idx = _kd_nearest_deterministic(tree, xy0)
            vertex_hit = (nearest <= 1.5)
            members = np.flatnonzero(vertex_hit)
            if len(members) == 0:
                # Sparse mesh: fall back to nearest vertex per island centroid.
                centroid = island['points'].mean(axis=0)
                members = np.array([int(np.argmin(np.linalg.norm(xy0 - centroid, axis=1)))])
            selected.append(members)
        rim_pairs = []
        main_members = selected[0]
        # Rim pairing is only meaningful across NARROW occlusion gaps, where
        # rest positions of continuing cloth nearly touch. Across wide gaps
        # the geometrically closest vertex is usually a different part of the
        # cloth (a far tip rather than the continuation), which fabricates
        # divergence that has nothing to do with binding coherence; such
        # islands rely on the amplitude test alone.
        rim_reach = max(24.0, 0.012 * float(max(canvas[0], canvas[1])))
        main_tree = cKDTree(xy0[main_members]) if len(main_members) else None
        for index in range(1, len(islands)):
            minor_members = selected[index]
            if main_tree is None or len(minor_members) == 0:
                rim_pairs.append([])
                continue
            nearest_dist, partner_idx = _kd_nearest_deterministic(main_tree, xy0[minor_members])
            order = np.argsort(nearest_dist)[:4]
            pairs = []
            for pick in order:
                if nearest_dist[pick] > rim_reach:
                    continue
                pairs.append((int(minor_members[pick]), int(main_members[partner_idx[pick]])))
            rim_pairs.append(pairs)
        tracks = np.zeros((len(times), len(islands), 2))
        max_pairs = max((len(pairs) for pairs in rim_pairs), default=0)
        pair_tracks = np.zeros((len(times), len(islands) - 1, max(max_pairs, 1), 2, 2))
        pair_counts = [len(pairs) for pairs in rim_pairs]
        for ti, time in enumerate(times):
            skeleton.apply('idle', float(time), gain=1)
            world, _uv, _tris, _att = skeleton.attachment_vertices(slot)
            xy = np.column_stack((world[:, 0] + origin[0], origin[1] - world[:, 1]))
            for ii, members in enumerate(selected):
                tracks[ti, ii] = xy[members].mean(axis=0)
            for pi, pairs in enumerate(rim_pairs):
                for qi, (va, vb) in enumerate(pairs):
                    pair_tracks[ti, pi, qi, 0] = xy[va]
                    pair_tracks[ti, pi, qi, 1] = xy[vb]
        disp = tracks - tracks[0]
        amplitudes = np.linalg.norm(disp, axis=2).max(axis=0)
        pair_rows = []
        # Wide-gap coherence: rim pairing is meaningless across a wide gap, so
        # the vertices cannot be compared pairwise. What can still be measured
        # objectively is whether the island centroids move in phase as one
        # cloth: encode each centroid's per-frame displacement as a complex
        # number and take the cosine over the whole period (dot of the motion
        # vectors over time). 1.0 = same direction at every frame, 0 =
        # uncorrelated jitter, negative = counter-phase — which no continuous
        # cloth ever does across an occlusion.
        phase_rows = []
        z_main = disp[:, 0, 0] + 1j * disp[:, 0, 1]
        for index in range(1, len(islands)):
            z_minor = disp[:, index, 0] + 1j * disp[:, index, 1]
            norm = float(np.linalg.norm(z_main) * np.linalg.norm(z_minor))
            coherence = float(np.real(np.vdot(z_main, z_minor)) / norm) if norm > 1e-9 else None
            phase_rows.append({'island': index, 'phase_coherence': None if coherence is None else round(coherence, 3)})
        for pi in range(len(islands) - 1):
            if not pair_counts[pi]:
                pair_rows.append({'island': pi + 1, 'rim_divergence_px': None,
                                  'rim_amplitude_px': None, 'unmeasurable': 'wide_gap',
                                  'phase_coherence': phase_rows[pi]['phase_coherence']})
                continue
            worst = 0.0
            self_amp = 0.0
            for qi in range(pair_counts[pi]):
                a = pair_tracks[:, pi, qi, 0]
                b = pair_tracks[:, pi, qi, 1]
                da = a - a[0]
                db = b - b[0]
                div = np.linalg.norm(da - db, axis=1).max()
                amp = max(np.linalg.norm(da, axis=1).max(), np.linalg.norm(db, axis=1).max())
                worst = max(worst, float(div))
                self_amp = max(self_amp, float(amp))
            pair_rows.append({'island': pi + 1, 'rim_divergence_px': round(worst, 2),
                              'rim_amplitude_px': round(self_amp, 2)})
        report[piece] = {
            'islands': [{'area': islands[i]['area'], 'bbox': list(islands[i]['bbox']),
                         'amplitude_px': round(float(amplitudes[i]), 2)} for i in range(len(islands))],
            'rim_pairs': pair_rows,
        }
    skeleton.apply('idle', 0.0, gain=1)
    return report


ISLAND_PHASE_COHERENCE_MIN = 0.2


def island_main_amp(entry):
    islands = entry.get('islands') or []
    return islands[0]['amplitude_px'] if islands else 0.0


def island_coherence_failures(report, body_height):
    """Objective coherence verdicts from measured island motion.

    Two independent failure shapes, both measured on rendered frames rather
    than self-certified by the binding:
    - frozen island: a sizeable island stays put (amplitude below the noise
      floor) while another island of the same cloth moves — the historical
      Euclidean-projection misbinding, checked in both directions;
    - rim divergence: vertices across the occlusion gap track each other
      worse than 40% of their own motion amplitude plus a small absolute
      tolerance — cloth that does not move as one piece where it is continuous.
    Tiny fragments below the separated_soft_islands area floor never reach
    this measurement and stay out of the verdict entirely."""
    noise = max(2.0, 0.0008 * float(body_height or 0))
    failures = []
    for piece, entry in sorted((report or {}).items()):
        islands = entry['islands']
        if len(islands) < 2:
            continue
        amps = [island['amplitude_px'] for island in islands]
        # Symmetric: any island that moves significantly while a sibling of
        # the same cloth stays below noise means the two are not one piece —
        # regardless of which one is the largest. Judging only main→minor
        # misses the inverse case (main frozen, minor animate).
        moving = [i for i, amp in enumerate(amps) if amp >= noise * 2]
        frozen = [i for i, amp in enumerate(amps) if amp < noise]
        if moving and frozen:
            anchor = max(range(len(amps)), key=lambda i: amps[i])
            for index in frozen:
                failures.append({'piece': piece, 'island': index, 'code': 'frozen_island',
                                 'island_amplitude_px': amps[index],
                                 'main_amplitude_px': amps[anchor]})
        for row in entry['rim_pairs']:
            amp = row['rim_amplitude_px']
            if amp is None or amp < noise:
                continue
            tolerance = 0.4 * amp + max(2.0, 0.0005 * float(body_height or 0))
            if row['rim_divergence_px'] > tolerance:
                failures.append({'piece': piece, 'island': row['island'], 'code': 'rim_divergence',
                                 'divergence_px': row['rim_divergence_px'],
                                 'amplitude_px': amp, 'tolerance_px': round(tolerance, 2)})
    return failures


def island_phase_advisories(report, body_height):
    """Non-blocking phase-incoherence observations for human review.

    Wide-gap phase coherence only has three real-portrait samples behind its
    threshold; long-cloth travelling waves can legitimately lag beyond the
    margin those samples imply, so a low value must not hard-fail the motion
    floor. It is still suspicious enough to list verbatim for the double
    human review every wide-gap island already receives."""
    noise = max(2.0, 0.0008 * float(body_height or 0))
    advisories = []
    for piece, entry in sorted((report or {}).items()):
        islands = entry['islands']
        if len(islands) < 2:
            continue
        for row in entry['rim_pairs']:
            coherence = row.get('phase_coherence')
            if (coherence is not None and coherence < ISLAND_PHASE_COHERENCE_MIN
                    and island_main_amp(entry) >= noise * 2
                    and islands[row['island']]['amplitude_px'] >= noise):
                advisories.append({'piece': piece, 'island': row['island'], 'code': 'phase_incoherent',
                                   'phase_coherence': coherence,
                                   'threshold': ISLAND_PHASE_COHERENCE_MIN})
    return advisories


def _trace_modules(skeleton, image_dir, modules, active_slots, duration, canvas, origin, pose_type):
    slots = {slot['name']: slot for slot in skeleton.slots if slot['name'] in active_slots}
    depth = {name: index for index, name in enumerate(slots)}
    textures = {}
    for name, slot in slots.items():
        with Image.open(image_dir / (slot['attachment'] + '.png')) as texture:
            textures[name] = np.array(texture.convert('RGBA'))[..., 3]
    skeleton.apply('idle', 0, gain=1)
    torso = next((module for role in ('torso', 'body', 'pelvis') for module in modules if module['role'] == role), None)
    if not torso or torso['bone'] not in skeleton.by_name:
        return {}
    anchor = skeleton.by_name[torso['bone']]
    rest_vertices = {name: skeleton.attachment_vertices(slot)[:3] for name, slot in slots.items()}
    anchor_candidates = [point for name in torso['pieces'] if name in slots
                         for point in _slot_points(skeleton, slots[name], textures[name], anchor.matrix()[:, 2])]
    if not anchor_candidates:
        return {}
    anchor_points = np.array([weights @ rest_vertices[slot['name']][0][triangle]
                              for slot, triangle, weights, _ in anchor_candidates])
    anchor_depths = np.array([depth[slot['name']] for slot, *_ in anchor_candidates])
    anchor_visibility = _visibility(anchor_points, rest_vertices, anchor_depths, depth, textures, canvas, origin)
    visible_anchors = [point for point, opacity in zip(anchor_candidates, anchor_visibility) if opacity >= .125]
    if not visible_anchors:
        return {}
    anchor_slot, anchor_triangle, anchor_weights, _ = min(visible_anchors, key=lambda point: point[3])
    picked = []
    for module in modules:
        bone = skeleton.by_name.get(module.get('bone'))
        if not bone or not (_category(module['role']) or module.get('generalRig')) or _support_kind(module, pose_type):
            continue
        pivot = bone.matrix()[:, 2]
        candidates = [point for name in module['pieces'] if name in slots
                      for point in _slot_points(skeleton, slots[name], textures[name], pivot)]
        if candidates:
            positions = np.array([weights @ rest_vertices[slot['name']][0][triangle]
                                  for slot, triangle, weights, _ in candidates])
            setup_depths = np.array([depth[slot['name']] for slot, *_ in candidates])
            setup_visibility = _visibility(positions, rest_vertices, setup_depths, depth, textures, canvas, origin)
            candidates = [point for point, opacity in zip(candidates, setup_visibility) if opacity >= .125]
        candidates.sort(key=lambda point: point[3], reverse=True)
        if candidates:
            indices = np.unique(np.linspace(0, len(candidates) - 1, min(8, len(candidates))).astype(int))
            for index in indices:
                slot, triangle, weights, radius = candidates[index]
                inner = [point for point in candidates if point[0] is slot and point[3] <= radius * .85]
                if inner:
                    _, base_triangle, base_weights, _ = inner[-1]
                    picked.append((module['id'], slot, triangle, weights, base_triangle, base_weights))
    if not picked:
        return {}
    series = [[] for _ in picked]
    depths = np.array([depth[slot['name']] for _, slot, *_ in picked])
    for time in np.linspace(0, duration, max(2, round(duration * 60) + 1)):
        skeleton.apply('idle', float(time), gain=1)
        matrix = anchor.matrix()
        vertices = {name: skeleton.attachment_vertices(slot)[:3] for name, slot in slots.items()}
        tips = np.array([weights @ vertices[slot['name']][0][triangle] for _, slot, triangle, weights, _, _ in picked])
        bases = np.array([weights @ vertices[slot['name']][0][triangle] for _, slot, _, _, triangle, weights in picked])
        torso_point = anchor_weights @ vertices[anchor_slot['name']][0][anchor_triangle]
        visibility = _visibility(np.vstack((tips, bases, torso_point)), vertices,
                                 np.append(np.tile(depths, 2), depth[anchor_slot['name']]), depth, textures, canvas, origin)
        visible = np.minimum(np.minimum(*np.split(visibility[:-1], 2)), visibility[-1])
        local = np.linalg.solve(matrix[:, :2], (tips - matrix[:, 2]).T).T
        for index in range(len(picked)):
            series[index].append((*torso_point, *bases[index], *tips[index], *local[index], visible[index]))
    measured = {}
    for (module_id, *_), samples in zip(picked, series):
        track = np.array(samples)
        visible = track[:, 8] >= .125
        entry = measure_screen_track(track[:, :2], track[:, 2:4], track[:, 4:6], visible)
        if entry is None:
            continue
        entry['relative_to_torso_px'] = float(np.linalg.norm(track[visible, 6:8] - track[0, 6:8], axis=1).max())
        measured.setdefault(module_id, []).append(entry)
    return measured


# Reference cloth length the website floors were measured on, as a fraction
# of body height. The source-of-truth numbers themselves pin it without any
# tuned constant: the soft category takes BOTH its floors from the same
# reference cloth (carino.hair — angle_floor_tracks and
# displacement_floor_tracks in torchlight-2d-motion-reference.json), a
# 0.483%-of-height tip displacement floor paired with a 1.9° direction floor.
# For one cloth those two numbers are the same physical lever, so the
# reference cloth's lever length is 0.483% / tan(1.9°) = 14.56% of body
# height. Because the floors are proportional to that lever, a cloth whose
# chain length is L times the reference can only be asked for the same
# fraction of both numbers — this is the entire derivation, no fitted 800px.
SOFT_REFERENCE_LEVER_HEIGHT_RATIO = 0.00483 / math.tan(math.radians(1.9))
SOFT_REFERENCE_CHAIN_HEIGHT_RATIO = SOFT_REFERENCE_LEVER_HEIGHT_RATIO
SOFT_CHAIN_SCALE_CAP = 1.0


def cloth_chain_scale(chain_length_px, body_height):
    """Reference-length ratio for a cloth chain; 1.0 for long cloth, less for short.

    Short cloth cannot displace its tip as far as long cloth at equal joint
    rotation, so the reference displacement/angle floors scale down with the
    chain-length ratio. Cloth at or beyond the reference length keeps the
    original floors exactly (cap at 1)."""
    if not chain_length_px or not body_height:
        return SOFT_CHAIN_SCALE_CAP
    ratio = chain_length_px / (SOFT_REFERENCE_CHAIN_HEIGHT_RATIO * body_height)
    return min(SOFT_CHAIN_SCALE_CAP, float(ratio))


def evaluate_motion_floor(modules, measurements, body_height, policy, inventory, exposure_proof=None, *, pose_type=None, anchored_grip=False, bake_gain=1.):
    """Evaluate metrics and source-bound applicability independently of the renderer."""
    diagnostics = {'status': 'pass', 'sample_gain': 1.0, 'sample_hz': 60, 'body_height_px': body_height,
                   'categories': {}, 'modules': [], 'issues': []}
    issues = diagnostics['issues']
    if any(row.get('generalRig') for row in modules) and bake_gain < policy['healthy_scale_min']:
        issues.append({'code': 'bake_gain_below_floor', 'gain': bake_gain})
    by_class = {key: [] for key in ROLES}
    piece_classes = {}
    for module in modules:
        category = _category(module['role'])
        if category and not _support_kind(module, pose_type):
            for piece in module.get('pieces', []):
                piece_classes.setdefault(piece, set()).add(category)
    conflicts = {piece: classes for piece, classes in piece_classes.items() if len(classes) > 1}
    for piece, classes in sorted(conflicts.items()):
        issues.append({'code': 'duplicate_category_credit', 'piece': piece, 'categories': sorted(classes)})
    tuned = []
    for module in modules:
        if _category(module['role']) == 'soft':
            module['cloth_chain_scale'] = cloth_chain_scale(module.get('chain_length_px'), body_height)
    for module in modules:
        module_id = module['id']
        effective = module['effective_scale']
        support = _support_kind(module, pose_type)
        level = _category(module['role']) if not support else None
        static = _is_static(module)
        healthy = not support and not static and module.get('motionProfile') != 'follow'
        if healthy and not module.get('generalRig') and effective < 1 - EPSILON:
            tuned.append(module_id)
            low, high = policy['single_joint_tweak']
            if effective < policy['healthy_scale_min'] - EPSILON:
                issues.append({'code': 'scale_below_floor', 'module': module_id})
            elif not (low - EPSILON <= effective <= high + EPSILON and exposure_proof == module_id):
                issues.append({'code': 'unsubstantiated_scale_reduction', 'module': module_id})
        metric = measurements.get(module_id)
        row = {'id': module_id, 'role': module['role'], 'category': level, 'motion_scale': _round(effective), 'healthy': healthy,
               'support': support,
               'angle_peak_to_peak_deg': None, 'tip_peak_from_rest_px': None,
               'tip_peak_from_rest_height_pct': None, 'moving': False, 'meets_reference': False}
        if module.get('chain_length_px'):
            row['chain_length_px'] = _round(module['chain_length_px'])
        if 'cloth_chain_scale' in module:
            row['cloth_chain_scale'] = _round(module['cloth_chain_scale'])
        if metric and (level or module.get('generalRig')):
            tracks = metric if isinstance(metric, list) else [metric]
            floor = policy['categories'].get(level)
            general = module.get('generalRig')
            def moving(track):
                if general and level == 'effects':
                    return not static and (track['absolute_tip_peak_px'] >= 1.0 or module.get('rgb_pulse', False))
                if general and (level is None or module.get('motionProfile') == 'follow'):
                    return not static and track['absolute_tip_peak_px'] >= 1.0
                return not static and track['relative_to_torso_px'] > EPSILON and track['absolute_tip_peak_px'] > EPSILON

            chain_scale = module.get('cloth_chain_scale', 1.0) if level == 'soft' else 1.0
            floor_angle = floor['angle_peak_to_peak_deg'] * chain_scale if floor and floor['angle_peak_to_peak_deg'] is not None else None
            floor_tip_pct = floor['tip_peak_from_rest_height_pct'] * chain_scale if floor and floor['tip_peak_from_rest_height_pct'] is not None else None

            def qualifies(track):
                if floor is None:
                    if not general:
                        return moving(track) and effective >= policy['healthy_scale_min']
                    if module['role'] in HEAD_ROLES:
                        return (moving(track) and track['angle_peak_to_peak_deg'] >= 2.5
                                and track['absolute_tip_peak_px'] * 100 / body_height >= .1)
                    return moving(track) and track['absolute_tip_peak_px'] * 100 / body_height >= .05
                if general and module.get('integrated_sway'):
                    return (moving(track) and track['angle_peak_to_peak_deg'] >= 1.
                            and track['tip_peak_from_rest_px'] * 100 / body_height
                            >= floor_tip_pct)
                return not conflicts.keys() & set(module.get('pieces', [])) and moving(track) and (effective >= floor['minimum_motion_scale'] if level == 'effects' else
                    track['angle_peak_to_peak_deg'] >= floor_angle and
                    track['tip_peak_from_rest_px'] * 100 / body_height >= floor_tip_pct)

            best = max(tracks, key=lambda track: (qualifies(track), moving(track), track['tip_peak_from_rest_px']))
            shift = best['tip_peak_from_rest_px']
            row.update(angle_peak_to_peak_deg=_round(best['angle_peak_to_peak_deg']), tip_peak_from_rest_px=_round(shift),
                       tip_peak_from_rest_height_pct=_round(shift * 100 / body_height), moving=moving(best),
                       meets_reference=qualifies(best), visible_samples=best.get('visible_samples'))
        if module.get('generalRig') and not support and not row['meets_reference']:
            issues.append({'code': 'active_module_below_floor', 'module': module_id})
        diagnostics['modules'].append(row)
        if level:
            by_class[level].append(row)
    if len(tuned) > 1:
        issues.append({'code': 'multiple_reduced_modules', 'modules': tuned})
    for key, rows in by_class.items():
        floor = policy['categories'][key]
        declaration = inventory.get('categories', {}).get(key, {})
        absent = declaration.get('status') == 'not_applicable' and bool(declaration.get('reason', '').strip())
        # 武器存在声明独立于「不适用」声明判定：两者并存本身就是矛盾冲突，
        # 不能让 not_applicable 声明吞掉 part_classes 里的武器归类。
        declared_present = (declaration.get('status') not in (None, '', 'not_applicable')
                            or any(cls in ROLES.get(key, set())
                                   for cls in (inventory.get('part_classes') or {}).values()))
        necessary = floor['min_moving_modules']
        passing = sum(row['meets_reference'] for row in rows)
        row = {'label': LABELS[key], 'status': 'pass', 'moving_modules': sum(item['moving'] for item in rows),
               'qualified_modules': passing, 'minimum_moving_modules': necessary, 'modules': [item['id'] for item in rows],
               'angle_floor_deg': floor['angle_peak_to_peak_deg'], 'displacement_floor_height_pct': floor['tip_peak_from_rest_height_pct']}
        scales = [item['cloth_chain_scale'] for item in rows if 'cloth_chain_scale' in item]
        if scales:
            row['cloth_chain_scale_min'] = min(scales)
        if key == 'limbs' and not rows and anchored_grip:
            row.update(status='not_applicable', reason='双手与武器共用握持组，站地固定下盘按支撑验收')
        elif key == 'limbs' and not rows and all(
                inventory.get('required_parts', {}).get(part, {}).get('status') == 'not_applicable'
                and inventory['required_parts'][part].get('reason', '').strip()
                for part in ('arm_L', 'arm_R')):
            row.update(status='not_applicable',
                       reason='原画双臂为不可解剖拆分的融合护臂（已登记不适用），腿部为静态支撑，四肢类不存在任何可测动作部件')
        elif key == 'weapon' and not rows and declared_present:
            # 任何武器/道具存在声明都优先于缺模块反推：part_classes 归入武器类的
            # 部件存在、或 categories.weapon 有非 not_applicable 的显式状态，却
            # 没有任何可测模块，是缺漏或声明冲突，不是豁免。它与 not_applicable
            # 声明并存时同样是冲突——声明互相矛盾不能当作不适用依据。
            row.update(status='fail', reason='库存声明存在武器/道具类部件，但没有任何可测模块')
            issues.append({'code': 'applicability_conflict', 'category': key})
        elif absent and not rows:
            row.update(status='not_applicable', reason=declaration['reason'])
        elif absent or passing < necessary:
            row.update(status='fail', reason='原图不适用声明与现有部件冲突' if absent else '没有足够的可测达标模块')
            issues.append({'code': 'applicability_conflict' if absent else 'category_below_floor', 'category': key})
        diagnostics['categories'][key] = row
    diagnostics['substitutions'] = []
    for item in inventory.get('substitutions', []):
        key = item['category']
        qualified = any(row['role'] == item['role'] and row['id'] == item['module_id'] and row['meets_reference'] for row in by_class[key])
        diagnostics['substitutions'].append(dict(item, status='pass' if qualified else 'fail'))
        if not qualified:
            diagnostics['categories'][key].update(status='fail', reason='原画替代部位未达参考底线')
            issues.append({'code': 'substitute_below_floor', 'category': key, 'part': item['part']})
    if issues:
        diagnostics['status'] = 'fail'
    return diagnostics


def motion_binding(rig_spec, parts, source_sha):
    modules = [{k: v for k, v in item.items() if k not in ('visibleMasks', 'motion_scale')}
               for item in rig_spec['moduleContract']['modules']]
    layers = [{k: item.get(k) for k in ('name', 'enabled', 'moduleId', 'drawOrder', 'bbox', 'imageSHA256')}
              | {'image_sha': (item.get('canvasLayer') or {}).get('sha256')} for item in parts['parts']]
    payload = {'source': source_sha, 'materials': layers, 'modules': modules,
               **{key: rig_spec.get(key) for key in ('bones', 'ik', 'skin', 'chains', 'duration', 'pose_type', 'body_height_px', 'origin', 'key_step')}}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _bound_bytes(path, digest, root, *, base=None):
    data = resolve_evidence_path(path, root=root, base=base).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('motion evidence digest mismatch')
    return data


def _same_patched_pixels(layer, patch_bytes, bbox, root, *, part=None, parts_root=None):
    data = _bound_bytes(layer['image'], layer['sha256'], root)
    left, top, right, bottom = bbox
    with Image.open(io.BytesIO(data)) as current, Image.open(io.BytesIO(patch_bytes)) as patched:
        if current.size != patched.size or not (0 <= left < right <= current.width and 0 <= top < bottom <= current.height):
            return False
        if current.crop(bbox).convert('RGBA').tobytes() != patched.crop(bbox).convert('RGBA').tobytes():
            return False
        if part is None:
            return True
        crop_x, crop_y, width, height = part['bbox']
        crop = (crop_x, crop_y, crop_x + width, crop_y + height)
        if not (0 <= crop_x <= left < right <= crop[2] <= current.width
                and 0 <= crop_y <= top < bottom <= crop[3] <= current.height):
            return False
        compiled = _bound_bytes(part['image'], part['imageSHA256'], root, base=parts_root)
        with Image.open(io.BytesIO(compiled)) as texture:
            return texture.size == (width, height) and texture.convert('RGBA').tobytes() == current.crop(crop).convert('RGBA').tobytes()


def _verify_exposure_proof(plan, modules, parts, source_sha, binding, preset, evidence_root, *, parts_root=None):
    record = plan.get('motion_tuning_evidence')
    if not isinstance(record, dict) or not source_sha or evidence_root is None or parts_root is None:
        return None
    try:
        root = Path(evidence_root).resolve()
        path = resolve_evidence_path(record['diagnostics'], root=root)
        report = json.loads(_bound_bytes(path, record['diagnostics_sha256'], root))
        backing = json.loads(_bound_bytes(record['backing_report'], record['backing_report_sha256'], root))
        stats = backing['stats']
        if (backing.get('ok') is not True or backing.get('source_sha256') != source_sha
                or stats['backing_diagnosis'] != 'usable_backing'
                or stats['patched_px'] <= 0 or stats['max_outside_diff'] != 0):
            return None
        patch_left, patch_top, patch_right, patch_bottom = stats['patched_bbox']
        patch_bytes = _bound_bytes(backing['out'], backing['out_sha256'], root)
        _bound_bytes(backing['check_image'], backing['check_image_sha256'], root)
        stress = report['exposure_stress']
        basis = report['motion_floor']
        hashes = report['motion_evidence_sha256']
        build = json.loads(_bound_bytes(path.parent / 'rig/rig-build-report.json', hashes['build'], root))
        prior_plan = json.loads(_bound_bytes(path.parent / 'motion-plan.json', hashes['plan'], root))
        prior_spec = json.loads(_bound_bytes(path.parent / 'rig-spec/rig-spec.json', hashes['spec'], root))
        prior_parts = json.loads(_bound_bytes(root / report['parts_dir'] / 'parts.json', hashes['parts'], root))
        _bound_bytes(path.parent / 'stress-150-frame.jpg', hashes['stress_150'], root)
        _bound_bytes(path.parent / 'seam-worst-crops.jpg', hashes['seam'], root)
        if (report.get('source_sha256') != source_sha or basis['binding_sha256'] != binding
                or motion_binding(prior_spec, prior_parts, source_sha) != binding or build['preset'] != preset
                or build['gain'] != 1 or prior_plan.get('motion_tuning_evidence')
                or any(item['motion_scale'] < 1 for item in basis['modules'] if item['healthy'])
                or stress['threshold_px'] <= 0):
            return None
        affected = set(next(item['pieces'] for item in modules if item['id'] == record['module_id']))
        patched = {
            item['name'] for item in parts['parts']
            if item.get('enabled', True) and item.get('canvasLayer')
            and _same_patched_pixels(item['canvasLayer'], patch_bytes, stats['patched_bbox'], root, part=item, parts_root=parts_root)
        }
        for frame in stress['levels']['1.5x']['frames']:
            for region in frame['regions']:
                left, top, right, bottom = region['bbox']
                same_gap = max(left, patch_left) < min(right, patch_right) and max(top, patch_top) < min(bottom, patch_bottom)
                if same_gap and region['area_px'] > stress['threshold_px'] and affected.intersection(region['layers']) and patched.intersection(region['layers']):
                    return record['module_id']
    except (OSError, TypeError, ValueError, KeyError, StopIteration):
        return None
    return None


def inspect_motion_floor(skeleton_path, rig_spec, parts, plan, *, evidence_root=None, parts_root=None):
    from src.gates.contact_motion import inspect_contact_motion
    policy = _read(REFERENCE)['acceptance']['motion_floor']
    modules = rig_spec.get('moduleContract', {}).get('modules') or []
    ratios = rig_spec.get('canvas_motion_ratios', {})
    skeleton_path = Path(skeleton_path)
    build = _read(skeleton_path.parent / 'rig-build-report.json')
    from src.pipeline.module_rig import integrated_sway_weapons
    contract = rig_spec.get('moduleContract', {})
    general = bool(contract.get('generalRig'))
    sway = integrated_sway_weapons(contract)
    modules = [dict(module, generalRig=general, integrated_sway=module['id'] in sway, effective_scale=build['gain'] * module.get('motion_scale', 1.) * ratios.get(module['id'], 1.))
               for module in modules]
    # Cloth drive chains carry their own length: a physically short cloth
    # cannot displace its tip as far as a long one at equal joint rotation,
    # so the reference floors scale by chain length (see evaluate_motion_floor).
    for module in modules:
        chain = (rig_spec.get('chains') or {}).get('bend_' + module['id']) or {}
        pts = chain.get('pts') or []
        if len(pts) >= 2:
            seg = np.diff(np.asarray(pts, dtype=float), axis=0)
            module['chain_length_px'] = float(np.linalg.norm(seg, axis=1).sum())
    source = Path(parts['originalSource'])
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    with Image.open(source) as image:
        alpha = np.asarray(image.convert('RGBA'))[..., 3]
    occupied = np.flatnonzero((alpha >= 128).sum(axis=1) >= 3)
    height = int(occupied[-1] - occupied[0] + 1) if len(occupied) else 0
    if height <= 0 or not modules:
        return {'status': 'fail', 'categories': {}, 'issues': [{'code': 'missing_motion_evidence'}]}
    skeleton = Skeleton(skeleton_path)
    images = skeleton_path.parent / skeleton.json['skeleton'].get('images', './images/')
    active = {part['name'] for part in parts['parts'] if part.get('enabled', True)}
    pose_type = rig_spec.get('pose_type')
    metrics = _trace_modules(skeleton, images, modules, active, float(rig_spec['duration']), build['canvas'], build['origin'], pose_type)
    if general:
        slots = skeleton.json['animations']['idle'].get('slots', {})
        for module in modules:
            if module['role'] == 'effect_group':
                pulse = any(len({key['color'] for key in slots.get(piece, {}).get('rgb', [])}) > 1
                            for piece in module['pieces'] if piece in active)
                module['rgb_pulse'] = pulse
                if pulse and not metrics.get(module['id']):
                    metrics[module['id']] = dict(angle_peak_to_peak_deg=0., tip_peak_from_rest_px=0.,
                        absolute_tip_peak_px=0., relative_to_torso_px=0.)
    binding = motion_binding(rig_spec, parts, source_sha)
    proof = _verify_exposure_proof(plan, modules, parts, source_sha, binding, build['preset'], evidence_root, parts_root=parts_root)
    inventory = _source_inventory(source_sha)
    active_modules = [module for module in modules if active.intersection(module['pieces'])]
    integrated, grounded = _general_support_exemptions(rig_spec, active_modules)
    result = evaluate_motion_floor(modules, metrics, height, policy, inventory, proof,
                                   pose_type=pose_type, anchored_grip=integrated and grounded, bake_gain=build['gain'])
    structure = motion_structure_issues(rig_spec, active_modules, inventory)
    required_groups = {'head', 'arm_L', 'arm_R', 'legs', 'weapon', 'soft'}
    for group, category in (('weapon', 'weapon'), ('soft', 'soft')):
        if result['categories'][category]['status'] == 'not_applicable':
            required_groups.discard(group)
    absent = inventory.get('required_parts', {})
    for group in ('head', 'arm_L', 'arm_R'):
        if absent.get(group, {}).get('status') == 'not_applicable' and absent[group].get('reason', '').strip():
            required_groups.discard(group)
    if all(absent.get(side, {}).get('status') == 'not_applicable' and absent[side].get('reason', '').strip()
           for side in ('leg_L', 'leg_R')):
        required_groups.discard('legs')
    if integrated:
        required_groups -= {'arm_L', 'arm_R', 'weapon'}
    if grounded:
        required_groups.discard('legs')
    grouping = inspect_contact_motion(skeleton.json, active_modules, float(rig_spec['duration']), required=required_groups,
                                      contacts=rig_spec.get('moduleContract', {}).get('contacts', []))
    result['independent_motion_groups'] = grouping
    if grouping['missing']:
        structure.append({'code': 'independent_motion_groups_below_floor', 'missing': grouping['missing']})
    if grouping['grip_failures'] or build.get('gripFailures'):
        structure.append({'code': 'two_hand_grip_separated', 'groups': grouping['grip_failures'] or build['gripFailures']})
    if grouping.get('grip_contract_error'):
        structure.append({'code': 'invalid_grip_contract', 'detail': grouping['grip_contract_error']})
    if rig_spec.get('moduleContract', {}).get('planMode', 'standard') != 'standard':
        structure.append({'code': 'required_motion_structure_missing', 'part': 'unified_upper_body'})
    if structure:
        result['status'] = 'fail'
        result['issues'].extend(structure)
    if general:
        coherence_parts_dir = Path(parts_root) if parts_root else skeleton_path.parent.parent
        coherence = measure_island_coherence(skeleton, coherence_parts_dir, modules, active, float(rig_spec['duration']),
                                             build['canvas'], build['origin'], parts)
        failures = island_coherence_failures(coherence, height)
        result['island_coherence'] = coherence
        result['island_coherence_failures'] = failures
        result['island_phase_advisories'] = island_phase_advisories(coherence, height)
        if failures:
            for failure in failures:
                result['issues'].append({'code': 'island_motion_incoherent', **failure})
            result['status'] = 'fail'
    result['structure_checked'] = True
    result.update(source_sha256=source_sha, binding_sha256=binding, bake_gain=build['gain'],
                  qualified_reduction_module=proof, measurement='projected_visible_texture_pair_screen_space',
                  source_classifications=inventory.get('part_classes', {}))
    return result
