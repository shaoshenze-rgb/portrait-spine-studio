"""Measure bound, visible attachment motion over the baked 100% idle loop."""

import hashlib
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
                            >= floor['tip_peak_from_rest_height_pct'])
                return not conflicts.keys() & set(module.get('pieces', [])) and moving(track) and (effective >= floor['minimum_motion_scale'] if level == 'effects' else
                    track['angle_peak_to_peak_deg'] >= floor['angle_peak_to_peak_deg'] and
                    track['tip_peak_from_rest_px'] * 100 / body_height >= floor['tip_peak_from_rest_height_pct'])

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
        necessary = floor['min_moving_modules']
        passing = sum(row['meets_reference'] for row in rows)
        row = {'label': LABELS[key], 'status': 'pass', 'moving_modules': sum(item['moving'] for item in rows),
               'qualified_modules': passing, 'minimum_moving_modules': necessary, 'modules': [item['id'] for item in rows],
               'angle_floor_deg': floor['angle_peak_to_peak_deg'], 'displacement_floor_height_pct': floor['tip_peak_from_rest_height_pct']}
        if key == 'limbs' and not rows and anchored_grip:
            row.update(status='not_applicable', reason='双手与武器共用握持组，站地固定下盘按支撑验收')
        elif key == 'limbs' and not rows and all(
                inventory.get('required_parts', {}).get(part, {}).get('status') == 'not_applicable'
                and inventory['required_parts'][part].get('reason', '').strip()
                for part in ('arm_L', 'arm_R')):
            row.update(status='not_applicable',
                       reason='原画双臂为不可解剖拆分的融合护臂（已登记不适用），腿部为静态支撑，四肢类不存在任何可测动作部件')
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
    result['structure_checked'] = True
    result.update(source_sha256=source_sha, binding_sha256=binding, bake_gain=build['gain'],
                  qualified_reduction_module=proof, measurement='projected_visible_texture_pair_screen_space',
                  source_classifications=inventory.get('part_classes', {}))
    return result
