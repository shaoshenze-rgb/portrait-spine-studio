"""Measure bound, visible attachment motion over the baked 100% idle loop."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.render.spine_runtime import Skeleton


CONTRACTS = Path(__file__).resolve().parents[2] / 'docs' / 'contracts'
REFERENCE = CONTRACTS / 'torchlight-2d-motion-reference.json'
INVENTORY = CONTRACTS / 'motion-source-inventory.json'
ROLES = {
    'limbs': {'upper_arm', 'forearm', 'arm', 'hand', 'upper_leg', 'lower_leg', 'leg', 'foot', 'lower_body', 'fish_tail'},
    'soft': {'hair', 'cloth', 'cape', 'soft_accessory', 'tail', 'fin'},
    'weapon': {'weapon', 'prop'},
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


def _trace_modules(skeleton, image_dir, modules, active_slots, duration, canvas, origin):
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
    picked = []
    for module in modules:
        bone = skeleton.by_name.get(module.get('bone'))
        if not bone or not _category(module['role']):
            continue
        pivot = bone.matrix()[:, 2]
        candidates = [point for name in module['pieces'] if name in slots
                      for point in _slot_points(skeleton, slots[name], textures[name], pivot)]
        candidates.sort(key=lambda point: point[3], reverse=True)
        if candidates:
            indices = np.unique(np.linspace(0, len(candidates) - 1, min(8, len(candidates))).astype(int))
            picked.extend((module['id'], bone, *candidates[index][:3]) for index in indices if candidates[index][3] > EPSILON)
    if not picked:
        return {}
    series = [[] for _ in picked]
    depths = np.array([depth[slot['name']] for _module, _bone, slot, _triangle, _weights in picked])
    for time in np.linspace(0, duration, max(2, round(duration * 60) + 1)):
        skeleton.apply('idle', float(time), gain=1)
        matrix = anchor.matrix()
        vertices = {name: skeleton.attachment_vertices(slot)[:3] for name, slot in slots.items()}
        tips = np.array([weights @ vertices[slot['name']][0][triangle] for _module, _bone, slot, triangle, weights in picked])
        visible = _visibility(tips, vertices, depths, depth, textures, canvas, origin)
        translated = tips - matrix[:, 2]
        local = np.linalg.solve(matrix[:, :2], translated.T).T
        for index, (_module, bone, _slot, _triangle, _weights) in enumerate(picked):
            axis = np.linalg.solve(matrix[:, :2], tips[index] - bone.matrix()[:, 2])
            series[index].append((*translated[index], *local[index], np.arctan2(axis[1], axis[0]), *tips[index], visible[index]))
    measured = {}
    for (module_id, _bone, _slot, _triangle, _weights), samples in zip(picked, series):
        track = np.array(samples)
        visible = track[:, 7] >= .125
        if np.count_nonzero(visible) < 2:
            continue
        offsets = track[visible]
        entry = {
            'angle_peak_to_peak_deg': float(np.rad2deg(np.ptp(np.unwrap(track[:, 4])[visible]))),
            'tip_peak_from_rest_px': float(np.linalg.norm(offsets[:, 2:4] - track[0, 2:4], axis=1).max()),
            'relative_to_torso_px': float(np.linalg.norm(offsets[:, 2:4] - offsets[0, 2:4], axis=1).max()),
            'absolute_tip_peak_px': float(np.linalg.norm(offsets[:, 5:7] - offsets[0, 5:7], axis=1).max()),
            'visible_samples': int(np.count_nonzero(visible)),
        }
        measured.setdefault(module_id, []).append(entry)
    return measured


def evaluate_motion_floor(modules, measurements, body_height, policy, inventory, exposure_proof=None):
    """Evaluate metrics and source-bound applicability independently of the renderer."""
    diagnostics = {'status': 'pass', 'sample_gain': 1.0, 'sample_hz': 60, 'body_height_px': body_height,
                   'categories': {}, 'modules': [], 'issues': []}
    issues = diagnostics['issues']
    by_class = {key: [] for key in ROLES}
    tuned = []
    for module in modules:
        module_id = module['id']
        effective = module['effective_scale']
        level = _category(module['role'])
        healthy = module.get('motion') != 'static' and module.get('motionProfile') != 'follow'
        if healthy and effective < 1 - EPSILON:
            tuned.append(module_id)
            low, high = policy['single_joint_tweak']
            if effective < policy['healthy_scale_min'] - EPSILON:
                issues.append({'code': 'scale_below_floor', 'module': module_id})
            elif not (low - EPSILON <= effective <= high + EPSILON and exposure_proof == module_id):
                issues.append({'code': 'unsubstantiated_scale_reduction', 'module': module_id})
        metric = measurements.get(module_id)
        row = {'id': module_id, 'role': module['role'], 'category': level, 'motion_scale': _round(effective), 'healthy': healthy,
               'angle_peak_to_peak_deg': None, 'tip_peak_from_rest_px': None,
               'tip_peak_from_rest_height_pct': None, 'moving': False, 'meets_reference': False}
        if metric and level:
            tracks = metric if isinstance(metric, list) else [metric]
            floor = policy['categories'][level]
            def moving(track):
                return track['relative_to_torso_px'] > EPSILON and track['absolute_tip_peak_px'] > EPSILON

            def qualifies(track):
                return moving(track) and (effective >= floor['minimum_motion_scale'] if level == 'effects' else
                    track['angle_peak_to_peak_deg'] >= floor['angle_peak_to_peak_deg'] and
                    track['tip_peak_from_rest_px'] * 100 / body_height >= floor['tip_peak_from_rest_height_pct'])

            best = max(tracks, key=lambda track: (qualifies(track), moving(track), track['tip_peak_from_rest_px']))
            shift = best['tip_peak_from_rest_px']
            row.update(angle_peak_to_peak_deg=_round(best['angle_peak_to_peak_deg']), tip_peak_from_rest_px=_round(shift),
                       tip_peak_from_rest_height_pct=_round(shift * 100 / body_height), moving=moving(best),
                       meets_reference=qualifies(best), visible_samples=best.get('visible_samples'))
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
        if absent and not rows:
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


def _same_patched_pixels(layer, patch_image, patch_sha, bbox, root):
    if layer.get('sha256') == patch_sha:
        return True
    if not layer.get('image'):
        return False
    root = root.resolve(strict=True)
    path = (root / layer['image']).resolve(strict=True)
    path.relative_to(root)
    if hashlib.sha256(path.read_bytes()).hexdigest() != layer.get('sha256'):
        return False
    left, top, right, bottom = bbox
    with Image.open(path) as current, Image.open(patch_image) as patched:
        if current.size != patched.size or not (0 <= left < right <= current.width and 0 <= top < bottom <= current.height):
            return False
        return current.crop(bbox).convert('RGBA').tobytes() == patched.crop(bbox).convert('RGBA').tobytes()


def _verify_exposure_proof(plan, modules, parts, source_sha, binding, preset, evidence_root):
    record = plan.get('motion_tuning_evidence')
    if not isinstance(record, dict) or not source_sha or evidence_root is None:
        return None
    try:
        root = Path(evidence_root).resolve()
        path = (root / record['diagnostics']).resolve(strict=True)
        path.relative_to(root)
        backing_path = (root / record['backing_report']).resolve(strict=True)
        backing_path.relative_to(root)
        backing = _read(backing_path)
        stats = backing['stats']
        if (backing.get('ok') is not True or stats['backing_diagnosis'] != 'usable_backing'
                or stats['patched_px'] <= 0 or stats['max_outside_diff'] != 0):
            return None
        patch_left, patch_top, patch_right, patch_bottom = stats['patched_bbox']
        patch_image = (root / backing['out']).resolve(strict=True)
        patch_image.relative_to(root)
        patch_check = (root / backing['check_image']).resolve(strict=True)
        patch_check.relative_to(root)
        if hashlib.sha256(patch_image.read_bytes()).hexdigest() != backing['out_sha256'] or not patch_check.is_file():
            return None
        report = _read(path)
        stress = report['exposure_stress']
        basis = report['motion_floor']
        build = _read(path.parent / 'rig' / 'rig-build-report.json')
        prior_plan = _read(path.parent / 'motion-plan.json')
        prior_spec = _read(path.parent / 'rig-spec' / 'rig-spec.json')
        prior_parts_path = (root / report['parts_dir'] / 'parts.json').resolve(strict=True)
        prior_parts_path.relative_to(root)
        prior_parts = _read(prior_parts_path)
        if (report.get('source_sha256') != source_sha or basis['binding_sha256'] != binding
                or motion_binding(prior_spec, prior_parts, source_sha) != binding or build['preset'] != preset
                or build['gain'] != 1 or prior_plan.get('motion_tuning_evidence')
                or any(item['motion_scale'] < 1 for item in basis['modules'] if item['healthy'])
                or not (path.parent / 'stress-150-frame.jpg').is_file()
                or not (path.parent / 'seam-worst-crops.jpg').is_file()
                or stress['status'] != 'fail' or stress['threshold_px'] <= 0):
            return None
        affected = set(next(item['pieces'] for item in modules if item['id'] == record['module_id']))
        patched = {
            item['name'] for item in parts['parts']
            if _same_patched_pixels(item.get('canvasLayer') or {}, patch_image, backing['out_sha256'], stats['patched_bbox'], root)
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


def inspect_motion_floor(skeleton_path, rig_spec, parts, plan, *, evidence_root=None):
    policy = _read(REFERENCE)['acceptance']['motion_floor']
    modules = rig_spec.get('moduleContract', {}).get('modules') or []
    ratios = rig_spec.get('canvas_motion_ratios', {})
    skeleton_path = Path(skeleton_path)
    build = _read(skeleton_path.parent / 'rig-build-report.json')
    modules = [dict(module, effective_scale=build['gain'] * module.get('motion_scale', 1.) * ratios.get(module['id'], 1.))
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
    metrics = _trace_modules(skeleton, images, modules, active, float(rig_spec['duration']), build['canvas'], build['origin'])
    binding = motion_binding(rig_spec, parts, source_sha)
    proof = _verify_exposure_proof(plan, modules, parts, source_sha, binding, build['preset'], evidence_root)
    result = evaluate_motion_floor(modules, metrics, height, policy, _source_inventory(source_sha), proof)
    result.update(source_sha256=source_sha, binding_sha256=binding, bake_gain=build['gain'], qualified_reduction_module=proof)
    return result
