"""Contact rules shared by baking, preview validation and read-only audits."""
import copy
import math

import numpy as np

from src.render.spine_runtime import Skeleton


TORSO_ROLES = {'torso', 'body', 'pelvis', 'lower_body'}
ARM_ROLES = {'upper_arm', 'forearm', 'arm', 'hand'}
LEG_ROLES = {'upper_leg', 'lower_leg', 'leg', 'foot', 'fish_tail'}
SOFT_ROLES = {'hair', 'cape', 'cloth', 'tail', 'fin', 'soft_accessory'}
WEAPON_ROLES = frozenset({'weapon', 'prop', 'pet'})
REVIEW_MOTION_GROUPS = {'head', 'arm_L', 'arm_R', 'arm_unspecified', 'soft', 'weapon'}
MIN_REVIEW_MOTION_GROUPS = 2


def premultiply_rgba(rgba):
    pixels = np.asarray(rgba, dtype=np.float32).copy()
    pixels[..., :3] *= pixels[..., 3:4] / 255.0
    return np.rint(pixels).astype(np.uint8)


def compare_premultiplied_rgba(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError('Rest comparison requires matching canvas sizes')
    difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    return {'maxRGBA': int(difference.max()), 'meanAbsDiff': float(difference.mean()),
            'pixelsOver2': int((difference.max(axis=2) > 2).sum())}


def rest_difference_pass(difference):
    return (isinstance(difference, dict) and type(difference.get('maxRGBA')) is int
            and 0 <= difference['maxRGBA'] <= 2 and type(difference.get('pixelsOver2')) is int
            and difference['pixelsOver2'] == 0)


CANVAS_INTAKE_REST_MAX_RGBA = 64


def alpha_coverage_divergence(actual, expected, *, fx_overlay_mask=None):
    """Content-coverage divergence between two straight-alpha RGBA frames.

    `missing` counts pixels with content in `expected` but none in `actual`;
    `extra` counts the reverse. Both are content-presence facts, unlike the
    premultiplied RGBA distance which is dominated by semi-transparent layer
    stacking algebra. A pixel is "content" wherever its alpha exceeds the
    resampling noise floor; the hysteresis band (2/32) keeps single-unit
    antialiasing fringes out of both directions.

    User-approved solid-core rule (2026-12-09, "按推荐"): the rgbOnly gauge is
    authoritative only inside the solid core — pixels where the normalized
    artwork alpha is fully opaque (255) AND which do not belong to any fx /
    water / glow translucent overlay layer (`fx_overlay_mask`). Inside doubly
    translucent overlay stacks the alpha solve redistributes RGB premultiplied
    energy without any texture-alpha deviation, so alpha-exactness there is
    not evidence of tampering. `rgbOnlyDeviationPx` therefore reports the
    solid-core count; the raw whole-canvas count is kept for diagnostics.
    """
    if actual.shape != expected.shape:
        raise ValueError('Coverage comparison requires matching canvas sizes')
    actual_a = np.asarray(actual)[..., 3].astype(np.int16)
    expected_a = np.asarray(expected)[..., 3].astype(np.int16)
    present_expected = expected_a > 2
    present_actual = actual_a > 2
    solid_expected = expected_a > 32
    solid_actual = actual_a > 32
    pre_a_frame = premultiply_rgba(np.asarray(actual)).astype(np.int16)
    pre_e_frame = premultiply_rgba(np.asarray(expected)).astype(np.int16)
    dev = np.abs(pre_a_frame - pre_e_frame)
    rgb_dev = dev[..., :3].max(axis=-1) > 2
    alpha_same = actual_a == expected_a
    rgb_only = rgb_dev & alpha_same
    solid_core = expected_a == 255
    if fx_overlay_mask is not None:
        if fx_overlay_mask.shape != solid_core.shape:
            raise ValueError('fx_overlay_mask shape mismatch')
        solid_core = solid_core & ~np.asarray(fx_overlay_mask, dtype=bool)
    return {
        'missingContentPx': int((solid_expected & ~present_actual).sum()),
        'extraContentPx': int((solid_actual & ~present_expected).sum()),
        'rgbOnlyDeviationPx': int((rgb_only & solid_core).sum()),
        'rgbOnlyDeviationAllPx': int(rgb_only.sum()),
        'solidCorePx': int(solid_core.sum()),
    }


def fx_translucent_overlay_mask(parts, canvas_size):
    """Boolean mask of pixels covered by translucent fx/water/glow overlay
    layers. A part counts as a translucent overlay when at least 15% of its
    present pixels carry strictly translucent alpha (2 < alpha < 255) —
    anatomy antialiasing fringes stay well below that band, glow/water/flame
    overlays are dominated by it. `parts` rows need `image` paths and the
    frame size is (height, width). Piece textures are stored cropped to their
    bounding box: rows carrying a `bbox` of [x, y, w, h] are pasted back at
    that offset; full-canvas textures (shape already matching) are used as
    they are. Missing or unreadable pieces simply do not contribute.
    """
    from PIL import Image
    height, width = canvas_size
    mask = np.zeros((height, width), dtype=bool)
    for part in parts or []:
        image_path = part.get('image')
        if not image_path:
            continue
        try:
            alpha = np.asarray(Image.open(image_path).convert('RGBA'))[..., 3]
        except Exception:
            continue
        present = alpha > 2
        if not present.any():
            continue
        translucent = present & (alpha < 255)
        if translucent.sum() / float(present.sum()) < 0.15:
            continue
        bbox = part.get('bbox')
        if alpha.shape == (height, width):
            mask |= present
        elif bbox and len(bbox) == 4:
            x0, y0, bw, bh = (int(v) for v in bbox)
            if alpha.shape == (bh, bw) and 0 <= x0 and 0 <= y0 and x0 + bw <= width and y0 + bh <= height:
                mask[y0:y0 + bh, x0:x0 + bw] |= present
    return mask


def canvas_intake_rest_pass(difference, coverage):
    """Approved relaxed rest gate for Canvas mixed-intake portraits only
    (user approval 2026-12-08): forgive alpha-only micro-differences inside
    doubly-translucent layer stacks up to premultiplied maxRGBA 64, while any
    missing or extra content pixel still fails closed. Pure-PSD intakes must
    never use this gate; they keep rest_difference_pass byte-exactness.

    The `rgbOnlyDeviationPx` gauge is the solid-core count defined by the
    user-approved rule (2026-12-09, "按推荐"): pixels where the normalized
    artwork alpha is 255 and outside every fx / water / glow translucent
    overlay layer must reproduce their colour exactly whenever alpha is
    exact. Translucent overlay interiors are governed by the maxRGBA <= 64
    tolerance instead, because the alpha solve redistributes premultiplied
    energy there without texture-alpha deviation by construction.
    """
    return (isinstance(difference, dict) and type(difference.get('maxRGBA')) is int
            and 0 <= difference['maxRGBA'] <= CANVAS_INTAKE_REST_MAX_RGBA
            and type(difference.get('pixelsOver2')) is int
            and isinstance(coverage, dict)
            and coverage.get('missingContentPx') == 0
            and coverage.get('extraContentPx') == 0
            and coverage.get('rgbOnlyDeviationPx', 0) == 0)




def original_rest_pass(diagnostics):
    return all(rest_difference_pass(diagnostics.get(key)) for key in
               ('original_material_composite_diff', 'original_rest_composite_diff'))


def required_group(module):
    role = module['role']
    if role in {'head', 'face'}:
        return 'head'
    if role in ARM_ROLES:
        return 'arm_' + (module.get('side') or 'unspecified')
    if role in LEG_ROLES:
        return 'legs'
    if role in WEAPON_ROLES:
        return 'weapon'
    if role in SOFT_ROLES:
        return 'soft'
    return None


def select_non_transitive_pairs(pairs, modules, protected=(), *, ratios=None, gain=1.):
    """Use only disjoint contacts; never use a graph of transitive welds."""
    by_id = {row['id']: row for row in modules}
    ratios = ratios or {}
    used = set(protected)
    accepted, rejected = [], []
    for first, second in pairs:
        left, right = by_id[first], by_id[second]
        left_group, right_group = required_group(left), required_group(right)
        leg_pair = left['role'] in LEG_ROLES and right['role'] in LEG_ROLES and left.get('side') != right.get('side')
        if (first == second or first in used or second in used or left.get('parent') != right.get('parent')
                or left['role'] in TORSO_ROLES or right['role'] in TORSO_ROLES
                or (left_group and right_group and not leg_pair)
                or any(row.get('shape') != 'rigid' or row.get('motionProfile') in {'static', 'follow'}
                       or row.get('motion_scale', 1) != 1 or ratios.get(row['id'], 1) != 1 or gain != 1
                       for row in (left, right))):
            rejected.append([first, second])
            continue
        accepted.append([first, second])
        used.update((first, second))
    return accepted, rejected


def matrix(skeleton, name):
    bone = skeleton.by_name[name]
    return np.array([[bone.a, bone.b, bone.worldX], [bone.c, bone.d, bone.worldY], [0., 0., 1.]])


def motion_tracks(skeleton, modules, duration, *, through_fps=60):
    """Rigid transforms from setup to each sample, with whole-body motion removed."""
    drivers = {module['id']: [module['bone'], *module.get('softBones', [])] for module in modules}
    names = set(name for bones in drivers.values() for name in bones)
    anchor = next((row['bone'] for row in modules if row['role'] in TORSO_ROLES and not row.get('parent')), 'root')
    if anchor not in skeleton.by_name:
        anchor = skeleton.bones[0].name
    skeleton.setup_pose()
    skeleton.update_world()
    inverses = {name: np.linalg.inv(matrix(skeleton, name)) for name in names}
    start = matrix(skeleton, anchor)
    frames = {name: [] for name in names}
    for time in np.linspace(0., duration, round(through_fps * duration) + 1):
        skeleton.apply('idle', float(time))
        register = start @ np.linalg.inv(matrix(skeleton, anchor))
        for name in names:
            frames[name].append(register @ matrix(skeleton, name) @ inverses[name])
    return {key: np.array([frames[name] for name in bones]) for key, bones in drivers.items()}


def _equivalent(first, second, tolerance=.05):
    if len(first) != len(second):
        return False
    return bool(np.max(np.abs(first[..., :2, 2] - second[..., :2, 2])) <= tolerance
                and np.max(np.abs(first[..., :2, :2] - second[..., :2, :2])) <= 1e-4)


def independent_motion_groups(tracks, modules, required):
    active = [module for module in modules if module['role'] not in TORSO_ROLES
              and module['id'] in tracks and not _equivalent(tracks[module['id']], np.eye(3)[None, None].repeat(len(tracks[module['id']]), 0))]
    groups = []
    for module in active:
        track = tracks[module['id']]
        match = next((group for group in groups if all(_equivalent(track, tracks[member['id']]) for member in group)), None)
        if match is None:
            groups.append([module])
        else:
            match.append(module)
    credit = [sorted({group for module in row if (group := required_group(module)) in required}) for row in groups]
    matched = {}

    def assign(label, visited):
        for index, options in enumerate(credit):
            if label not in options or index in visited:
                continue
            visited.add(index)
            if index not in matched or assign(matched[index], visited):
                matched[index] = label
                return True
        return False

    missing = [label for label in sorted(required) if not assign(label, set())]
    review_count = sum(any(required_group(module) in REVIEW_MOTION_GROUPS
                           and module.get('motion') != 'static' and module.get('motionProfile') != 'static'
                           and not _equivalent(tracks[module['id']], np.broadcast_to(tracks[module['id']][:, :1],
                                                                                   tracks[module['id']].shape))
                           for module in row) for row in groups)
    # Part kinds this composition can possibly move: the H4 threshold caps at
    # what the rig can structurally deliver (the contract's "undetected part
    # kinds default to pass" clause). A rig with only a head can never move
    # two independent review kinds — measuring it against >= 2 would red-flag
    # every small portrait. Static-configured parts are not movable kinds.
    review_kinds = {group for module in modules
                    if module['role'] not in TORSO_ROLES
                    and module.get('motion') != 'static' and module.get('motionProfile') != 'static'
                    and (group := required_group(module)) in REVIEW_MOTION_GROUPS}
    return {'count': len(groups), 'required_count': len(required), 'credited_count': len(matched),
            'groups': [[module['id'] for module in row] for row in groups], 'missing': missing,
            'review_moving_count': review_count,
            'review_kinds_present': len(review_kinds),
            'status': 'fail' if missing else 'pass'}


def synchronization_preserves_amplitude(before, after, point):
    def span(track):
        rotation = np.unwrap(np.arctan2(track[..., 1, 0], track[..., 0, 0]), axis=1)
        at_pivot = track[..., :2, :] @ np.array([*point, 1.])
        return float(np.ptp(rotation, axis=1).max()), float(np.linalg.norm(at_pivot - at_pivot[:, :1], axis=-1).max())

    before_angle, before_displacement = span(before)
    after_angle, after_displacement = span(after)
    return after_angle + 1e-4 >= before_angle and after_displacement + .05 >= before_displacement


def _tracks_for_targets(skeleton, targets, solve, duration):
    skeleton.setup_pose()
    skeleton.update_world()
    setup = {name: (matrix(skeleton, name), skeleton.by_name[name].x,
                    skeleton.by_name[name].y, skeleton.by_name[name].rotation) for name in targets}
    records = {name: {'rotate': [], 'translate': []} for name in targets}
    for time in np.linspace(0., duration, round(duration * 60) + 1):
        skeleton.apply('idle', float(time))
        world = solve(skeleton)
        for name, desired in world.items():
            parent = skeleton.by_name[name].parent
            parent_matrix = world.get(parent.name, matrix(skeleton, parent.name)) if parent else np.eye(3)
            local = np.linalg.solve(parent_matrix, desired)
            _, x, y, rotation = setup[name]
            angle = math.degrees(math.atan2(local[1, 0], local[0, 0])) - rotation
            key = round(float(time), 9)
            values = (0., 0., 0.) if time in (0., duration) else (angle, local[0, 2] - x, local[1, 2] - y)
            records[name]['rotate'].append({'time': key, 'value': values[0]})
            records[name]['translate'].append({'time': key, 'x': values[1], 'y': values[2]})
    return records


def try_sync_pair(data, modules, pair, duration, origin):
    by_id = {row['id']: row for row in modules}
    first, second = (by_id[key]['bone'] for key in pair)
    skeleton = Skeleton(data)
    before = motion_tracks(skeleton, [by_id[key] for key in pair], duration)
    for leader, follower, follower_id in ((first, second, pair[1]), (second, first, pair[0])):
        skeleton.setup_pose()
        skeleton.update_world()
        fixed_offset = np.linalg.solve(matrix(skeleton, leader), matrix(skeleton, follower))
        proposed = copy.deepcopy(data)
        proposed['animations']['idle']['bones'].update(_tracks_for_targets(
            skeleton, [follower], lambda active: {follower: matrix(active, leader) @ fixed_offset}, duration))
        result = motion_tracks(Skeleton(proposed), [by_id[key] for key in pair], duration, through_fps=120)
        pivot = by_id[follower_id]['pivot']
        after_at_60 = result[follower_id][:, ::2]
        if (_equivalent(result[pair[0]], result[pair[1]])
                and synchronization_preserves_amplitude(before[follower_id], after_at_60,
                                                        (pivot[0] - origin[0], origin[1] - pivot[1]))):
            return proposed
    return None


class InvalidGripContract(ValueError):
    code = 'INVALID_GRIP_CONTRACT'


def two_hand_grips(contacts):
    primary, secondary = {}, {}
    if not isinstance(contacts, (list, tuple)):
        raise InvalidGripContract('握持合同的接触点必须是列表。')
    for contact in contacts:
        if not isinstance(contact, dict):
            raise InvalidGripContract('握持合同包含无效接触点。')
        kind = contact.get('type')
        if kind not in ('grip', 'secondary_grip'):
            continue
        hand, weapon = (contact.get(key) for key in ('a', 'b'))
        if any(not isinstance(node, dict) or not isinstance(node.get('module'), str)
               or not node['module'].strip() for node in (hand, weapon)):
            raise InvalidGripContract('握点必须绑定实际的手部和武器模块。')
        target = primary if kind == 'grip' else secondary
        if weapon['module'] in target or hand['module'] == weapon['module']:
            raise InvalidGripContract('同一武器的主握点和第二握点各只能声明一次。')
        target[weapon['module']] = hand['module']
    result = []
    for weapon, offhand in secondary.items():
        if weapon not in primary or primary[weapon] == offhand:
            raise InvalidGripContract('第二握点需要同一件武器上另一个有效的主握点。')
        result.append((primary[weapon], offhand, weapon))
    return result


def bake_two_hand_grip(data, modules, grip, duration):
    by_id = {row['id']: row for row in modules}
    if any(name not in by_id for name in grip) or any(by_id[name].get('parent') not in by_id for name in grip[:2]):
        return None
    hands = [by_id[name]['bone'] for name in grip[:2]]
    arms = [by_id[by_id[name]['parent']]['bone'] for name in grip[:2]]
    skeleton = Skeleton(data)
    parents = [skeleton.by_name[name].parent for name in arms]
    if not parents[0] or parents[0] is not parents[1]:
        return None
    pivot = parents[0].name
    skeleton.setup_pose()
    skeleton.update_world()
    inverse = np.linalg.inv(matrix(skeleton, pivot))
    resting = {name: inverse @ matrix(skeleton, name) for name in hands + arms}
    shoulders = np.array([resting[name][:2, 2] for name in arms])
    elbows = np.array([resting[name][:2, 2] for name in hands])
    offsets = elbows - shoulders
    lengths = np.linalg.norm(offsets, axis=1)
    if min(lengths) < 1.:
        return None

    def solve(active):
        parent = matrix(active, pivot)
        proposal = np.linalg.solve(parent, matrix(active, hands[0]))
        rotation = proposal[:2, :2] @ resting[hands[0]][:2, :2].T
        carried = (rotation @ elbows.T).T
        centers = shoulders - carried
        chord = centers[1] - centers[0]
        distance = np.linalg.norm(chord)
        if distance < 1e-6 or not abs(lengths[0] - lengths[1]) - 1e-7 <= distance <= sum(lengths) + 1e-7:
            raise ValueError('grip cannot preserve both upper arm lengths at full motion')
        along = (lengths[0] ** 2 - lengths[1] ** 2 + distance ** 2) / (2 * distance)
        direction = chord / distance
        normal = np.array([-direction[1], direction[0]])
        midpoint = centers[0] + direction * along
        rise = math.sqrt(max(0., lengths[0] ** 2 - along ** 2))
        translations = (midpoint + normal * rise, midpoint - normal * rise)
        preferred = proposal[:2, 2] - carried[0]
        shift = min(translations, key=lambda translation: np.linalg.norm(translation - preferred))
        group = np.eye(3)
        group[:2, :2], group[:2, 2] = rotation, shift
        output = {name: parent @ group @ resting[name] for name in hands}
        for index, name in enumerate(arms):
            actual = carried[index] + shift - shoulders[index]
            original = offsets[index]
            angle = math.atan2(actual[1], actual[0]) - math.atan2(original[1], original[0])
            cosine, sine = math.cos(angle), math.sin(angle)
            at_shoulder = resting[name].copy()
            at_shoulder[:2, :2] = np.array([[cosine, -sine], [sine, cosine]]) @ at_shoulder[:2, :2]
            output[name] = parent @ at_shoulder
        return output

    try:
        channels = _tracks_for_targets(skeleton, arms + hands, solve, duration)
    except ValueError:
        return None
    result = copy.deepcopy(data)
    result['animations']['idle']['bones'].update(channels)
    checked = motion_tracks(Skeleton(result), [by_id[name] for name in grip], duration, through_fps=120)
    return result if all(_equivalent(checked[grip[0]], checked[name]) for name in grip[1:]) else None


def inspect_contact_motion(data, modules, duration, *, required=(), contacts=()):
    tracks = motion_tracks(Skeleton(data), modules, duration)
    result = independent_motion_groups(tracks, modules, required)
    try:
        grips = two_hand_grips(contacts)
    except InvalidGripContract as exc:
        result.update(status='fail', grip_failures=[], grip_contract_error=str(exc))
        return result
    result['grip_failures'] = [list(grip) for grip in grips
                              if any(name not in tracks for name in grip)
                              or not all(_equivalent(tracks[grip[0]], tracks[name]) for name in grip[1:])]
    if result['grip_failures']:
        result['status'] = 'fail'
    return result


def exposed_overlap_pairs(pressure, parts_dir, material, modules):
    from src.gates.review_binding import read_evidence_rgba

    owners = {module['id']: module for module in modules}
    parts = {part['name']: part for part in material.get('parts', []) if part.get('enabled', True)}
    alpha = {}

    def overlap(left, right):
        lx, ly, lw, lh = left['bbox']
        rx, ry, rw, rh = right['bbox']
        x0, y0, x1, y1 = max(lx, rx), max(ly, ry), min(lx + lw, rx + rw), min(ly + lh, ry + rh)
        if x1 <= x0 or y1 <= y0:
            return False
        masks = []
        for part, x, y in ((left, lx, ly), (right, rx, ry)):
            if part['name'] not in alpha:
                _, _, texture = read_evidence_rgba(part.get('image'), part.get('imageSHA256'),
                                                   part['bbox'][2:], root=parts_dir)
                alpha[part['name']] = texture[..., 3].copy()
            masks.append(alpha[part['name']][y0-y:y1-y, x0-x:x1-x] >= 32)
        return bool((masks[0] & masks[1]).any())

    candidates = {}
    for frame in (pressure.get('levels') or {}).get('1.0x', {}).get('frames', []):
        for region in frame['regions']:
            names = region['layers']
            if region['area_px'] <= pressure['threshold_px'] or len(names) != 2 or any(name not in parts for name in names):
                continue
            left, right = (parts[name] for name in names)
            pair = tuple(sorted([left['moduleId'], right['moduleId']]))
            if pair[0] != pair[1] and all(member in owners for member in pair) and overlap(left, right):
                candidates[pair] = max(candidates.get(pair, 0), region['area_px'])
    return sorted(candidates, key=lambda pair: (-candidates[pair], pair))
