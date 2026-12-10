"""Deterministic general-rig amplitude calibration.

Ends the per-artwork hand-tuning loop: for any artwork whose plan declares
general rig defaults, iterate compile+measure cycles (no 240-frame render)
and converge motion_scale values into the healthy band bounded by the
hardware rotation limit, the motion floor and the local backing budget.
Never special-cases a character id or image hash; never weakens a hard gate.
"""
import copy
import json
import math
import shutil
from pathlib import Path

from src.gates.motion_floor import REFERENCE, _category, inspect_motion_floor
from src.pipeline.build_rig import HARDWARE_WORLD_LIMIT_DEG, HARDWARE_WORLD_LIMIT_PX
from src.pipeline.contour_backing import (local_backing_limit_px, measure_contact_travel,
                                          measure_slot_travel, prepare_contour_backing)
from src.render.renderer import SpineRenderer
from src.studio.module_contract import HEAD_ROLES
from src.studio.vision_schema import VisionReviewRequired

MAX_CALIBRATION_ROUNDS = 6
WEAPON_TARGET_DEG = 1.4
WEAPON_CEILING_DEG = 1.8
RAISE_MARGIN = 1.5
PRESS_MARGIN = 0.92
FLOOR_SAFETY_MARGIN = 1.4
MIN_SCALE = 0.05
MAX_SCALE = 2.0
RAISE_CAP = 2.0
# Lively idle-amplitude band (user decision 2026-12-09: "幅度可以再大一点，动态感
# 明显一点", lead-approved +35~50% over the conservative reference band): ceilings sit
# roughly 45-60% above the original Carino/Erika/Rehan-derived caps (limbs 5.5deg->8deg /
# 2.0%->3.0%, soft 6deg->9.5deg / 2.0%->3.4%), the floor safety cushion rises from 1.08
# to 1.4 so calibration lands modules visibly above their floors instead of hugging
# them, and the scale cap rises 1.5->2.0. The seam_press backing budget is UNCHANGED:
# relative travel that would tear painted backing open still presses the amplitude
# back down, so larger motion never comes at the cost of new cracks or exposure.
LIMB_CEILING_DEG = 8.0
LIMB_CEILING_HEIGHT_PCT = 3.0
SOFT_CEILING_DEG = 9.5
SOFT_CEILING_HEIGHT_PCT = 3.4
CEILING_PRESS_MARGIN = 0.95
CEILING_CATEGORIES = {
    'limbs': (LIMB_CEILING_DEG, LIMB_CEILING_HEIGHT_PCT),
    'soft': (SOFT_CEILING_DEG, SOFT_CEILING_HEIGHT_PCT),
}

STATIC_PROFILES = {'static', 'follow'}


def _headroom(row, policy, body_height, sway_weapon_ids=frozenset()):
    """Floor thresholds (angle deg, tip height pct) for one measured module."""
    category = row.get('category')
    scale = row.get('motion_scale', 1.) or 1.
    if row.get('id') in sway_weapon_ids:
        floor = policy['categories'].get('weapon')
        return 1.0, (floor['tip_peak_from_rest_height_pct'] if floor else None)
    if category in ('limbs', 'soft', 'weapon'):
        floor = policy['categories'][category]
        return floor['angle_peak_to_peak_deg'], floor['tip_peak_from_rest_height_pct']
    if row.get('role') in HEAD_ROLES:
        return 2.5, 0.1
    return None, 0.05


def _floor_margin(row, angle_floor, tip_floor, body_height):
    """Ratio of measured motion over the floor: >1 means headroom above floor."""
    margins = []
    angle = row.get('angle_peak_to_peak_deg')
    if angle_floor and angle:
        margins.append(angle / angle_floor)
    tip = row.get('tip_peak_from_rest_px')
    if tip_floor and tip:
        margins.append(tip * 100 / body_height / tip_floor)
    return min(margins) if margins else 1.0


def decide_adjustments(round_state, policy, limit_px, body_height, sway_weapon_ids=frozenset(),
                       prior=None):
    """Pure adjustment rules for one calibration round.

    round_state: hardware_violations (from a failed or successful build),
    floor (inspect_motion_floor result or None), needs_review entries,
    contract modules. sway_weapon_ids comes from integrated_sway_weapons()
    on the compiled contract; inspect_motion_floor rows never carry the key.
    prior: the previous round's measurements ({mid: scale/angle/tip rows} as
    recorded by the driver), used to estimate parent-inherited fixed bias in
    ceiling pressing. Returns (scales, actions, unresolved, ceiling_exceeded).
    """
    sway_weapon_ids = frozenset(sway_weapon_ids)
    modules = {row['id']: row for row in round_state.get('modules', [])}
    scales = {mid: float(row.get('motion_scale', 1.)) for mid, row in modules.items()}
    actions, unresolved = {}, []

    def adjustable(mid):
        row = modules.get(mid)
        if row is None:
            return False
        if row.get('motionProfile') in STATIC_PROFILES or row.get('motion') == 'static':
            return False
        if row.get('role') == 'effect_group' or row.get('partClass') == 'effect':
            return False
        return True

    # 1. Hardware rigid-body protection: rotation and grip travel stay bounded.
    violations = round_state.get('hardware_violations') or []
    for issue in violations:
        mid = issue['module']
        if mid not in modules:
            continue
        if not adjustable(mid):
            unresolved.append({'module': mid, 'reason': 'hardware_violation_without_adjustable_motion',
                               'violation': {k: v for k, v in issue.items() if k != 'module'}})
            continue
        if 'degrees' in issue:
            factor = WEAPON_TARGET_DEG / max(issue['degrees'], 1e-6)
        elif 'pixels' in issue:
            factor = 0.98 * HARDWARE_WORLD_LIMIT_PX / max(issue['pixels'], 1e-6)
        else:
            unresolved.append({'module': mid, 'reason': 'hardware_deformation'})
            continue
        scales[mid] = max(MIN_SCALE, scales[mid] * min(1.0, factor))
        actions.setdefault(mid, []).append({'kind': 'hardware_press', 'factor': round(factor, 4),
                                            'violation': {k: v for k, v in issue.items() if k != 'module'}})

    floor = round_state.get('floor') or {}
    rows = {row['id']: row for row in floor.get('modules', [])}

    # 2. Raise modules sitting below their motion floor.
    for mid, row in rows.items():
        if mid not in modules or row.get('meets_reference') or row.get('support'):
            continue
        if not adjustable(mid) or row.get('category') == 'effects':
            continue
        angle_floor, tip_floor = _headroom(row, policy, body_height, sway_weapon_ids)
        ratio = 0.
        angle = row.get('angle_peak_to_peak_deg')
        if angle_floor:
            ratio = max(ratio, angle_floor / max(angle or 0., 1e-6))
        tip = row.get('tip_peak_from_rest_px')
        if tip_floor:
            measured = (tip or 0.) * 100 / max(body_height, 1)
            ratio = max(ratio, tip_floor / max(measured, 1e-6))
        if ratio <= 1.:
            continue
        factor = min(RAISE_CAP, ratio * RAISE_MARGIN)
        if mid in sway_weapon_ids and angle:
            factor = min(factor, WEAPON_CEILING_DEG / angle)
        scales[mid] = min(MAX_SCALE, scales.get(mid, 1.) * factor)
        actions.setdefault(mid, []).append({'kind': 'floor_raise', 'factor': round(factor, 4),
                                            'measured_angle_deg': angle,
                                            'angle_floor_deg': angle_floor})

    # 3. Press seams whose relative travel exceeds the backing budget, without
    # crushing any module below its own motion floor.
    piece_owner = {}
    for mid, row in modules.items():
        for piece in row.get('pieces', []):
            name = piece['id'] if isinstance(piece, dict) else piece
            piece_owner.setdefault(name, mid)

    def headroom_allowed(mid):
        """Largest scale multiplier that keeps the module at or above its
        motion floor with an 8% safety cushion. Smaller means more headroom."""
        row = rows.get(mid, {})
        angle_floor, tip_floor = _headroom(row, policy, body_height, sway_weapon_ids)
        margin = _floor_margin(row, angle_floor, tip_floor, body_height) if row else 1.0
        return min(1.0, FLOOR_SAFETY_MARGIN / max(margin, 1e-6))

    allowed_min = {}
    for row in modules.values():
        mid = row['id']
        if adjustable(mid):
            allowed_min[mid] = headroom_allowed(mid)
    base_scales = dict(scales)
    seam_factors = {}
    def ancestor_of(ancestor, mid):
        """True when `ancestor` is a strict parent-chain ancestor of `mid`."""
        seen, cur = set(), modules.get(mid, {}).get('parent')
        while cur is not None and cur not in seen:
            if cur == ancestor:
                return True
            seen.add(cur)
            cur = modules.get(cur, {}).get('parent')
        return False

    seam_actions = {}
    for seam in round_state.get('needs_review') or []:
        width = seam.get('required_width_px', 0.)
        if width <= limit_px:
            continue
        ratio = PRESS_MARGIN * limit_px / width
        sides = [piece_owner.get(seam.get('rear')), piece_owner.get(seam.get('front'))]
        # A rigid integrated sway weapon rotates around its own pivot regardless
        # of its ancestors: scaling an ancestor side never reduces the weapon's
        # independent rotation, so an ancestor-vs-weapon seam separation can only
        # shrink by pressing the weapon itself. Pressing the ancestor (the old
        # min-headroom pick) consumed that side's floor headroom for zero seam
        # improvement and deadlocked the calibration loop (portrait 19 scythe).
        sway_sides = [mid for mid in dict.fromkeys(sides) if mid in sway_weapon_ids]
        restrict_to = None
        for sway_mid in sway_sides:
            other = next((mid for mid in sides if mid != sway_mid), None)
            if other is not None and ancestor_of(other, sway_mid):
                restrict_to = sway_mid
                break
        candidates = []
        conflicts = []
        for mid in dict.fromkeys(sides):
            if mid is None or not adjustable(mid):
                continue
            if restrict_to is not None and mid != restrict_to:
                # Excluded ancestor sides must not shadow the restricted weapon's
                # own state: their floor_raise/hardware conflicts are irrelevant
                # to a seam only the weapon can close.
                continue
            if any(action['kind'] in ('floor_raise', 'hardware_press')
                   for action in actions.get(mid, [])):
                # A raised module keeps its floor-safe amplitude, and a module
                # already pressed for hardware this round was measured against
                # pre-press floor metrics: pressing either again on those stale
                # metrics can crush it below the floor in a single round. Both
                # conflicts defer to the next round's fresh measurements.
                conflicting = next((action['kind'] for action in actions.get(mid, [])
                                    if action['kind'] in ('floor_raise', 'hardware_press')), None)
                conflicts.append({'module': mid, 'reason': 'conflict_' + conflicting + '_vs_press'})
                continue
            allowed = allowed_min.get(mid)
            if allowed is None:
                continue
            if allowed < 0.98:
                candidates.append((mid, allowed))
        if not candidates and restrict_to is not None and not conflicts:
            unresolved.append({'seam': [seam.get('rear'), seam.get('front')],
                               'required_width_px': width, 'limit_px': limit_px,
                               'reason': 'sway_weapon_not_pressable_above_floor',
                               'module': restrict_to})
            continue
        if not candidates:
            if conflicts:
                first = conflicts[0]
                unresolved.append({'seam': [seam.get('rear'), seam.get('front')],
                                   'required_width_px': width, 'limit_px': limit_px,
                                   'reason': first['reason'], 'module': first['module']})
            else:
                unresolved.append({'seam': [seam.get('rear'), seam.get('front')],
                                   'required_width_px': width, 'limit_px': limit_px,
                                   'reason': 'no_side_pressable_above_floor'})
            continue
        # Smaller allowed means more floor headroom: always press the livelier
        # side instead of crushing the module already closest to its floor.
        mid, allowed = min(candidates, key=lambda item: item[1])
        press = max(ratio, allowed)
        seam_factors[mid] = min(seam_factors.get(mid, 1.0), press)
        seam_actions.setdefault(mid, []).append({'kind': 'seam_press', 'factor': round(press, 4),
                                                 'seam': [seam.get('rear'), seam.get('front')],
                                                 'required_width_px': width, 'limit_px': limit_px})
    ceiling_exceeded = []
    for mid, row in rows.items():
        if mid not in modules or not adjustable(mid):
            continue
        ceilings = CEILING_CATEGORIES.get(row.get('category'))
        if not ceilings:
            continue
        ceiling_deg, ceiling_pct = ceilings
        angle = row.get('angle_peak_to_peak_deg') or 0.
        tip_pct = (row.get('tip_peak_from_rest_px') or 0.) * 100 / max(body_height, 1)
        over_deg = ceiling_deg / max(angle, 1e-6) if angle > ceiling_deg else 1.0
        over_pct = ceiling_pct / max(tip_pct, 1e-6) if tip_pct > ceiling_pct else 1.0
        if min(over_deg, over_pct) >= 1.0:
            continue
        ceiling_exceeded.append({'module': mid, 'angle_peak_to_peak_deg': angle,
                                 'tip_height_pct': round(tip_pct, 3),
                                 'ceiling_deg': ceiling_deg, 'ceiling_pct': ceiling_pct})
        if any(action['kind'] in ('floor_raise', 'hardware_press')
               for action in actions.get(mid, [])):
            # Same stale-metrics conflict as seam pressing: defer to the next
            # round's fresh measurements instead of compounding presses.
            continue
        factor = CEILING_PRESS_MARGIN * min(over_deg, over_pct)
        tip = row.get('tip_peak_from_rest_px') or 0.
        scale_cur = float(modules[mid].get('motion_scale', 1.))
        if prior:
            entry = prior.get(mid) or {}
            use_tip = over_pct < over_deg
            val_prev = entry.get('tip') if use_tip else entry.get('angle')
            if val_prev is None and not use_tip:
                # Earlier rounds recorded only the angle in `value`; keep that
                # data usable for angle-dominated presses.
                val_prev = entry.get('value')
            scale_prev = entry.get('scale')
            # A module pressed once that still barely exceeds the ceiling is
            # dominated by parent-inherited sway: the purely proportional
            # press converges only asymptotically. Model the measurement as
            # value = bias + own * scale from the last two rounds and solve
            # for the scale that lands inside the ceiling in one step.
            if entry.get('pressed') and scale_prev and 0 < scale_cur < scale_prev and val_prev:
                val_cur = tip if use_tip else angle
                ceil_val = (ceiling_pct * body_height / 100) if use_tip else ceiling_deg
                own = (val_prev - val_cur) / (scale_prev - scale_cur)
                if own > 0.05 * max(val_cur, 1e-6):
                    target_scale = (CEILING_PRESS_MARGIN * ceil_val - (val_prev - own * scale_prev)) / own
                    if target_scale > 0:
                        factor = min(factor, target_scale / scale_cur)
        if factor < 1.0:
            seam_factors[mid] = min(seam_factors.get(mid, 1.0), factor)
            seam_actions.setdefault(mid, []).append({'kind': 'ceiling_press', 'factor': round(factor, 4),
                                                     'angle_peak_to_peak_deg': round(angle, 3),
                                                     'tip_height_pct': round(tip_pct, 3),
                                                     'ceiling_deg': ceiling_deg, 'ceiling_pct': ceiling_pct})
    for mid, factor in seam_factors.items():
        # One tightest factor per module, applied exactly once to its base
        # scale and never below the floor-safe cushion.
        factor = max(factor, allowed_min.get(mid, MIN_SCALE), 0.0)
        scales[mid] = max(MIN_SCALE, base_scales[mid] * factor)
        actions.setdefault(mid, []).extend(seam_actions[mid])

    scales = {mid: round(min(MAX_SCALE, max(MIN_SCALE, value)), 4) for mid, value in scales.items()}
    return scales, actions, unresolved, ceiling_exceeded


def calibrate_general_plan(parts_dir, plan, work_dir, *, evidence_root, character,
                           preset, source_parts_dir=None, max_rounds=MAX_CALIBRATION_ROUNDS,
                           tolerate_backing_needs_review=False):
    """Iterate compile+measure rounds and return (calibrated_plan, report).

    The input plan is never mutated; the returned plan copy carries converged
    motion_scale values. Failure to converge stays honest: the caller proceeds
    with the last plan and the original hard gates report the residue.

    tolerate_backing_needs_review is the explicit P4-batch exemption: only when
    the eligibility-checked p4-pending-review policy is active may over-limit
    backing measurements stop blocking convergence. Every other caller keeps
    the original behaviour where they do block it.
    """
    if not plan.get('general_rig'):
        raise ValueError('auto calibration requires a general_rig plan')
    from src.pipeline.canvas_layer_rig import compile_canvas_layer_bindings
    from src.pipeline.build_rig import build_rig

    work = Path(work_dir)
    root = Path(evidence_root).resolve()
    policy = json.loads(Path(REFERENCE).read_text(encoding='utf-8'))['acceptance']['motion_floor']
    material = json.loads((Path(parts_dir) / 'parts.json').read_text(encoding='utf-8'))
    limit_px = local_backing_limit_px(material['canvas'])
    current = copy.deepcopy(plan)
    rounds, converged, unresolved = [], False, []

    for iteration in range(1, max_rounds + 1):
        round_dir = work / f'round-{iteration}'
        if round_dir.exists():
            shutil.rmtree(round_dir)
        round_dir.mkdir(parents=True)
        state = {'modules': [], 'hardware_violations': [], 'needs_review': [], 'floor': None}
        spec = compile_canvas_layer_bindings(parts_dir, current, round_dir / 'rig-spec',
            evidence_root=root, character=character, strict_placement=False, motion_floor_required=True)
        state['modules'] = copy.deepcopy(spec['moduleContract']['modules'])
        from src.pipeline.module_rig import integrated_sway_weapons
        state['sway_weapon_ids'] = integrated_sway_weapons(spec['moduleContract'])
        record = {'round': iteration, 'scales': {row['id']: row.get('motion_scale', 1.)
                                                 for row in state['modules']}}
        build_error = None
        try:
            build_rig(parts_dir, spec, round_dir / 'rig', preset=preset, gain=1.)
        except VisionReviewRequired as exc:
            build_error = {'code': getattr(exc, 'code', 'BUILD_FAILED'), 'message': str(exc),
                           'violations': (getattr(exc, 'details', None) or {}).get('violations', [])}
            state['hardware_violations'] = build_error['violations']
        record['build_error'] = build_error

        if build_error is None:
            renderer = SpineRenderer(round_dir / 'rig')
            travel = measure_slot_travel(renderer.sk, spec['duration'], spec['fps'])
            contacts = measure_contact_travel(renderer.sk, (renderer.origin_x, renderer.origin_y),
                spec['duration'], spec['fps'], Path(parts_dir), travel,
                evidence_root=root, source_parts_dir=source_parts_dir)
            _, backing = prepare_contour_backing(Path(parts_dir), travel, round_dir / 'contour',
                evidence_root=root, contact_travel=contacts, source_parts_dir=source_parts_dir)
            state['needs_review'] = backing['needs_review']
            parts_doc = json.loads((Path(parts_dir) / 'parts.json').read_text(encoding='utf-8'))
            skeleton = next((round_dir / 'rig').glob('*.spine.json'))
            floor = inspect_motion_floor(skeleton, spec, parts_doc, current,
                                         evidence_root=root, parts_root=parts_dir)
            state['floor'] = floor
            record['floor_status'] = floor['status']
            record['floor_modules'] = {row['id']: {
                'angle_peak_to_peak_deg': row.get('angle_peak_to_peak_deg'),
                'tip_peak_from_rest_px': row.get('tip_peak_from_rest_px'),
                'meets_reference': row.get('meets_reference')}
                for row in floor.get('modules', [])}
            scales_probe, actions_probe, _, ceiling_probe = decide_adjustments(
                state, policy, limit_px,
                _measured_body_height(floor) or spec.get('body_height_px') or 1000,
                sway_weapon_ids=state['sway_weapon_ids'])
            record['ceiling_exceeded'] = ceiling_probe
            record['needs_review'] = [{'rear': row.get('rear'), 'front': row.get('front'),
                                       'required_width_px': row.get('required_width_px')}
                                      for row in state['needs_review']]
            if floor.get('status') == 'pass' and not ceiling_probe:
                backing_clear = not state['needs_review'] or tolerate_backing_needs_review
                if backing_clear:
                    record['converged'] = True
                    rounds.append(record)
                    converged = True
                    break
        body_height = _measured_body_height(state['floor']) or spec.get('body_height_px') or 1000
        prior = None
        if rounds:
            last = rounds[-1]
            prior = {mid: {'scale': last['scales'].get(mid),
                           'angle': row.get('angle_peak_to_peak_deg'),
                           'tip': row.get('tip_peak_from_rest_px'),
                           'pressed': any(action['kind'] == 'ceiling_press'
                                          for action in (last.get('actions') or {}).get(mid, []))}
                     for mid, row in (last.get('floor_modules') or {}).items()}
        scales, actions, unresolved, ceiling_exceeded = decide_adjustments(
            state, policy, limit_px, body_height, sway_weapon_ids=state['sway_weapon_ids'],
            prior=prior)
        record['actions'] = actions
        record['unresolved'] = unresolved
        if ceiling_exceeded:
            record['ceiling_exceeded'] = ceiling_exceeded
        rounds.append(record)
        by_id = {row['id']: row for row in state['modules']}
        changed = False
        next_plan = copy.deepcopy(current)
        for module in next_plan['modules']:
            mid = module['id']
            if mid in scales and by_id.get(mid) is not None:
                previous = float(module.get('motion_scale', 1.))
                target = scales[mid]
                if abs(target - previous) > 1e-9:
                    module['motion_scale'] = target
                    changed = True
        current = next_plan
        if not changed:
            break

    report = {'converged': converged, 'rounds': rounds, 'limit_px': limit_px,
              'unresolved': unresolved}
    if converged:
        report['final_scales'] = {row['id']: row.get('motion_scale', 1.)
                                  for row in current['modules'] if 'motion_scale' in row}
    return current, report


def _measured_body_height(floor):
    if floor:
        value = floor.get('body_height_px')
        if value:
            return float(value)
    return None
