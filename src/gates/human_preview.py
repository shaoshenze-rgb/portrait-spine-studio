"""P4 visual review: only original-art fidelity and real independent motion are quality gates."""
import re

from src.gates.contact_motion import MIN_REVIEW_MOTION_GROUPS, original_rest_pass
from src.gates.motion_floor import LABELS
from src.gates.preview_diagnostics import primary_pressure_status

REVIEW_POLICY = 'original-rest-independent-motion-v1'
READY_LABEL = '已跑完，待用户审核'
_STUDIO_PAGE = re.compile(r'^http://127\.0\.0\.1(?::\d{1,5})?/\?(?:job|batch)=[A-Za-z0-9_-]{1,80}$')


def review_ready_label(page_url):
    """Return the handoff label only for an openable local Studio page."""
    if isinstance(page_url, str) and _STUDIO_PAGE.fullmatch(page_url.strip()):
        return READY_LABEL
    return None


def review_gates(diagnostics):
    motion = diagnostics.get('motion_floor') or {}
    grouping = motion.get('independent_motion_groups') or {}
    count = grouping.get('review_moving_count')
    return {'original_rest': original_rest_pass(diagnostics),
            'independent_motion': type(count) is int and count >= MIN_REVIEW_MOTION_GROUPS}


def has_contour_backing_limit(diagnostics):
    """Backing past the local limit blocks sign-off. A P4 advisory mark does not waive it."""
    backing = ((diagnostics.get('cleanup') or {}).get('contour_backing') or {})
    if not isinstance(backing, dict):
        return False
    return bool(backing.get('needs_review'))


def general_rig_review_gates(diagnostics, *, grip_failures):
    gates = review_gates(diagnostics)
    if grip_failures or (diagnostics.get('motion_floor') or {}).get('status') != 'pass':
        gates['independent_motion'] = False
    dynamic = diagnostics['dynamic_checks']
    pressure = primary_pressure_status(diagnostics.get('exposure_stress'))
    issues = {'local_layer_pixel_bleed', 'separated_soft_islands', 'duplicate_layer_silhouette', 'visible_layer_residue'}
    warnings = diagnostics['cleanup'].get('warnings', [])
    planted_tip = dynamic.get('planted_tip') or {}
    planted_tip_failed = any(record.get('passed') is False for record in planted_tip.values())
    gates.update(
        no_gaps=False if (dynamic['new_gap']['area_px'] or pressure == 'fail'
                          or planted_tip_failed
                          or has_contour_backing_limit(diagnostics)) else None,
        no_deformation=dynamic['rigid_max_singular_deviation'] < 1e-5,
        one_object_per_part=False if any(warning.get('code') in issues for warning in warnings) else None,
        # Boundary anchoring constrains motion. It cannot tell an authored hard edge
        # from a visible crop inside the picture, which both reviewers inspect.
        no_visible_effect_cut=None,
    )
    return gates


def review_warnings(diagnostics):
    motion = diagnostics.get('motion_floor') or {}
    lines = []
    for key, label in (('exposure_stress', '露底／硬接缝'), ('dynamic_silhouette_ghost', '动态重影')):
        pressure = diagnostics.get(key) or {}
        base = (pressure.get('levels') or {}).get('1.0x') or {}
        if primary_pressure_status(pressure) == 'fail' and base:
            lines.append(f'100% {label} {base["largest_region_px"]:,} px（参考线 {pressure["threshold_px"]:,}）')
    for key, item in (motion.get('categories') or {}).items():
        if item.get('status') == 'fail':
            lines.append(LABELS.get(key, key) + '动作低于官网基准')
    for item in motion.get('issues') or []:
        if item['code'] == 'required_motion_structure_missing':
            lines.append('R2 结构缺项：' + item['part'])
        elif item['code'] == 'independent_motion_groups_below_floor':
            lines.append('R2 独立组缺项：' + '、'.join(item['missing']))
        elif item['code'] in ('two_hand_grip_separated', 'invalid_grip_contract'):
            lines.append('双手握持关系需要复核')
    cleanup = diagnostics.get('cleanup') or {}
    for warning in cleanup.get('warnings') or []:
        code = warning.get('code')
        label = {'local_layer_pixel_bleed': '分层串色', 'separated_soft_islands': '软层断岛',
                 'duplicate_layer_silhouette': '疑似重复轮廓',
                 'visible_layer_residue': '可见残留待调整', 'canvas_original_rgb_drift': '拆层颜色偏差',
                 'unapproved_per_character_override': '存在未核对的单张覆盖'}.get(code, code)
        if label:
            lines.append(label)
    if diagnostics.get('loop_seam_max_diff', 0) > 2:
        lines.append('循环首尾有差异')
    if cleanup.get('missing_original_regions'):
        lines.append('主体覆盖待复核')
    if (diagnostics.get('dynamic_checks') or {}).get('rigid_max_singular_deviation', 0) >= 1e-5:
        lines.append('刚体保形待复核')
    return list(dict.fromkeys(lines))
