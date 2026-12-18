"""P4 visual review: only original-art fidelity and real independent motion are quality gates."""
import re

from src.gates.contact_motion import MIN_REVIEW_MOTION_GROUPS, original_rest_pass
from src.gates.motion_floor import LABELS
from src.gates.p4_batch import P4_REVIEW_POLICY
from src.gates.preview_diagnostics import primary_pressure_status

REVIEW_POLICY = 'original-rest-independent-motion-v1'
READY_LABEL = '已跑完，待用户审核'
_STUDIO_PAGE = re.compile(r'^http://127\.0\.0\.1(?::\d{1,5})?/\?(?:job|batch)=[A-Za-z0-9_-]{1,80}$')
GENERAL_RIG_GATE_KEYS = ('original_rest', 'independent_motion', 'no_gaps',
                         'no_deformation', 'one_object_per_part', 'no_visible_effect_cut')
REVIEW_GATE_KEYS = ('original_rest', 'independent_motion')


def review_ready_label(page_url):
    """Return the handoff label only for an openable local Studio page."""
    if isinstance(page_url, str) and _STUDIO_PAGE.fullmatch(page_url.strip()):
        return READY_LABEL
    return None


def validate_signoff_gate_evidence(diagnostics, *, general_rig_contract=False):
    """Fail-closed validation for signoff, lock and export mutation paths.

    Returns None when the job may proceed; returns a Chinese rejection reason
    otherwise. Lenient preview-time artifacts must never slip through: a P4
    pending-review or unknown review policy, missing gate keys, an incomplete
    key set, or any non-boolean value all reject. Manual-review gates
    legitimately hold None until the two recorded reviewers resolve them, so
    None is a valid value, never a pass.

    general_rig_contract is the authoritative fact read from the current
    rig-build-report.json moduleContract (never from the caller-editable
    diagnostics): when the contract declares a general rig, scrubbing both
    review_policy and general_rig_gates from the diagnostics can no longer
    disguise the job as a legacy canvas preview — the six-gate evidence is
    mandatory. Recomputation belongs to a separate change; this only refuses.
    """
    diagnostics = diagnostics or {}
    policy = diagnostics.get('review_policy')
    # A P4 or unknown policy can continue only after the trusted general-rig
    # contract has already produced the six gates. Otherwise it still refuses.
    if not general_rig_contract and policy == P4_REVIEW_POLICY:
        return '诊断为 P4 待审核批次产物，不能直接签收、锁定或导出'
    if not general_rig_contract and policy not in (None, REVIEW_POLICY):
        return '诊断带有未知审核策略，不能签收、锁定或导出'
    if not general_rig_contract:
        if policy == REVIEW_POLICY:
            gates = diagnostics.get('review_gates')
            if not isinstance(gates, dict) or sorted(gates.keys()) != sorted(REVIEW_GATE_KEYS):
                return '动作底线诊断缺少完整的双门证据，不能签收、锁定或导出'
            # Shape validation only: gate VALUES are no longer adjudicated by
            # this legacy evidence check. Pass/fail is decided exactly once —
            # by the canonical H1-H5 contract verdict (hard_check_failures) —
            # so export and the gate contract share one judgment and nothing
            # blocks twice under two different calibers.
            for key, value in gates.items():
                if type(value) is not bool and value is not None:
                    return '动作底线门 {} 的证据值非法，不能签收、锁定或导出'.format(key)
        return None
    gates = diagnostics.get('general_rig_gates')
    if not isinstance(gates, dict):
        return '通用拆绑诊断缺少六项硬门证据，不能签收、锁定或导出'
    if sorted(gates.keys()) != sorted(GENERAL_RIG_GATE_KEYS):
        return '通用拆绑硬门键集不完整或被改动，不能签收、锁定或导出'
    for key, value in gates.items():
        if type(value) is not bool and value is not None:
            return '硬门 {} 的证据值非法，不能签收、锁定或导出'.format(key)
    return None


def rest_fidelity_pass(diagnostics):
    """One rest verdict for generation, remeasure, sign-off and export.

    Delegates to the canonical per-chain verdict in gates.contract — the
    export gate and the H1 hard gate share exactly this one function, so a
    canvas-chain preview is never blocked by its informational maxRGBA while
    its coverage counters are clean, and a PSD-chain preview keeps strict
    byte-exactness."""
    from src.gates.contract import rest_fidelity_verdict
    return rest_fidelity_verdict(diagnostics)['pass']


def review_gates(diagnostics):
    motion = diagnostics.get('motion_floor') or {}
    grouping = motion.get('independent_motion_groups') or {}
    count = grouping.get('review_moving_count')
    return {'original_rest': rest_fidelity_pass(diagnostics),
            'independent_motion': type(count) is int and count >= MIN_REVIEW_MOTION_GROUPS}


def has_contour_backing_limit(diagnostics):
    """Strict backing-limit check for signoff, lock and export. Advisory mode
    only exists while a P4 preview is being generated; it must never exempt a
    stored report here, so this function deliberately ignores any advisory
    marker in the diagnostics."""
    contour = (diagnostics.get('cleanup') or {}).get('contour_backing') or {}
    if not isinstance(contour, dict):
        return False
    return bool(contour.get('needs_review'))


def contour_backing_rejected(diagnostics):
    return bool(((diagnostics.get('cleanup') or {}).get('contour_backing') or {}).get('rejected'))


def is_p4_pending_review(diagnostics):
    return diagnostics.get('review_policy') == P4_REVIEW_POLICY


def contour_backing_advisory_lines(diagnostics):
    contour = (diagnostics.get('cleanup') or {}).get('contour_backing') or {}
    if not contour.get('advisory') or not is_p4_pending_review(diagnostics):
        return []
    lines = []
    for row in contour.get('needs_review') or []:
        bbox = row.get('contact_bbox')
        where = '' if not bbox else ' @[{}, {}, {}, {}]'.format(*bbox)
        lines.append('提示级露底：{} 在 {} 下需补底 {} px{}（超出本地上限 {} px，未补画，问题明细见 '
                     'contour-backing/limit-report.json）'.format(
                         row.get('rear'), row.get('front'), row.get('required_width_px'),
                         where, contour.get('limit_px')))
    for row in contour.get('displacement_warnings') or []:
        bbox = row.get('contact_bbox')
        where = '' if not bbox else ' @[{}, {}, {}, {}]'.format(*bbox)
        lines.append('位移提示：{} 在 {} 下相对位移 {} px{}（仅提示，不代表已经露底，不阻塞预览）'.format(
                         row.get('rear'), row.get('front'), row.get('required_width_px'), where))
    return lines


def general_rig_review_gates(diagnostics, *, grip_failures):
    gates = review_gates(diagnostics)
    if grip_failures or (diagnostics.get('motion_floor') or {}).get('status') != 'pass':
        gates['independent_motion'] = False
    dynamic = diagnostics['dynamic_checks']
    pressure = primary_pressure_status(diagnostics.get('exposure_stress'))
    issues = {'local_layer_pixel_bleed', 'duplicate_layer_silhouette', 'visible_layer_residue'}
    warnings = diagnostics['cleanup'].get('warnings', [])
    planted_tip = dynamic.get('planted_tip') or {}
    planted_tip_failed = any(record.get('passed') is False for record in planted_tip.values())
    # One object per part is judged by measured motion, not by counting
    # disconnected alpha islands: the original art legitimately occludes one
    # cloth into several islands, and the same-island verdict comes from the
    # coherence measurement on rendered frames (frozen islands or diverging
    # rim vertices). Pixel bleed, duplicate silhouettes and residue keep
    # their warning-based verdicts unchanged.
    coherence_failures = (diagnostics.get('motion_floor') or {}).get('island_coherence_failures') or []
    gates.update(
        no_gaps=False if (dynamic['new_gap']['area_px'] or pressure == 'fail'
                          or planted_tip_failed
                          or has_contour_backing_limit(diagnostics)) else None,
        no_deformation=dynamic['rigid_max_singular_deviation'] < 1e-5,
        one_object_per_part=False if (coherence_failures or any(warning.get('code') in issues for warning in warnings)) else None,
        # Boundary anchoring constrains motion. It cannot tell an authored hard edge
        # from a visible crop inside the picture, which both reviewers inspect.
        no_visible_effect_cut=None,
    )
    return gates


def review_warnings(diagnostics):
    motion = diagnostics.get('motion_floor') or {}
    lines = []
    if contour_backing_rejected(diagnostics):
        lines.append('轮廓补底被拒收：{}'.format(
            ((diagnostics.get('cleanup') or {}).get('contour_backing') or {}).get('rejected')))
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
    for advisory in motion.get('island_phase_advisories') or []:
        lines.append('遮挡分隔布岛疑似反相摆动：{} 第 {} 岛相位一致性 {:.2f}（提示线 {}，需双人复核确认是否同一块布）'.format(
            advisory['piece'], advisory['island'], advisory['phase_coherence'], advisory['threshold']))
    lines.extend(dynamic_gap_lines(diagnostics))
    lines.extend(planted_tip_lines(diagnostics))
    lines.extend(contour_backing_advisory_lines(diagnostics))
    return list(dict.fromkeys(lines))


def dynamic_gap_lines(diagnostics):
    """Per-portrait note for newly opened enclosed holes: part area, frame time
    and exact pixel bbox so the reviewer can jump straight to the problem."""
    gap = ((diagnostics.get('dynamic_checks') or {}).get('new_gap')) or {}
    area = gap.get('area_px') or 0
    if not area:
        return []
    bbox = gap.get('bbox')
    where = '' if not bbox else ' @[{}, {}, {}, {}]'.format(*bbox)
    return ['动态新洞：{} px{}（t={}s，封闭透明缺口）'.format(area, where, gap.get('time'))]


def planted_tip_lines(diagnostics):
    """Per-portrait note for planted-weapon tip failures: which module, worst
    drift against its limit, and at what time it happened."""
    planted = ((diagnostics.get('dynamic_checks') or {}).get('planted_tip')) or {}
    lines = []
    for module_id, record in sorted(planted.items()):
        if record.get('passed') is not False:
            continue
        measured = record.get('measuredPieces') or []
        missing = sorted(set(record.get('pieces') or []) - set(measured))
        detail = ''
        if missing:
            detail = '，未钉死件 {}'.format('、'.join(missing))
        lines.append('接地武器钉尖失效：{} 最大漂移 {:.2f} px（上限 {:.2f}，t={}s{}）'.format(
            module_id, record.get('maxTipDriftPx') or 0., record.get('limitPx') or 0.5,
            record.get('time'), detail))
    return lines
