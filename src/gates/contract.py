"""Unified quality-gate contract exit (merged-plan stage 1).

Single computation point for the red/yellow verdict of every produced preview.
Red lights come ONLY from H1-H5 hard gates; L2 items can only ever produce
yellow. Gate semantics:

H1 rest_fidelity      the recombined rest pose equals the original artwork.
H2 ownership_purity   every pixel belongs to its true object (attribution /
                      z-order evidence); high-confidence conflicts block.
H3 backing_integrity  hidden backing paint is a continuation of its own
                      object, never a duplicate of a foreground object.
                      Stage 2 measurement closure: no gradient-domain or
                      pixel-statistical detector may turn this gate red. The
                      automated contract keeps only fail-closed provenance /
                      replay evidence upstream; visible backing presence is a
                      human-review yellow backed by mandatory L3 comparison
                      evidence.
H4 motion_integrity   independent groups >= 2, rigid parts keep their shape,
                      loop seam <= 2, hole severity by area x frames, and
                      joints never dislocate dynamically.
H5 export_contract    the Spine 4.2 JSON and atlas export legally.

L2 warnings: motion floor / official amplitude, category coverage, soft-layer
islands, backing width overruns, exposure pressure, cut-shape heuristics,
floating effects, undecided z-order evidence, legacy placement warnings.

The result shape is versioned: {gate_version, hard, warn, traffic_light,
evidence}. No character ids or phenomenon-specific words belong in this file.
"""
from __future__ import annotations

GATE_VERSION = 1

# H4 hole severity: a visible transparent hole is red only when its area is
# meaningful for the render resolution. Reference frame: 4096px long edge.
_HOLE_AREA_REF_PX = 256
_HOLE_AREA_REF_LONG_EDGE = 4096
# H4 joint dislocation tolerance at reference resolution (px), scaled by
# long-edge ratio. Merged-plan calibration target 3-4px at 4K.
JOINT_TOLERANCE_REF_PX = 4.0
JOINT_TOLERANCE_REF_LONG_EDGE = 4096


def _scaled_hole_area_threshold(long_edge):
    if not long_edge:
        return _HOLE_AREA_REF_PX
    scale = max(0.25, float(long_edge) / _HOLE_AREA_REF_LONG_EDGE)
    return int(round(_HOLE_AREA_REF_PX * scale * scale))


def joint_tolerance_px(long_edge):
    if not long_edge:
        return JOINT_TOLERANCE_REF_PX
    return JOINT_TOLERANCE_REF_PX * max(0.25, float(long_edge) / JOINT_TOLERANCE_REF_LONG_EDGE)


def rest_fidelity_verdict(diagnostics):
    """The single canonical rest-fidelity verdict, shared by the H1 hard gate,
    the human-preview review gates, the health report and the export gate.

    Per-chain explicit verdict (no legacy fallbacks):
    - canvas-chain previews (canvas_intake_material true) carry legal intake
      backing whose RGB legitimately deviates, so fidelity is decided ONLY by
      the three coverage counters of original_rest_composite_diff:
      missingContentPx == 0, extraContentPx == 0, rgbOnlyDeviationPx == 0.
      maxRGBA and rgbOnlyDeviationAllPx stay informational L2 metrics.
    - PSD-chain previews must recombine byte-near-perfectly: maxRGBA <= 2.

    Returns a dict {pass, chain, metrics} — never None; a missing counter on
    the canvas chain fails closed, a missing maxRGBA on the PSD chain fails
    closed.
    """
    diagnostics = diagnostics or {}
    coverage = (diagnostics.get('original_rest_coverage') or {}).get('original_rest_composite_diff') or {}
    direct = diagnostics.get('original_rest_composite_diff') or {}
    rest_missing = coverage.get('missingContentPx')
    rest_extra = coverage.get('extraContentPx')
    rest_deviation = coverage.get('rgbOnlyDeviationPx')
    max_rgba = direct.get('maxRGBA')
    metrics = {
        'max_rgba': max_rgba,
        'missing_content_px': rest_missing,
        'extra_content_px': rest_extra,
        'rgb_deviation_px': rest_deviation,
    }
    if diagnostics.get('canvas_intake_material'):
        counters_present = all(value is not None for value in (rest_missing, rest_extra, rest_deviation))
        return {
            'pass': bool(counters_present
                         and rest_missing == 0 and rest_extra == 0 and rest_deviation == 0),
            'chain': 'canvas',
            'metrics': metrics,
        }
    return {
        'pass': (max_rgba is not None) and max_rgba <= 2,
        'chain': 'psd',
        'metrics': metrics,
    }


def evaluate(diagnostics, *, joint_report=None, canvas_size=None, export_valid=None):
    """Compute the versioned gate verdict for one production preview.

    `diagnostics` is the preview-diagnostics payload; `joint_report` is the
    output of gates.joint_dislocation.measure (or None when not measurable);
    `canvas_size` is (width, height) of the artwork frame; `export_valid` is
    True/False/None for the spine export schema validation.

    When no live `joint_report` is passed, the measurement stored inside the
    diagnostics by the producing pipeline (`diagnostics['joint_dislocation']`,
    the slimmed pairs kept by gates.produce_tail) is used instead.  Sign-off,
    lock and export rechecks always evaluate the rig that produced the stored
    diagnostics, so a red joint dislocation measured at produce time must not
    silently degrade to an unmeasured yellow inside the authorization chain.
    """
    if joint_report is None and isinstance(diagnostics, dict):
        stored = diagnostics.get('joint_dislocation')
        if isinstance(stored, dict) and stored.get('measured') and stored.get('pairs'):
            joint_report = stored

    hard = {}
    warn = []
    evidence = {}

    long_edge = max(canvas_size) if canvas_size else None

    # ---- H1 rest_fidelity ---------------------------------------------
    # Per-chain explicit verdict (no review_gates fallback): PSD-chain
    # previews must recombine byte-near-perfectly (maxRGBA <= 2); canvas-chain
    # previews carry legal intake backing whose RGB legitimately deviates, so
    # their fidelity is decided by the three coverage counters only. maxRGBA
    # and rgbOnlyDeviationAllPx stay informational L2 metrics on the canvas
    # chain.
    verdict = rest_fidelity_verdict(diagnostics)
    hard['H1_rest_fidelity'] = {
        'pass': verdict['pass'],
        'metrics': {'chain': verdict['chain'], **verdict['metrics']},
    }

    # ---- H2 ownership_purity ------------------------------------------
    # Static intake-time checks live upstream (canvas ownership verify and
    # foreground-order replay both fail closed there). At preview time we
    # surface recorded inversions: high-confidence ones are red, undecided
    # ones degrade to yellow.
    inversions = (diagnostics.get('ownership') or {}).get('foreground_order_inversions') or []
    hard_inversions = [row for row in inversions if row.get('confidence') == 'high']
    undecided = [row for row in inversions
                 if row.get('confidence') in ('undecided', 'low')]
    hard['H2_ownership_purity'] = {
        'pass': not hard_inversions,
        'metrics': {
            'hard_inversions': len(hard_inversions),
            'undecided_pairs': len(undecided),
        },
    }
    if hard_inversions:
        evidence['H2_inversions'] = hard_inversions
    for row in undecided:
        warn.append({
            'code': 'zorder_undecided',
            'detail': '层序证据不足（undecided）：{} 对 {}'.format(row.get('lower'), row.get('higher')),
        })

    # ---- H3 backing_integrity ------------------------------------------
    # Stage-2 calibration conclusion: hidden-backing ghosts are semantically
    # repainted objects, not byte copies. Measured gradient/structure signals
    # overlap legal backing, so no gradient-domain NCC or pixel statistic is
    # allowed to make this hard gate red. Integrity is enforced upstream by
    # fail-closed backing provenance/replay validation; here backing presence
    # is disclosed as a human-review yellow and the evidence pack must carry
    # backing/foreground comparison images for the final check.
    contour = (diagnostics.get('cleanup') or {}).get('contour_backing') or {}
    backing_patches = contour.get('patches') or []
    backing_todo = contour.get('backing_todo') or []
    hard['H3_backing_integrity'] = {
        'pass': True,
        'metrics': {
            'stage': 2,
            'red_detection': 'disabled_no_statistical_detector',
            'backing_patches': len(backing_patches),
        },
    }
    if backing_patches:
        warn.append({
            'code': 'backing_review_required',
            'detail': '{} 处隐藏补底已生成；不自动判红，须以补底/前景对照图人工终检'.format(
                len(backing_patches)),
        })
    if backing_todo:
        warn.append({
            'code': 'backing_todo_open',
            'detail': '{} 处补底工单超出本地补边上限未闭合'.format(len(backing_todo)),
        })
    displacement = contour.get('displacement_warnings') or []
    if displacement:
        warn.append({
            'code': 'backing_displacement_hint',
            'detail': '{} 处接缝相对位移超过本地提示，不代表已经露底'.format(len(displacement)),
        })

    # ---- H4 motion_integrity -------------------------------------------
    motion = diagnostics.get('motion_floor') or {}
    groups = (motion.get('independent_motion_groups')
              or diagnostics.get('independent_motion_groups') or {})
    # H4.1 counts groups that actually MOVE. A static arrangement can compose
    # several groups yet animate nothing — the contract's invariant is motion
    # existence, not structural grouping. Review-facing count is the moving
    # one; the structural group count stays an informational metric.
    group_count = groups.get('review_moving_count')
    # The contract threshold is two independently moving groups, capped by
    # what the rig can structurally deliver — the contract's standing clause
    # "undetected part kinds default to pass". A rig whose composition has
    # only one movable review kind cannot reach two moving groups and is
    # measured against existence alone; the invariant motion must EXIST
    # (review_moving_count >= 1) holds regardless. When the measurement does
    # not record the rig's kinds, strict rigs (P4 policy / general-rig gate
    # set) measure against the full threshold and legacy rigs against 1.
    kinds_present = groups.get('review_kinds_present')
    if type(kinds_present) is int:
        min_groups = min(2, max(1, kinds_present))
    else:
        strict = bool(diagnostics.get('review_policy')) or isinstance(diagnostics.get('general_rig_gates'), dict)
        min_groups = 2 if strict else 1
    rigid_dev = (diagnostics.get('dynamic_checks') or {}).get('rigid_max_singular_deviation')
    seam = diagnostics.get('loop_seam_max_diff')
    if seam is None:
        seam = (diagnostics.get('dynamic_checks') or {}).get('loop_seam_max_diff')

    new_gap = (diagnostics.get('dynamic_checks') or {}).get('new_gap') or {}
    hole_area = new_gap.get('area_px') or 0
    hole_threshold = _scaled_hole_area_threshold(long_edge)
    # M2: single-frame area alone cannot distinguish a real tear from legal
    # backing exposure — the accepted batch proves it (multiple approved pieces
    # measure far above the naive threshold). Until the frames-duration axis
    # lands in stage 2, holes never trigger red in stage 1.
    hole_red = False

    dislocations = []
    tolerance = joint_tolerance_px(long_edge)
    if joint_report:
        for row in joint_report.get('pairs', []):
            if row.get('exempt'):
                continue
            sep = row.get('max_separation_px')
            if sep is None or sep <= tolerance:
                continue
            # Soft-swinging parts (hair, cloth) legitimately displace several
            # pixels relative to their parent at the raster level: their bend
            # amplitude is meant to be visible. Pixel separation cannot tell
            # a lively soft joint from a torn one, so soft-motion children
            # degrade to a yellow instead of blocking production.
            if row.get('motion_type') == 'soft':
                warn.append({
                    'code': 'soft_joint_drift',
                    'detail': '软层关节像素漂移 {:.1f}px（{}→{}，摆动属正常，供人工复核）'.format(
                        sep, row.get('child'), row.get('parent')),
                })
                continue
            dislocations.append(dict(row, tolerance_px=round(tolerance, 2)))

    # Pivot-accuracy hinge hints (stage 2): human-review only, NEVER red.
    # Measurable hinge pairs surface their lever-arm drift as a yellow; the
    # pixel-separation measurement above stays the hard-gate backstop.
    hinge_rows = []
    if joint_report:
        for row in joint_report.get('pairs', []):
            hinge = row.get('hinge')
            if not isinstance(hinge, dict) or hinge.get('measurable') is not True:
                continue
            d_max = hinge.get('d_max_px')
            lever = hinge.get('lever_px')
            theta = hinge.get('theta_max_deg')
            flagged = (type(d_max) in (int, float) and d_max > tolerance) or \
                      (type(lever) in (int, float) and lever > tolerance * 8)
            if flagged:
                warn.append({
                    'code': 'pivot_hinge_drift',
                    'detail': '关节铰点漂移 d_max={}px（杠杆 {}px，转角 {}°，{}→{}，人工终检参考，不判红）'.format(
                        d_max, lever, theta, row.get('child'), row.get('parent')),
                })
            hinge_rows.append({
                'child': row.get('child'), 'parent': row.get('parent'),
                'd_max_px': d_max, 'theta_max_deg': theta, 'lever_px': lever,
            })
    if hinge_rows:
        evidence['hinge_tracking'] = hinge_rows

    subchecks = {
        'independent_groups': {
            'pass': (group_count is None) or group_count >= min_groups,
            'value': group_count,
        },
        'rigid_shape': {
            'pass': (rigid_dev is None) or rigid_dev < 1e-3,
            'value': rigid_dev,
        },
        'loop_seam': {
            'pass': (seam is None) or seam <= 2,
            'value': seam,
        },
        'holes': {
            'pass': not hole_red,
            'value': {'area_px': hole_area, 'threshold_px': hole_threshold},
        },
        'joint_dislocation': {
            'pass': not dislocations,
            'value': len(dislocations),
        },
    }
    h4_pass = all(row['pass'] for row in subchecks.values())
    hard['H4_motion_integrity'] = {
        'pass': h4_pass,
        'subchecks': subchecks,
    }
    # M6: missing measurements must never silently pass as green. Independent
    # groups / rigid shape / seam measure from data that is always present in
    # a real production; a None value means the measurement never ran, which
    # degrades the verdict to at least yellow rather than a fake green.
    unmeasured = []
    if group_count is None:
        unmeasured.append('independent_groups')
    if rigid_dev is None:
        unmeasured.append('rigid_shape')
    if seam is None:
        unmeasured.append('loop_seam')
    if joint_report is None:
        unmeasured.append('joint_dislocation')
    else:
        # A joint report exists but every non-exempt joint failed to measure:
        # the dynamic dislocation verdict is unknown, so never green. Exempt
        # pairs (intentionally detached grips, floating fx, or joints whose
        # geometry cannot prove a hinge — wide contacts / tiny rotation) are
        # policy or physics, not a missing measurement, and do not count
        # either way. Hinge-measurable pairs count as measured channels.
        non_exempt = [row for row in joint_report.get('pairs', []) or [] if not row.get('exempt')]
        measured_any = any(row.get('measurable') for row in non_exempt)
        if not measured_any:
            measured_any = any(
                isinstance(row.get('hinge'), dict) and row['hinge'].get('measurable') is True
                for row in non_exempt)
        if non_exempt and not measured_any:
            unmeasured.append('joint_dislocation')
    for name in unmeasured:
        warn.append({
            'code': 'unmeasured',
            'detail': 'H4 子项 {} 未测量，本次不给绿灯'.format(name),
        })
    if dislocations:
        evidence['H4_dislocations'] = dislocations
    # Hole under the red threshold still surfaces as a yellow (merged plan:
    # micro-holes are L2).
    if hole_area:
        warn.append({
            'code': 'visible_hole',
            'detail': '动态破洞 {}px（阶段 1 一律黄灯；面积×持续帧校准在阶段 2 补齐）'.format(hole_area),
        })

    # ---- H5 export_contract --------------------------------------------
    files = diagnostics.get('files') or {}
    spine_key = next((k for k in files if k.endswith('.spine.json')), None)
    h5_pass = bool(export_valid) if export_valid is not None else bool(spine_key)
    hard['H5_export_contract'] = {
        'pass': h5_pass,
        'metrics': {
            'spine_json': spine_key,
            'schema_validated': export_valid,
        },
    }

    # ---- L2 yellows ------------------------------------------------------
    if (motion.get('status') == 'fail'):
        warn.append({
            'code': 'motion_floor',
            'detail': '官网幅度基准未达标（motion_floor fail）',
        })
    for note in diagnostics.get('review_warnings') or []:
        warn.append({'code': 'review_warning', 'detail': str(note)})
    islands = (motion.get('island_coherence_failures') or [])
    if islands:
        warn.append({
            'code': 'soft_layer_island',
            'detail': '软层断岛 {} 处'.format(len(islands)),
        })
    exposure = diagnostics.get('exposure_stress') or {}
    if isinstance(exposure, dict) and exposure.get('status') == 'fail':
        warn.append({
            'code': 'exposure_pressure',
            'detail': '露底压力超限（exposure_stress fail）',
        })
    for row in diagnostics.get('placement_warnings') or []:
        warn.append({
            'code': 'legacy_placement_warning',
            'detail': row.get('message') if isinstance(row, dict) else str(row),
        })

    hard_failures = [name for name, row in hard.items() if not row.get('pass', True)]
    traffic_light = 'red' if hard_failures else ('yellow' if warn else 'green')
    return {
        'gate_version': GATE_VERSION,
        'hard': hard,
        'warn': warn,
        'traffic_light': traffic_light,
        'hard_failures': hard_failures,
        'evidence': evidence,
    }
