"""Re-measure the current rig at sign-off. A failure never writes the sign-off file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

GATE_LABELS = {
    'original_rest': '静帧保留原画',
    'independent_motion': '存在独立动作',
    'no_gaps': '全程无透明洞或裂缝',
    'no_deformation': '硬件和常规部件保形',
    'one_object_per_part': '部件独立且无碎片',
    'no_visible_effect_cut': '画面内无特效切口',
}
_OBJECT_CODES = {'local_layer_pixel_bleed', 'separated_soft_islands', 'duplicate_layer_silhouette', 'visible_layer_residue'}


def _location(detail, **extra):
    row = {'detail': detail}
    row.update({key: value for key, value in extra.items() if value is not None})
    return row


def hard_check_digest(diagnostics: dict) -> str:
    payload = {
        'general_rig_gates': diagnostics.get('general_rig_gates'),
        'review_gates': diagnostics.get('review_gates'),
        'motion_floor_status': (diagnostics.get('motion_floor') or {}).get('status'),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def _strict_review_policy(diagnostics: dict) -> bool:
    """P4 and any unknown review policy must use the six-gate contract."""
    from src.gates.human_preview import REVIEW_POLICY
    policy = diagnostics.get('review_policy', None)
    return policy not in (None, REVIEW_POLICY)


def hard_check_failures(diagnostics: dict) -> list:
    strict = _strict_review_policy(diagnostics)
    gates = diagnostics.get('general_rig_gates')
    if strict and (not isinstance(gates, dict) or any(key not in gates for key in _GENERAL_GATES)):
        return [{
            'gate': 'general_rig_gates',
            'label': '六项硬门槛不完整',
            'locations': [_location('合同未能重算完整六门')],
        }]
    if not isinstance(gates, dict):
        gates = diagnostics.get('review_gates') if isinstance(diagnostics.get('review_gates'), dict) else {}
    failures = []
    for key, value in gates.items():
        if value is False or (strict and value is not True):
            pass
        else:
            continue
        failures.append({
            'gate': key,
            'label': GATE_LABELS.get(key, key),
            'locations': _locations(diagnostics, key)[:4],
        })
    return failures


def format_hard_check_failure(failures: list) -> str:
    lines = ['硬检查未通过，未写入签收。']
    for item in failures:
        places = []
        for location in item.get('locations') or []:
            bits = [location.get('detail') or '']
            if location.get('part'):
                bits.append('部件 ' + str(location['part']))
            if location.get('time') is not None:
                bits.append(f"t={location['time']}s")
            if location.get('bbox') is not None:
                bits.append('区域 ' + str(location['bbox']))
            places.append('，'.join(bit for bit in bits if bit))
        suffix = '；'.join(places) if places else '见当前预览诊断'
        lines.append(f"- {item.get('label') or item.get('gate')}：{suffix}")
    return '\n'.join(lines)


def _locations(diagnostics: dict, gate: str) -> list:
    dynamic = diagnostics.get('dynamic_checks') or {}
    cleanup = diagnostics.get('cleanup') or {}
    rows = []
    if gate == 'no_gaps':
        gap = dynamic.get('new_gap') or {}
        if gap.get('area_px'):
            rows.append(_location(f"新裂缝 {gap['area_px']} px", time=gap.get('time'), bbox=gap.get('bbox')))
        level = ((diagnostics.get('exposure_stress') or {}).get('levels') or {}).get('1.0x') or {}
        for frame in (level.get('frames') or [])[:1]:
            region = (frame.get('regions') or [{}])[0]
            rows.append(_location('100% 露底', time=frame.get('time'), bbox=region.get('bbox'),
                                  part='、'.join(region.get('layers') or []) or None))
        for name, record in (dynamic.get('planted_tip') or {}).items():
            if isinstance(record, dict) and record.get('passed') is False:
                rows.append(_location('接地尖端离开地面', part=name, time=record.get('time'), bbox=record.get('bbox')))
        for pair in ((cleanup.get('contour_backing') or {}).get('needs_review') or [])[:2]:
            if isinstance(pair, dict):
                rows.append(_location('轮廓补底超限', part=f"{pair.get('rear')} / {pair.get('front')}"))
    elif gate == 'one_object_per_part':
        for warning in cleanup.get('warnings') or []:
            if warning.get('code') not in _OBJECT_CODES:
                continue
            island = (warning.get('islands') or [{}])[0]
            rows.append(_location(warning.get('code') or '部件不独立', part=warning.get('layer'),
                                  bbox=island.get('bbox') if isinstance(island, dict) else None))
    elif gate == 'no_deformation':
        where = dynamic.get('rigid_max_singular_where') or {}
        rows.append(_location(f"刚体形变 {dynamic.get('rigid_max_singular_deviation')}",
                              part=where.get('part'), time=where.get('time'), bbox=where.get('bbox')))
    elif gate == 'original_rest':
        diff = diagnostics.get('original_rest_composite_diff') or {}
        rows.append(_location(f"静帧差 {diff.get('maxRGBA')}", bbox=diff.get('bbox')))
    elif gate == 'independent_motion':
        floor = diagnostics.get('motion_floor') or {}
        for issue in (floor.get('issues') or [])[:3]:
            if isinstance(issue, dict):
                rows.append(_location(issue.get('code') or '动作不足', part=issue.get('part') or issue.get('module')))
        if not rows:
            rows.append(_location('独立动作不足或握持关系未通过', detail_status=floor.get('status')))
    elif gate == 'no_visible_effect_cut':
        seams = dynamic.get('material_seams') or []
        seam = next((item for item in seams if isinstance(item, dict) and any(
            'effect' in str(name).lower() or 'flame' in str(name).lower() or 'fx' in str(name).lower()
            for name in item.get('pair') or [])), None)
        if seam is None and seams and isinstance(seams[0], dict):
            seam = seams[0]
        rows.append(_location('画面内特效切口',
                              part='、'.join(seam.get('pair') or []) if seam else None,
                              time=seam.get('time') if seam else None,
                              bbox=seam.get('bbox') if seam else None,
                              screenshot='seam-worst-crops.jpg'))
    return rows


_GENERAL_GATES = (
    'original_rest', 'independent_motion', 'no_gaps', 'no_deformation',
    'one_object_per_part', 'no_visible_effect_cut',
)


def require_p4_batch_identity(report: dict, spec: dict, material: dict) -> bool:
    """Return whether this rig is a manifest-backed P4 portrait.

    Identity comes from the roster and the original-art digest, never from a
    diagnostic policy field. A roster character with the wrong art, a general
    rig that is not actually general, or a build report that disagrees with
    the rig spec all fail closed.
    """
    from src.gates.p4_batch import is_p4_review_character, verify_p4_material
    character = report.get('character') or spec.get('character')
    if spec.get('character') and report.get('character') and spec.get('character') != report.get('character'):
        raise ValueError('骨骼报告与规格的角色不一致。')
    if not is_p4_review_character(character):
        return False
    verify_p4_material(character, (material or {}).get('originalSourceSHA256'))
    report_contract = report.get('moduleContract') if isinstance(report.get('moduleContract'), dict) else {}
    spec_contract = spec.get('moduleContract') if isinstance(spec.get('moduleContract'), dict) else {}
    if report_contract.get('generalRig') is not True or spec_contract.get('generalRig') is not True:
        raise ValueError('P4 批次必须使用 generalRig 为真的合同。')
    report_ids = sorted(row.get('id') for row in report_contract.get('modules') or [] if isinstance(row, dict))
    spec_ids = sorted(row.get('id') for row in spec_contract.get('modules') or [] if isinstance(row, dict))
    if (report_ids != spec_ids
            or report_contract.get('originalSourceSHA256') != spec_contract.get('originalSourceSHA256')):
        raise ValueError('骨骼报告与规格不一致。')
    return True


def apply_gate_contract(report: dict, diagnostics: dict) -> None:
    """Choose the full gate set from the current rig contract. Missing keys fail closed."""
    contract = report.get('moduleContract') if isinstance(report, dict) else None
    if not isinstance(contract, dict):
        raise ValueError('骨骼构建报告缺少门禁合同。')
    if 'generalRig' not in contract or type(contract.get('generalRig')) is not bool:
        raise ValueError('门禁合同缺少有效的 generalRig。')
    general = contract['generalRig']
    dynamic = diagnostics.get('dynamic_checks') if isinstance(diagnostics.get('dynamic_checks'), dict) else None
    if dynamic is None or 'new_gap' not in dynamic or 'rigid_max_singular_deviation' not in dynamic:
        raise ValueError('硬检查缺少裂缝或保形测量。')
    if not isinstance(diagnostics.get('motion_floor'), dict) or 'status' not in diagnostics['motion_floor']:
        raise ValueError('硬检查缺少当前动作底线。')
    strict = _strict_review_policy(diagnostics)
    if general or strict:
        from src.gates.human_preview import general_rig_review_gates
        gates = general_rig_review_gates(diagnostics, grip_failures=report.get('gripFailures'))
        groups = (diagnostics.get('motion_floor') or {}).get('independent_motion_groups') or {}
        count = groups.get('review_moving_count')
        if type(count) is int and count < 1:
            gates['independent_motion'] = False
        if any(key not in gates for key in _GENERAL_GATES):
            raise ValueError('六项硬门槛不完整。')
        diagnostics['general_rig_gates'] = gates
        if strict:
            diagnostics.pop('review_gates', None)
    else:
        diagnostics.pop('general_rig_gates', None)
        from src.gates.human_preview import review_gates, review_warnings
        gates = review_gates(diagnostics)
        if 'original_rest' not in gates or 'independent_motion' not in gates:
            raise ValueError('审核硬门槛不完整。')
        groups = (diagnostics.get('motion_floor') or {}).get('independent_motion_groups') or {}
        count = groups.get('review_moving_count')
        # Portrait category coverage is a P4 floor. Other previews still cannot
        # be signed off when the current rig has no moving group.
        if (not diagnostics.get('review_policy') and type(count) is int and count >= 1
                and gates.get('independent_motion') is False):
            gates['independent_motion'] = True
        diagnostics['review_gates'] = gates
        if diagnostics.get('review_policy'):
            diagnostics['review_warnings'] = review_warnings(diagnostics)


def remeasure_canvas_diagnostics(canvas_output: Path, base: dict | None = None) -> dict:
    """Measure the rig that is on disk now. Does not create a sign-off record."""
    out = Path(canvas_output)
    if isinstance(base, dict):
        diagnostics = json.loads(json.dumps(base))
    else:
        diagnostics = json.loads((out / 'preview-diagnostics.json').read_text(encoding='utf-8'))
    if not isinstance(diagnostics, dict):
        raise ValueError('当前预览诊断无法读取。')
    diagnostics.pop('advisory', None)
    rig_dir = out / 'rig'
    from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba
    from src.gates.preview_diagnostics import inspect_dynamic
    from src.render.renderer import SpineRenderer

    renderer = SpineRenderer(rig_dir)
    times = [round(index * 0.5, 6) for index in range(16)]
    frames = {time: renderer.frame(time) for time in times}
    source = Path(str(diagnostics.get('source') or ''))
    if not source.is_file():
        raise ValueError('重跑硬检查时找不到当前版本的原图。')
    with Image.open(source) as image:
        original = np.asarray(image.convert('RGBA'))
    parts_dir = Path(str(diagnostics.get('parts_dir') or ''))
    material_path = parts_dir / 'parts.json'
    if not material_path.is_file():
        raise ValueError('重跑硬检查时找不到当前版本的分层。')
    material = json.loads(material_path.read_text(encoding='utf-8'))
    stress_dir = out / 'stress-baseline'
    stress_renderer = SpineRenderer(stress_dir) if (stress_dir / 'rig-build-report.json').is_file() else renderer
    dynamic = inspect_dynamic(renderer, frames, original, out, parts_dir=parts_dir, material=material,
                              stress_renderer=stress_renderer)
    refreshed = json.loads(json.dumps(diagnostics))
    refreshed['dynamic_checks'] = dynamic
    refreshed['exposure_stress'] = dynamic.get('exposure_stress')
    refreshed['dynamic_silhouette_ghost'] = dynamic.get('dynamic_silhouette_ghost')
    duration = float(refreshed.get('duration') or 8)
    refreshed['loop_seam_max_diff'] = compare_premultiplied_rgba(frames[0.0], renderer.frame(duration))['maxRGBA']
    refreshed['original_rest_composite_diff'] = compare_premultiplied_rgba(frames[0.0], premultiply_rgba(original))
    report = json.loads((rig_dir / 'rig-build-report.json').read_text(encoding='utf-8'))
    spec_path = out / 'rig-spec' / 'rig-spec.json'
    recorded_plan = Path(str(diagnostics.get('plan') or ''))
    baked_plan = out / 'motion-plan.json'
    plan_path = baked_plan if baked_plan.is_file() else recorded_plan
    if not spec_path.is_file() or not plan_path.is_file() or 'spineFile' not in report:
        raise ValueError('重跑硬检查缺少当前骨骼规格、动作计划或骨架文件。')
    evidence_root = out
    if recorded_plan.is_file():
        try:
            recorded_plan.resolve().relative_to(out.resolve())
        except ValueError:
            evidence_root = recorded_plan.parent
    from src.gates.motion_floor import inspect_motion_floor
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    require_p4_batch_identity(report, spec, material)
    had_floor = isinstance(diagnostics.get('motion_floor'), dict)
    refreshed['motion_floor'] = inspect_motion_floor(
        rig_dir / report['spineFile'], spec, material, plan,
        evidence_root=evidence_root, parts_root=parts_dir)
    apply_gate_contract(report, refreshed)
    contract = report.get('moduleContract') if isinstance(report.get('moduleContract'), dict) else {}
    if not had_floor and contract.get('generalRig') is not True and not refreshed.get('review_policy'):
        refreshed.pop('motion_floor', None)
    temporary = out / 'preview-diagnostics.json.tmp'
    temporary.write_text(json.dumps(refreshed, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(out / 'preview-diagnostics.json')
    return refreshed
