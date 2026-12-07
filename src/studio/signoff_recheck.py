"""Re-measure the current rig at sign-off. A failure never writes the sign-off file."""
from __future__ import annotations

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


def hard_check_failures(diagnostics: dict) -> list:
    gates = diagnostics.get('general_rig_gates')
    if not isinstance(gates, dict):
        gates = diagnostics.get('review_gates') if isinstance(diagnostics.get('review_gates'), dict) else {}
    failures = []
    for key, value in gates.items():
        if value is not False:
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
        rows.append(_location(f"刚体形变 {dynamic.get('rigid_max_singular_deviation')}"))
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
        rows.append(_location('画面内特效切口'))
    return rows


def remeasure_canvas_diagnostics(canvas_output: Path, base: dict | None = None) -> dict:
    """Measure the rig that is on disk now. Does not create a sign-off record."""
    out = Path(canvas_output)
    if isinstance(base, dict):
        diagnostics = json.loads(json.dumps(base))
    else:
        diagnostics = json.loads((out / 'preview-diagnostics.json').read_text(encoding='utf-8'))
    if not isinstance(diagnostics, dict):
        raise ValueError('当前预览诊断无法读取。')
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
    if 'general_rig_gates' in diagnostics:
        from src.gates.human_preview import general_rig_review_gates
        refreshed['general_rig_gates'] = general_rig_review_gates(refreshed, grip_failures=report.get('gripFailures'))
    if refreshed.get('review_policy'):
        from src.gates.human_preview import review_gates, review_warnings
        refreshed['review_gates'] = review_gates(refreshed)
        refreshed['review_warnings'] = review_warnings(refreshed)
    temporary = out / 'preview-diagnostics.json.tmp'
    temporary.write_text(json.dumps(refreshed, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(out / 'preview-diagnostics.json')
    return refreshed
