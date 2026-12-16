"""Bake a review-page motion tweak onto the current rig without rerunning canvas generation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def bake_motion_revision(source: Path, destination: Path, *, rows, layers, modules, global_scale,
                         previous_global, spec, baseline=None) -> dict:
    """Copy the current preview, then bake motion from the untouched canvas-r1 spine."""
    source = Path(source)
    destination = Path(destination)
    baseline = Path(baseline) if baseline else source
    if source.is_symlink() or not source.is_dir():
        raise ValueError('当前预览目录不可用。')
    if destination.exists():
        raise ValueError('下一版预览已存在。')
    spine_name = _spine_name(baseline)
    html_paths = [path for path in source.glob('*-standalone-preview.html') if path.is_file() and not path.is_symlink()]
    if not html_paths:
        raise ValueError('当前预览缺少预览页。')

    destination.mkdir(parents=True)
    try:
        _copy_tree(source / 'rig', destination / 'rig')
        for name in ('preview-diagnostics.json', 'motion-plan.json', 'plan-calibrated.json',
                     'seam-worst-crops.jpg', 'all-layers-sheet.jpg'):
            _copy_file(source / name, destination / name)
        _copy_file(source / 'rig-spec' / 'rig-spec.json', destination / 'rig-spec' / 'rig-spec.json')
        parts_file = source / 'prepared' / 'parts' / 'parts.json'
        if not parts_file.is_file():
            parts_file = source / 'parts' / 'parts.json'
        if parts_file.is_file():
            _copy_file(parts_file, destination / parts_file.relative_to(source))
        baked = _bake_spine(baseline, rows, layers, modules, global_scale, spec, spine_name)
        _write_baked(destination, html_paths, baked)
        return baked
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def rebake_in_place(revision: Path, baseline: Path, *, rows, layers, modules, global_scale, spec) -> dict:
    """Replace the active revision's spine with a clean bake from canvas-r1."""
    revision = Path(revision)
    baseline = Path(baseline)
    spine_name = _spine_name(baseline)
    html_paths = [path for path in revision.glob('*-standalone-preview.html') if path.is_file() and not path.is_symlink()]
    baked = _bake_spine(baseline, rows, layers, modules, global_scale, spec, spine_name)
    _write_baked(revision, html_paths, baked)
    return baked


def _spine_name(baseline: Path) -> str:
    report_path = baseline / 'rig' / 'rig-build-report.json'
    if report_path.is_symlink() or not report_path.is_file():
        raise ValueError('当前预览缺少骨骼构建报告。')
    spine_name = json.loads(report_path.read_text(encoding='utf-8')).get('spineFile')
    if not isinstance(spine_name, str) or not spine_name or Path(spine_name).name != spine_name:
        raise ValueError('当前预览缺少骨架文件名。')
    spine_path = baseline / 'rig' / spine_name
    if spine_path.is_symlink() or not spine_path.is_file():
        raise ValueError('当前预览缺少骨架文件。')
    return spine_name


def _bake_spine(baseline, rows, layers, modules, global_scale, spec, spine_name):
    spine = json.loads((baseline / 'rig' / spine_name).read_text(encoding='utf-8'))
    requested = _apply_layer_requests(rows, layers)
    updated_rows, factors = _row_scales(requested, modules, global_scale, None)
    _scale_bones(spine, factors, spec)
    live = json.loads(json.dumps(spine))
    disabled = {row['name'] for row in updated_rows if row.get('enabled') is False}
    _reorder_slots(live, updated_rows, hide_disabled=False)
    _reorder_slots(spine, updated_rows, hide_disabled=True)
    spine['slots'] = [slot for slot in spine['slots'] if slot.get('name') not in disabled]
    idle = (spine.get('animations') or {}).get('idle') or {}
    if isinstance(idle.get('slots'), dict):
        idle['slots'] = {name: value for name, value in idle['slots'].items() if name not in disabled}
    return {
        'rows': updated_rows,
        'spine_name': spine_name,
        'disabled': sorted(disabled),
        'factors': factors,
        'spine': spine,
        'live': live,
    }


def _rest_slots(spine):
    return [(slot.get('name'), slot.get('bone'), slot.get('attachment')) for slot in spine.get('slots') or []]


def _invalidate_changed_rest(revision: Path, baked) -> None:
    """A copied rest report is valid only when the previous spine proves the rest did not change."""
    rig = revision / 'rig'
    previous = rig / baked['spine_name']
    report_path = rig / 'health-report.json'
    if report_path.is_symlink():
        raise ValueError('静帧体检报告无法更新，不能保存。')
    if not report_path.is_file():
        return
    stale = previous.is_symlink() or not previous.is_file()
    if not stale:
        try:
            old = json.loads(previous.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            stale = True
        else:
            stale = _rest_slots(old) != _rest_slots(baked['spine'])
    if not stale:
        return
    try:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if not isinstance(report, dict):
            raise ValueError('bad report')
    except (OSError, ValueError) as exc:
        raise ValueError('静帧体检报告无法更新，不能保存。') from exc
    report.setdefault('hardGates', {})['rest_diff'] = {
        'passed': False, 'reason': '无法证明静帧未变化，需重新测量。'}
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')


def _write_baked(revision: Path, html_paths, baked) -> None:
    rig = revision / 'rig'
    _invalidate_changed_rest(revision, baked)
    encoded = json.dumps(baked['spine'], ensure_ascii=False, separators=(',', ':'))
    (rig / baked['spine_name']).write_text(encoded, encoding='utf-8')
    (rig / 'live.spine.json').write_text(
        json.dumps(baked['live'], ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    for html_path in html_paths:
        target = revision / html_path.name
        if html_path != target:
            _copy_file(html_path, target)
        _replace_embedded_spine(target, baked['spine'])


def _apply_layer_requests(rows, layers):
    layers = layers if isinstance(layers, dict) else {}
    updated = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        request = layers.get(item.get('name'))
        if isinstance(request, dict):
            if 'enabled' in request:
                item['enabled'] = bool(request['enabled'])
            if request.get('effect_mode') == 'omit':
                item['enabled'] = False
            if isinstance(request.get('drawOrder'), (int, float)) and not isinstance(request.get('drawOrder'), bool):
                item['drawOrder'] = request['drawOrder']
        updated.append(item)
    return updated


def effective_motion_ratio(part, overall) -> float:
    """Same cap as the on-screen preview: min(1.5, max(0, part) * max(0, overall))."""
    return min(1.5, max(0.0, float(part)) * max(0.0, float(overall)))


def _row_scales(rows, modules, global_scale, previous_global):
    del previous_global
    modules = modules if isinstance(modules, dict) else {}
    global_scale = float(global_scale)
    updated = []
    factors = {}
    for row in rows or []:
        if not isinstance(row, dict) or not row.get('name'):
            continue
        item = dict(row)
        driver = item.get('driver_module') or item.get('module')
        request = modules.get(driver) if isinstance(driver, str) else None
        ratio = item.get('motion_ratio', 1)
        if isinstance(request, dict) and isinstance(request.get('motion_ratio'), (int, float)) and not isinstance(request.get('motion_ratio'), bool):
            ratio = float(request['motion_ratio'])
        elif isinstance(request, dict) and isinstance(request.get('motion_scale'), (int, float)) and not isinstance(request.get('motion_scale'), bool):
            ratio = float(request['motion_scale'])
        adjustable = item.get('motion_adjustable') is True
        effective = effective_motion_ratio(ratio, global_scale) if adjustable else 1.0
        if isinstance(driver, str) and driver not in factors:
            factors[driver] = effective if adjustable else 1.0
        elif isinstance(driver, str) and adjustable:
            factors[driver] = effective
        item['motion_ratio'] = float(ratio)
        if adjustable:
            motion_scale = item.get('motion_scale', 1.0)
            if not isinstance(motion_scale, (int, float)) or isinstance(motion_scale, bool):
                motion_scale = 1.0
            item['baked_motion_ratio'] = effective
            item['baked_motion_scale'] = float(motion_scale) * effective
        updated.append(item)
    return updated, factors


def _scale_bones(spine, factors, spec):
    modules = ((spec or {}).get('moduleContract') or {}).get('modules') or []
    by_id = {module.get('id'): module for module in modules if isinstance(module, dict)}
    idle = (spine.get('animations') or {}).get('idle') or {}
    bones = idle.get('bones') or {}
    claimed = {}
    for driver, factor in sorted(factors.items(), key=lambda item: len(str(item[0])), reverse=True):
        if not isinstance(driver, str) or factor == 1:
            continue
        for name in _bones_for_driver(driver, bones, by_id.get(driver) or {}):
            claimed.setdefault(name, factor)
    for name, factor in claimed.items():
        channels = bones.get(name)
        if not isinstance(channels, dict):
            continue
        _scale_channel(channels.get('rotate'), ('value',), factor, 0)
        _scale_channel(channels.get('translate'), ('x', 'y'), factor, 0)
        _scale_channel(channels.get('translatex'), ('value',), factor, 0)
        _scale_channel(channels.get('translatey'), ('value',), factor, 0)
        _scale_channel(channels.get('shear'), ('x', 'y'), factor, 0)
        _scale_channel(channels.get('shearx'), ('value',), factor, 0)
        _scale_channel(channels.get('sheary'), ('value',), factor, 0)
        _scale_channel(channels.get('scale'), ('x', 'y'), factor, 1)
        _scale_channel(channels.get('scalex'), ('value',), factor, 1)
        _scale_channel(channels.get('scaley'), ('value',), factor, 1)
    _scale_deform(idle, spine, claimed)


def _bones_for_driver(driver, bone_names, module):
    names = set()
    bone = module.get('bone')
    if isinstance(bone, str):
        names.add(bone)
    for name in module.get('softBones') or []:
        if isinstance(name, str):
            names.add(name)
    module_name = f'module_{driver}'
    bend_name = f'bend_{driver}'
    for name in bone_names:
        if name == module_name:
            names.add(name)
        if name.startswith(bend_name) and name[len(bend_name):].isdigit():
            names.add(name)
    return names


def _scale_deform(idle, spine, claimed):
    deform = idle.get('deform') or idle.get('ffd') or {}
    if not isinstance(deform, dict):
        return
    slot_bone = {slot.get('name'): slot.get('bone') for slot in spine.get('slots') or [] if isinstance(slot, dict)}
    for slots in deform.values():
        if not isinstance(slots, dict):
            continue
        for slot_name, attachments in slots.items():
            factor = claimed.get(slot_bone.get(slot_name), 1)
            if factor == 1 or not isinstance(attachments, dict):
                continue
            for keys in attachments.values():
                if not isinstance(keys, list):
                    continue
                for key in keys:
                    if not isinstance(key, dict):
                        continue
                    vertices = key.get('vertices')
                    if isinstance(vertices, list):
                        key['vertices'] = [value * factor if isinstance(value, (int, float)) and not isinstance(value, bool) else value for value in vertices]
                    _scale_channel([key], (), factor, 0)


def _scale_channel(keys, fields, factor, around):
    if not isinstance(keys, list):
        return
    for key in keys:
        if not isinstance(key, dict):
            continue
        for field in fields:
            value = key.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                key[field] = (value - around) * factor + around
        curve = key.get('curve')
        if isinstance(curve, list) and len(curve) >= 4:
            for index in range(1, len(curve), 2):
                value = curve[index]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    curve[index] = (value - around) * factor + around


def _reorder_slots(spine, rows, *, hide_disabled):
    order = {row['name']: row.get('drawOrder', 0) for row in rows}
    enabled = {row['name']: row.get('enabled', True) for row in rows}
    slots = []
    for slot in spine.get('slots') or []:
        name = slot.get('name')
        slot = dict(slot)
        if hide_disabled and enabled.get(name, True) is False:
            slot['attachment'] = None
        slots.append(slot)
    slots.sort(key=lambda slot: order.get(slot.get('name'), 0))
    spine['slots'] = slots


def _replace_embedded_spine(html_path: Path, spine: dict) -> None:
    html = html_path.read_text(encoding='utf-8')
    marker = 'const SPINE_JSON = '
    start = html.find(marker)
    if start < 0:
        return
    start += len(marker)
    _, end = json.JSONDecoder().raw_decode(html, start)
    html_path.write_text(html[:start] + json.dumps(spine, ensure_ascii=False, separators=(',', ':')) + html[end:],
                         encoding='utf-8')


def _copy_tree(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_dir():
        raise ValueError('当前预览骨架目录不可用。')
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('预览文件含符号链接，已停止。')
        if path.is_file():
            _copy_file(path, destination / path.relative_to(source))


def _copy_file(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
