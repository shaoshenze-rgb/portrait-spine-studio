"""Re-measure published previews without producing new media.

Two layers live here on purpose:

- refresh-only helpers recompute the static original-art fidelity evidence
  and gate verdicts for an already published preview. They never render new
  frames, videos, textures or rig versions.
- remeasure_canvas_diagnostics is the stricter sign-off recheck contract:
  it re-renders the sixteen measurement poses in memory, re-runs the dynamic
  gates, and writes the refreshed diagnostics back atomically.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canvas_intake_material(material):
    """Whether the parts manifest is a Canvas mixed-intake material."""
    pieces = material.get('pieces') or []
    if any((piece.get('provenance') or {}).get('operation') == 'canvas-source-attribution'
           for piece in pieces if isinstance(piece, dict)):
        return True
    return any(((part.get('canvasLayer') or {}).get('provenance') or {}).get('operation')
               == 'canvas-source-attribution'
               for part in material.get('parts') or [] if isinstance(part, dict))


def _piece_rows_with_paths(material, parts_dir):
    rows = []
    for part in material.get('parts') or []:
        if not isinstance(part, dict):
            continue
        row = dict(part)
        rel = part.get('image')
        if rel and not Path(str(rel)).is_absolute():
            row['image'] = str(Path(parts_dir) / str(rel))
        rows.append(row)
    return rows


def refresh_rest_gate_evidence(diagnostics, *, out, parts_dir, material, frame_zero=None, evidence_root=None):
    """Recompute original-material/rest fidelity using the approved gate rules.

    The input diagnostics are not mutated. Pure-PSD materials retain strict
    byte-exactness; Canvas mixed-intake materials use the user-approved relaxed
    gate (premultiplied maxRGBA <= 64, zero missing/extra content pixels, and
    zero solid-core rgbOnly deviation outside translucent fx overlays).
    """
    from src.gates.contact_motion import (alpha_coverage_divergence, compare_premultiplied_rgba,
                                          fx_translucent_overlay_mask, premultiply_rgba)
    from src.pipeline.canvas_layer_cleanup import read_canvas_source
    from src.render.renderer import SpineRenderer

    out = Path(out).resolve()
    parts_dir = Path(parts_dir).resolve()
    refreshed = json.loads(json.dumps(diagnostics or {}))
    root = Path(evidence_root).resolve() if evidence_root else out
    normalized = np.asarray(read_canvas_source(material, root))
    original_pm = premultiply_rgba(normalized)
    if frame_zero is None:
        frame_zero = np.asarray(SpineRenderer(out / 'rig').frame(0.0))
    reference_path = Path(str(material.get('source') or ''))
    if not reference_path.is_file():
        raise ValueError('重算诊断找不到当前版本的静止复合图。')
    with Image.open(reference_path) as image:
        reference = np.asarray(image.convert('RGBA'))
    fx_mask = fx_translucent_overlay_mask(
        _piece_rows_with_paths(material, parts_dir), normalized.shape[:2])
    refreshed['original_material_composite_diff'] = compare_premultiplied_rgba(
        premultiply_rgba(reference), original_pm)
    refreshed['original_rest_composite_diff'] = compare_premultiplied_rgba(
        premultiply_rgba(frame_zero), original_pm)
    refreshed['original_rest_coverage'] = {
        'original_material_composite_diff': alpha_coverage_divergence(
            reference, normalized, fx_overlay_mask=fx_mask),
        'original_rest_composite_diff': alpha_coverage_divergence(
            frame_zero, normalized, fx_overlay_mask=fx_mask),
    }
    intake = canvas_intake_material(material)
    refreshed['canvas_intake_material'] = intake
    refreshed['original_rest_gate'] = 'canvas_intake_relaxed' if intake else 'strict'
    refreshed['parts_dir'] = str(parts_dir)
    refreshed['source'] = str(material.get('originalSource', material.get('source')))
    refreshed['source_sha256'] = material.get('originalSourceSHA256')
    return refreshed


def final_material_parts_dir(out):
    """Choose the final material directory used by the published rig."""
    out = Path(out).resolve()
    backed = out / 'contour-backing' / 'material' / 'parts.json'
    if backed.is_file() and not backed.is_symlink():
        return backed.parent
    prepared = out / 'prepared' / 'parts' / 'parts.json'
    if prepared.is_file() and not prepared.is_symlink():
        return prepared.parent
    raise ValueError('当前版本缺少最终分层清单。')


def _iter_json_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _iter_json_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_json_strings(item)


def _rewrite_json_strings(value, *, out, pairs=None):
    if isinstance(value, str):
        if '.preview-staging-' not in value:
            return value
        _head, tail = value.split('.preview-staging-', 1)
        suffix = tail.split('/', 1)
        if len(suffix) != 2:
            return value
        rewritten = str(out) + '/' + suffix[1]
        if pairs is not None and rewritten != value:
            pairs.append((value, rewritten))
        return rewritten
    if isinstance(value, list):
        return [_rewrite_json_strings(item, out=out, pairs=pairs) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_json_strings(item, out=out, pairs=pairs) for key, item in value.items()}
    return value


def rewrite_staging_paths_in_json(path, *, out, within):
    """Rewrite serialized .preview-staging-* absolute paths to this output.

    Only strings rewritten by this function are validated; unrelated absolute
    paths that already existed in the evidence are left untouched and are not
    reinterpreted by the refresh. Every rewritten absolute path must exist in
    the final output; otherwise the refresh fails closed instead of silently
    leaving stale staging storage in evidence.
    """
    from src.pipeline.safe_fs import atomic_write_json

    path = Path(path)
    out = Path(out).resolve()
    payload = json.loads(path.read_text(encoding='utf-8'))
    changed_pairs = []
    rewritten = _rewrite_json_strings(payload, out=out, pairs=changed_pairs)
    changed = rewritten != payload
    if changed:
        unresolved = []
        for _old_value, new_value in changed_pairs:
            if new_value.startswith('/') and not Path(new_value).exists():
                unresolved.append(new_value)
        if unresolved:
            raise ValueError('诊断刷新无法解析已重写证据路径：' + unresolved[0])
        atomic_write_json(path, rewritten, within=within)
    return {'path': str(path), 'changed': changed, 'payload': rewritten}


def rewrite_staging_paths_in_output(out, *, within):
    """Rewrite staging references in every non-symlink JSON under the output."""
    out = Path(out).resolve()
    within = Path(within).resolve()
    rewritten_files = []
    payloads = {}
    for file in sorted(out.rglob('*.json')):
        if file.is_symlink() or not file.is_file():
            continue
        result = rewrite_staging_paths_in_json(file, out=out, within=within)
        if result['changed']:
            rewritten_files.append({'path': str(file), 'changed': True})
        payloads[str(file)] = result['payload']
    return {'rewritten_files': rewritten_files, 'payloads': payloads}


def update_motion_evidence_digests(diagnostics, *, out, parts_dir):
    """Re-digest the JSON evidence files bound to this published preview."""
    out = Path(out).resolve()
    parts_dir = Path(parts_dir).resolve()
    evidence = dict((diagnostics or {}).get('motion_evidence_sha256') or {})
    candidates = {
        'plan': out / 'motion-plan.json',
        'parts': parts_dir / 'parts.json',
        'spec': out / 'rig-spec' / 'rig-spec.json',
        'build': out / 'rig' / 'rig-build-report.json',
    }
    for name, file in candidates.items():
        if file.is_file() and not file.is_symlink():
            evidence[name] = _sha256_file(file)
    return evidence


def refresh_preview_diagnostics(canvas_output, *, write=True):
    """Refresh static diagnostics for a published preview without new output.

    Returns a report containing the refreshed diagnostics. The refresh refuses
    to proceed when the current material, reference composite, rig evidence or
    rewritten staging paths cannot be resolved exactly.
    """
    from src.gates.human_preview import review_gates, review_warnings
    from src.pipeline.safe_fs import atomic_write_json

    out = Path(canvas_output).resolve()
    if out.is_symlink() or not out.is_dir():
        raise ValueError('当前版本目录不存在或是符号链接。')
    diagnostics_path = out / 'preview-diagnostics.json'
    if not diagnostics_path.is_file() or diagnostics_path.is_symlink():
        raise ValueError('当前版本缺少预览诊断。')
    diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8'))
    rig_report_path = out / 'rig' / 'rig-build-report.json'
    spec_path = out / 'rig-spec' / 'rig-spec.json'
    if not rig_report_path.is_file() or not spec_path.is_file():
        raise ValueError('当前版本缺少骨骼构建报告或规格。')

    parts_dir = final_material_parts_dir(out)
    parts_path = parts_dir / 'parts.json'
    rewrite = rewrite_staging_paths_in_output(out, within=out)
    rewritten_files = rewrite['rewritten_files']
    payloads = rewrite['payloads']
    material = payloads[str(parts_path)]
    report = payloads[str(rig_report_path)]
    original_source = Path(str(material.get('originalSource') or ''))
    evidence_root = Path(os.path.commonpath([str(out), str(original_source)])) if original_source.is_absolute() else out
    refreshed = refresh_rest_gate_evidence(
        diagnostics, out=out, parts_dir=parts_dir, material=material, evidence_root=evidence_root)
    refreshed['review_gates'] = review_gates(refreshed)
    refreshed['review_warnings'] = review_warnings(refreshed)
    refreshed['motion_evidence_sha256'] = update_motion_evidence_digests(
        refreshed, out=out, parts_dir=parts_dir)
    refreshed.pop('advisory', None)
    if write:
        atomic_write_json(diagnostics_path, refreshed, within=out)
    return {
        'canvas_output': str(out),
        'diagnostics': refreshed,
        'parts_dir': str(parts_dir),
        'rewritten_files': rewritten_files,
        'module_contract': report.get('moduleContract'),
    }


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


_GENERAL_GATES = (
    'original_rest', 'independent_motion', 'no_gaps', 'no_deformation',
    'one_object_per_part', 'no_visible_effect_cut',
)


def require_p4_batch_identity(report: dict, spec: dict, material: dict) -> bool:
    """Return whether this rig is a manifest-backed P4 portrait."""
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
    from src.gates.contact_motion import compare_premultiplied_rgba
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
    parts_dir = final_material_parts_dir(out)
    material_path = parts_dir / 'parts.json'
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
    original_source = Path(str(material.get('originalSource') or ''))
    if original_source.is_absolute():
        evidence_root = Path(os.path.commonpath([str(evidence_root), str(original_source)]))
    from src.gates.motion_floor import inspect_motion_floor
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    require_p4_batch_identity(report, spec, material)
    had_floor = isinstance(diagnostics.get('motion_floor'), dict)
    refreshed['motion_floor'] = inspect_motion_floor(
        rig_dir / report['spineFile'], spec, material, plan,
        evidence_root=evidence_root, parts_root=parts_dir)
    refreshed = refresh_rest_gate_evidence(
        refreshed, out=out, parts_dir=parts_dir, material=material,
        frame_zero=np.asarray(frames[0.0]), evidence_root=evidence_root)
    refreshed['motion_evidence_sha256'] = update_motion_evidence_digests(
        refreshed, out=out, parts_dir=parts_dir)
    apply_gate_contract(report, refreshed)
    contract = report.get('moduleContract') if isinstance(report.get('moduleContract'), dict) else {}
    if not had_floor and contract.get('generalRig') is not True and not refreshed.get('review_policy'):
        refreshed.pop('motion_floor', None)
    temporary = out / 'preview-diagnostics.json.tmp'
    temporary.write_text(json.dumps(refreshed, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(out / 'preview-diagnostics.json')
    return refreshed
