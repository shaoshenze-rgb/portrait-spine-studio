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


def _require_recorded_digest(path, expected):
    """Fail closed unless a recorded digest is absent or matches the file.

    Missing and empty values stay compatible with older manifests. A present
    value that is not a lowercase SHA-256 hex digest is rejected.
    """
    if expected is None or expected == '':
        return
    if not isinstance(expected, str) or len(expected) != 64 or any(char not in '0123456789abcdef' for char in expected):
        raise ValueError('证据摘要格式不正确。')
    if not Path(path).is_file() or Path(path).is_symlink() or _sha256_file(path) != expected:
        raise ValueError('证据摘要与记录不一致。')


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


def bound_original_source(material, diagnostics):
    """Return the material's original image only when its digest and recorded path agree."""
    original = Path(str((material or {}).get('originalSource') or ''))
    expected = (material or {}).get('originalSourceSHA256')
    if original.is_symlink() or not original.is_file():
        raise ValueError('重跑硬检查时找不到当前版本的原图。')
    if not isinstance(expected, str) or len(expected) != 64 or any(char not in '0123456789abcdef' for char in expected):
        raise ValueError('原图缺少可信摘要。')
    _require_recorded_digest(original, expected)
    recorded = Path(str((diagnostics or {}).get('source') or ''))
    if recorded.is_symlink() or not recorded.is_file() or recorded.resolve() != original.resolve():
        raise ValueError('诊断原图与分层清单不一致。')
    recorded_sha = (diagnostics or {}).get('source_sha256')
    if recorded_sha not in (None, '', expected):
        raise ValueError('诊断原图摘要与分层清单不一致。')
    return original


def verify_recorded_image_digests(material, parts_dir):
    """Check recorded still-composite and part-image digests before any pixel read."""
    source = Path(str((material or {}).get('source') or ''))
    if str(material.get('source') or ''):
        if source.is_symlink() or not source.is_file():
            raise ValueError('重算诊断找不到当前版本的静止复合图。')
        _require_recorded_digest(source, material.get('sourceSHA256'))
    for part in _piece_rows_with_paths(material or {}, parts_dir):
        image_path = part.get('image')
        if image_path:
            _require_recorded_digest(image_path, part.get('imageSHA256'))
        layer = part.get('canvasLayer') if isinstance(part.get('canvasLayer'), dict) else {}
        layer_image = layer.get('image')
        if layer_image:
            layer_path = layer_image if Path(str(layer_image)).is_absolute() else Path(parts_dir) / str(layer_image)
            _require_recorded_digest(layer_path, layer.get('sha256'))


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
    verify_recorded_image_digests(material, parts_dir)
    reference_path = Path(str(material.get('source') or ''))
    if reference_path.is_symlink() or not reference_path.is_file():
        raise ValueError('重算诊断找不到当前版本的静止复合图。')
    with Image.open(reference_path) as image:
        reference = np.asarray(image.convert('RGBA'))
    piece_rows = _piece_rows_with_paths(material, parts_dir)
    fx_mask = fx_translucent_overlay_mask(piece_rows, normalized.shape[:2])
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


def rewrite_staging_paths_in_json(path, *, out, within, write=True):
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
        if write:
            atomic_write_json(path, rewritten, within=within)
    return {'path': str(path), 'changed': changed, 'payload': rewritten}


def rewrite_staging_paths_in_output(out, *, within, write=True):
    """Rewrite staging references in every non-symlink JSON under the output."""
    out = Path(out).resolve()
    within = Path(within).resolve()
    rewritten_files = []
    payloads = {}
    for file in sorted(out.rglob('*.json')):
        if file.is_symlink() or not file.is_file():
            continue
        result = rewrite_staging_paths_in_json(file, out=out, within=within, write=write)
        if result['changed']:
            rewritten_files.append({'path': str(file), 'changed': True})
        payloads[str(file)] = result['payload']
    return {'rewritten_files': rewritten_files, 'payloads': payloads}


def _spine_evidence_file(out):
    """The rig spine json, named by the immutable build report (never by the character)."""
    out = Path(out).resolve()
    report_path = out / 'rig' / 'rig-build-report.json'
    try:
        report = json.loads(report_path.read_bytes())
    except (OSError, ValueError):
        return None
    name = report.get('spineFile') if isinstance(report, dict) else None
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
        return None
    return out / 'rig' / name


def _motion_evidence_files(out, parts_dir, character=None):
    out = Path(out).resolve()
    parts_dir = Path(parts_dir).resolve()
    files = {
        'plan': out / 'motion-plan.json',
        'parts': parts_dir / 'parts.json',
        'spec': out / 'rig-spec' / 'rig-spec.json',
        'build': out / 'rig' / 'rig-build-report.json',
        'stress_150': out / 'stress-150-frame.jpg',
        'seam': out / 'seam-worst-crops.jpg',
        'all_layers': out / 'all-layers-sheet.jpg',
    }
    spine = _spine_evidence_file(out)
    if spine is not None:
        files['spine'] = spine
    if character:
        files['preview_dark'] = out / f'{character}-preview-dark.mp4'
    return files


def _trusted_preview_character(out, diagnostics):
    """Use the rig report's character. A recorded preview digest cannot skip it."""
    report_path = Path(out).resolve() / 'rig' / 'rig-build-report.json'
    character = None
    if not report_path.is_symlink() and report_path.is_file():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        reported = report.get('character') if isinstance(report, dict) else None
        if isinstance(reported, str) and reported and Path(reported).name == reported and reported not in ('.', '..'):
            character = reported
    recorded_name = (diagnostics or {}).get('character')
    if isinstance(recorded_name, str) and recorded_name and character and recorded_name != character:
        raise ValueError('诊断角色与骨骼报告不一致。')
    evidence = (diagnostics or {}).get('motion_evidence_sha256') or {}
    if isinstance(evidence, dict) and evidence.get('preview_dark') and not character:
        raise ValueError('已记录预览视频摘要，但骨骼报告缺少可信角色名。')
    return character


# Evidence files split into two trust classes on purpose:
# - immutable inputs (motion plan, parts manifest, rig spec, rig spine json,
#   rig build report, dark-preview video) are produced once and never rewritten
#   by a recheck: a digest mismatch means tampering and fails closed, always.
# - derived review artifacts (seam-worst-crops.jpg, stress-150-frame.jpg,
#   all-layers-sheet.jpg) are re-rendered from the current rig every recheck.
#   Their digests record which bytes the reviewer saw; they must never gate
#   the recheck itself, because re-measuring legitimately regenerates them
#   (cross-version renders can differ in JPEG bytes while being visually
#   identical). They are republished — and their digests refreshed — only
#   when every hard gate of the recheck passes, and only from files rendered
#   by this recheck: a file this recheck did not regenerate is never re-signed.
_DERIVED_EVIDENCE = ('seam', 'stress_150', 'all_layers')


def verify_motion_evidence_digests(diagnostics, *, out, parts_dir):
    """Keep recorded evidence digests. A mismatch fails closed and never re-signs the file."""
    evidence = dict((diagnostics or {}).get('motion_evidence_sha256') or {})
    character = _trusted_preview_character(out, diagnostics)
    for name, file in _motion_evidence_files(out, parts_dir, character).items():
        recorded = evidence.get(name)
        if not isinstance(recorded, str) or not recorded:
            continue
        if not file.is_file() or file.is_symlink() or _sha256_file(file) != recorded:
            raise ValueError('动作证据摘要与当前文件不一致：' + name)
    return evidence


# Immutable inputs whose digest must exist and match before any recheck is
# allowed to re-publish derived artifacts. Every one of them feeds either the
# renderer or the gate evaluation: an unanchored input can be rewritten
# in-place and the recheck would happily judge the new bytes as if they were
# the registered ones. Registration fills the complete chain (missing anchors
# in legacy productions are anchored there — the one trusted moment), so a
# digest that is still missing at recheck time means the chain was never
# complete and the recheck must fail closed.
_IMMUTABLE_REQUIRED = ('plan', 'parts', 'spec', 'build', 'spine')


def _verify_immutable_evidence_digests(diagnostics, *, out, parts_dir):
    """Strictly verify immutable rig inputs; derived artifacts are re-measured instead.

    plan/parts/spec/build/spine/preview_dark are never rewritten by a recheck,
    so a recorded digest that mismatches (or a recorded file that vanished)
    means the evidence chain was tampered with: fail closed. Core immutable
    inputs must also have a recorded digest at all — missing the anchor means
    the evidence chain was never complete. seam/stress_150/all_layers digests
    are intentionally skipped here — the recheck re-derives those files and
    only republishes them after every hard gate passes.
    """
    evidence = dict((diagnostics or {}).get('motion_evidence_sha256') or {})
    character = _trusted_preview_character(out, diagnostics)
    for name, file in _motion_evidence_files(out, parts_dir, character).items():
        if name in _DERIVED_EVIDENCE:
            continue
        recorded = evidence.get(name)
        if name in _IMMUTABLE_REQUIRED and (not isinstance(recorded, str) or not recorded):
            raise ValueError('动作证据缺少必要的摘要登记：' + name)
        if not isinstance(recorded, str) or not recorded:
            continue
        if not file.is_file() or file.is_symlink() or _sha256_file(file) != recorded:
            raise ValueError('动作证据摘要与当前文件不一致：' + name)
    return evidence


def update_motion_evidence_digests(diagnostics, *, out, parts_dir):
    """Fill evidence digests that were not already recorded. Never replace a recorded digest."""
    evidence = verify_motion_evidence_digests(diagnostics, out=out, parts_dir=parts_dir)
    character = _trusted_preview_character(out, diagnostics)
    for name, file in _motion_evidence_files(out, parts_dir, character).items():
        if evidence.get(name):
            continue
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

    raw_out = Path(canvas_output)
    if raw_out.is_symlink() or not raw_out.is_dir():
        raise ValueError('当前版本目录不存在或是符号链接。')
    out = raw_out.resolve()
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
    rewrite = rewrite_staging_paths_in_output(out, within=out, write=write)
    rewritten_files = rewrite['rewritten_files']
    payloads = rewrite['payloads']
    material = payloads[str(parts_path)]
    report = payloads[str(rig_report_path)]
    payloads_by_path = {str(Path(path).resolve()): payload for path, payload in payloads.items()}
    rewritten_diagnostics = payloads_by_path.get(str(diagnostics_path.resolve()))
    if not isinstance(rewritten_diagnostics, dict):
        rewritten_diagnostics = diagnostics
    original_source = Path(str(material.get('originalSource') or ''))
    evidence_root = Path(os.path.commonpath([str(out), str(original_source)])) if original_source.is_absolute() else out
    refreshed = refresh_rest_gate_evidence(
        rewritten_diagnostics, out=out, parts_dir=parts_dir, material=material, evidence_root=evidence_root)
    refreshed['review_gates'] = review_gates(refreshed)
    refreshed['review_warnings'] = review_warnings(refreshed)
    contract = report.get('moduleContract') if isinstance(report, dict) and isinstance(report.get('moduleContract'), dict) else {}
    if contract.get('generalRig') is True or isinstance(refreshed.get('general_rig_gates'), dict):
        from src.gates.human_preview import general_rig_review_gates
        refreshed['general_rig_gates'] = general_rig_review_gates(
            refreshed, grip_failures=report.get('gripFailures') if isinstance(report, dict) else None)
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


def _bound_gate_state(gates):
    """Bind failures only. User acceptance turns an unmeasured gate from None to True."""
    if not isinstance(gates, dict):
        return gates
    return {key: False if value is False else True for key, value in gates.items()}


def hard_check_digest(diagnostics: dict) -> str:
    payload = {
        'general_rig_gates': _bound_gate_state(diagnostics.get('general_rig_gates')),
        'review_gates': _bound_gate_state(diagnostics.get('review_gates')),
        'motion_floor_status': (diagnostics.get('motion_floor') or {}).get('status'),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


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


HARD_GATE_LABELS = {
    'H1_rest_fidelity': '静帧重组保留原画',
    'H2_ownership_purity': '归属纯度',
    'H3_backing_integrity': '补底合法',
    'H4_motion_integrity': '运动成立',
    'H5_export_contract': '导出合同',
}


def export_gate_verdict(diagnostics: dict, *, canvas_size=None, joint_report=None) -> dict:
    """Canonical export hard-gate verdict — the single computation point shared
    by sign-off rechecks, locks and export. Red lights come ONLY from the H1-H5
    hard gates in gates.contract; everything the merged stage-1 plan demoted to
    L2 (motion floor amplitude, visible holes, backing width overruns, exposure
    pressure, soft-island coherence, unmeasured joints) can only ever be a
    yellow disclosure, never a block. Machine gate failures the old six-gate
    format expressed (no_gaps/deformation/independent-motion) are subsumed by
    H4; the human-visual gates (effect cuts, one-object-per-part judgement)
    belong to final human review and are L2 by contract."""
    from src.gates.contract import evaluate
    return evaluate(diagnostics or {}, joint_report=joint_report, canvas_size=canvas_size)


def hard_check_failures(diagnostics: dict) -> list:
    """Hard blocks for sign-off, lock and export: exactly the canonical H1-H5
    red lights. L2 items never appear here — they are disclosed in the export
    package instead of silently dropped or falsely blocking."""
    verdict = export_gate_verdict(diagnostics)
    failures = []
    for key, row in (verdict.get('hard') or {}).items():
        if row.get('pass') is not False:
            continue
        failures.append({
            'gate': key,
            'label': HARD_GATE_LABELS.get(key, key),
            'locations': _locations(diagnostics, key)[:4],
        })
    return failures


def export_disclosures(diagnostics: dict, *, canvas_size=None) -> list:
    """The canonical L2 disclosure list: every yellow item the export package
    must carry into media.json so nothing is silently dropped."""
    verdict = export_gate_verdict(diagnostics, canvas_size=canvas_size)
    return [dict(row) for row in (verdict.get('warn') or [])]


def format_hard_check_failure(failures: list, *, purpose: str = 'signoff') -> str:
    heads = {
        'signoff': '机器检查未通过，本次不能通过验收。',
        'lock': '机器检查未通过，本次不能通过验收。',
        'export': '机器检查未通过，不能导出。',
        'selfcheck': '机器检查未通过，本次不能通过验收。',
    }
    lines = [heads.get(purpose, heads['signoff'])]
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
    # Canonical H1-H5 gates share the location evidence of their legacy parts.
    canonical = {'H1_rest_fidelity': 'original_rest', 'H4_motion_integrity': 'no_deformation',
                 'H5_export_contract': 'original_rest', 'H2_ownership_purity': 'one_object_per_part',
                 'H3_backing_integrity': 'original_rest'}
    if gate in canonical:
        gate = canonical[gate]
        if gate == 'no_deformation':
            rows = []
            where = dynamic.get('rigid_max_singular_where') or {}
            dev = dynamic.get('rigid_max_singular_deviation')
            if dev is not None and dev >= 1e-5:
                rows.append(_location(f"刚体形变 {dev}", part=where.get('part'),
                                      time=where.get('time'), bbox=where.get('bbox')))
            floor = diagnostics.get('motion_floor') or {}
            groups = floor.get('independent_motion_groups') or {}
            if type(groups.get('review_moving_count')) is int and groups['review_moving_count'] < 2:
                rows.append(_location('独立运动组不足 2 组', detail_status=floor.get('status')))
            seam = diagnostics.get('loop_seam_max_diff')
            if isinstance(seam, (int, float)) and seam > 2:
                rows.append(_location(f'循环首尾差 {seam}'))
            gap = dynamic.get('new_gap') or {}
            if (gap.get('area_px') or 0) and not rows:
                rows.append(_location(f"新裂缝 {gap['area_px']} px", time=gap.get('time'), bbox=gap.get('bbox')))
            return rows or [_location('运动完整性未达标')]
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


def _remeasure_hard_gates_pass(diagnostics: dict) -> bool:
    """Machine-verifiable hard gates of this recheck. Human-review gates that
    are still unmeasured (None) do not block evidence republishing: they are
    resolved later by the signing reviewer, and _bound_gate_state keeps the
    pass binding honest. Any explicit False is a hard failure."""
    floor = diagnostics.get('motion_floor')
    if isinstance(floor, dict) and floor.get('status') not in (None, 'pass'):
        return False
    for key in ('general_rig_gates', 'review_gates'):
        gates = diagnostics.get(key)
        if isinstance(gates, dict) and any(value is False for value in gates.values()):
            return False
    return True


def remeasure_canvas_diagnostics(canvas_output: Path, base: dict | None = None) -> dict:
    """Measure the rig that is on disk now. Does not create a sign-off record.

    Rendering products of the recheck (seam/stress/layer sheets) are written
    to a temporary staging directory first. Only when every hard gate passes
    are they atomically republished over the registered evidence files and
    their digests refreshed in motion_evidence_sha256; a failing recheck never
    pollutes the original evidence bytes. Immutable rig inputs keep strict
    digest verification: tampering fails closed before anything is written.
    """
    import shutil
    import tempfile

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
    parts_dir = final_material_parts_dir(out)
    material_path = parts_dir / 'parts.json'
    material = json.loads(material_path.read_text(encoding='utf-8'))
    verify_recorded_image_digests(material, parts_dir)
    source = bound_original_source(material, diagnostics)
    recorded_evidence = _verify_immutable_evidence_digests(diagnostics, out=out, parts_dir=parts_dir)
    # The evidence root resolves intake-relative references (normalization
    # records, contour masks) exactly as the bake did: extend past the canvas
    # output directory when the original intake lives outside it.
    recorded_plan_early = Path(str(diagnostics.get('plan') or ''))
    evidence_root = out
    if recorded_plan_early.is_file():
        try:
            recorded_plan_early.resolve().relative_to(out.resolve())
        except ValueError:
            evidence_root = recorded_plan_early.parent
    original_source = Path(str(material.get('originalSource') or ''))
    if original_source.is_absolute():
        evidence_root = Path(os.path.commonpath([str(evidence_root), str(original_source)]))
    if 'solidAlphaNormalization' in material:
        # Same comparison source as the bake (canvas_to_spine render_preview):
        # materials with a solid-alpha normalization record must be judged
        # against the normalized artwork, never the raw intake bytes. The H1
        # threshold itself is unchanged — only the gauge alignment is fixed.
        from src.pipeline.canvas_layer_cleanup import read_canvas_source
        original = read_canvas_source(material, evidence_root)
    else:
        with Image.open(source) as image:
            original = np.asarray(image.convert('RGBA'))
    stress_dir = out / 'stress-baseline'
    stress_renderer = SpineRenderer(stress_dir) if (stress_dir / 'rig-build-report.json').is_file() else renderer
    staging = Path(tempfile.mkdtemp(prefix='.remeasure-staging-', dir=str(out)))
    if staging.is_symlink() or not staging.is_dir():
        raise ValueError('重测暂存目录不可用。')
    try:
        dynamic = inspect_dynamic(renderer, frames, original, staging, parts_dir=parts_dir, material=material,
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
        from src.gates.motion_floor import inspect_motion_floor
        spec = json.loads(spec_path.read_text(encoding='utf-8'))
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        require_p4_batch_identity(report, spec, material)
        had_floor = isinstance(diagnostics.get('motion_floor'), dict)
        refreshed['motion_floor'] = inspect_motion_floor(
            rig_dir / report['spineFile'], spec, material, plan,
            evidence_root=evidence_root, parts_root=parts_dir)
        frame_zero = np.asarray(frames[0.0])
        if canvas_intake_material(material):
            refreshed = refresh_rest_gate_evidence(
                refreshed, out=out, parts_dir=parts_dir, material=material,
                frame_zero=frame_zero, evidence_root=evidence_root)
        else:
            refreshed['canvas_intake_material'] = False
            refreshed['original_rest_gate'] = 'strict'
            refreshed['original_rest_composite_diff'] = compare_premultiplied_rgba(
                frame_zero, premultiply_rgba(original))
        refreshed['motion_evidence_sha256'] = recorded_evidence
        apply_gate_contract(report, refreshed)
        contract = report.get('moduleContract') if isinstance(report.get('moduleContract'), dict) else {}
        if not had_floor and contract.get('generalRig') is not True and not refreshed.get('review_policy'):
            # Non-general rigs drop the amplitude floor (motion_floor is an L2
            # general-rig concept), but H4.1 still needs the measured motion
            # grouping: a rig that animates nothing can never sign off as green.
            # Preserve the grouping measurement at a floor-independent key.
            groups = ((refreshed.get('motion_floor') or {}).get('independent_motion_groups')
                      or (diagnostics.get('independent_motion_groups') if isinstance(diagnostics.get('independent_motion_groups'), dict) else None))
            if isinstance(groups, dict):
                refreshed['independent_motion_groups'] = groups
            refreshed.pop('motion_floor', None)
        if _remeasure_hard_gates_pass(refreshed):
            # Every machine-verifiable hard gate passed: republish this
            # recheck's derived review artifacts as one rollback-capable
            # publish and bind their fresh digests, so cross-version byte
            # differences in re-rendered sheets can never lock the evidence
            # chain. Rules that keep this honest:
            # - immutable input digests are never refreshed here — they were
            #   verified strictly up front;
            # - only artifacts this recheck actually rendered earn a fresh
            #   digest. A file the recheck did not regenerate (e.g. no
            #   stress-150 worst frame this round) is never re-signed: its
            #   digest is dropped from the chain, so stale or tampered bytes
            #   left on disk keep the strict verifier failing closed instead
            #   of silently gaining a fresh blessing;
            # - if any replacement or the diagnostics write itself fails, the
            #   original bytes are restored from backup and the recorded
            #   digests stay untouched — a half-published state is impossible
            #   to mistake for a passing one.
            evidence = dict(recorded_evidence)
            derived_files = [('seam', 'seam-worst-crops.jpg'), ('stress_150', 'stress-150-frame.jpg'),
                             ('all_layers', 'all-layers-sheet.jpg')]
            backups = []
            try:
                # Refuse symlinked evidence targets up front: os.replace would
                # unlink the link itself (safe), but a rollback copy that
                # followed the link would overwrite whatever the link points
                # at — possibly a file outside the evidence directory.
                for _name, filename in derived_files:
                    target = out / filename
                    if target.is_symlink():
                        raise ValueError('动作证据文件不能是符号链接：' + filename)
                for name, filename in derived_files:
                    staged_file = staging / filename
                    target = out / filename
                    if not (staged_file.is_file() and not staged_file.is_symlink()):
                        evidence.pop(name, None)
                        continue
                    backup = staging / ('backup-' + filename)
                    if target.is_file():
                        shutil.copy2(target, backup)
                        backups.append((target, backup))
                    else:
                        backups.append((target, None))
                    os.replace(staged_file, target)
                    evidence[name] = _sha256_file(target)
                refreshed['motion_evidence_sha256'] = evidence
                temporary = out / 'preview-diagnostics.json.tmp'
                temporary.write_text(json.dumps(refreshed, ensure_ascii=False, indent=2), encoding='utf-8')
                temporary.replace(out / 'preview-diagnostics.json')
            except Exception:
                # Restore atomically with os.replace: the backup rename swaps
                # whatever sits at the target path in one operation and never
                # follows a link into bytes outside the evidence directory.
                for target, backup in reversed(backups):
                    try:
                        if backup is not None and backup.is_file():
                            os.replace(backup, target)
                        elif target.is_file() or target.is_symlink():
                            target.unlink()
                    except OSError:
                        pass
                raise
        else:
            temporary = out / 'preview-diagnostics.json.tmp'
            temporary.write_text(json.dumps(refreshed, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(out / 'preview-diagnostics.json')
        return refreshed
    finally:
        shutil.rmtree(staging, ignore_errors=True)
