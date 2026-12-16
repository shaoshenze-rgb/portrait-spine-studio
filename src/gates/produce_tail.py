"""Shared produce-tail: unified gate contract evaluation, joint dislocation
measurement and the L3 evidence pack. Used by canvas_to_spine produce and by
the read-only recompute replay for already-rendered productions.

Ordering contract: z-order evidence collected from ownership recipes must be
merged into diagnostics BEFORE the contract evaluates, or undecided rows can
never reach the yellow light (M4a).
"""
from __future__ import annotations

import json
from pathlib import Path


def collect_zorder_evidence(material, evidence_root, out):
    rows = []
    try:
        from src.gates.review_binding import resolve_evidence_path
        seen = set()
        for part in material.get('parts') or []:
            provenance = (part.get('canvasLayer') or {}).get('provenance') or {}
            ownership = provenance.get('ownership') or {}
            if not ownership.get('file'):
                continue
            try:
                recipe_path = resolve_evidence_path(ownership['file'], root=evidence_root or Path(out).parent)
            except Exception:
                continue
            if recipe_path in seen or not recipe_path.is_file():
                continue
            seen.add(recipe_path)
            try:
                recipe_data = json.loads(recipe_path.read_text(encoding='utf-8'))
            except Exception:
                continue
            for depth_rows in recipe_data.get('foreground_order') or []:
                rows.extend(depth_rows.get('inversions') or [])
                for row in depth_rows.get('undecided') or []:
                    row = dict(row)
                    row.setdefault('confidence', 'undecided')
                    rows.append(row)
    except Exception:
        pass
    return rows


def collect_backing_pairs(diagnostics, material, out):
    """Collect every backing/foreground comparison pair mandated for L3 review.

    A pair is usable only when the backing layer written by contour backing,
    its recorded contact bounding box, and the rest-composite foreground image
    are all present. Incomplete rows are skipped rather than inventing
    substitute evidence; complete rows are never arbitrarily truncated.
    """
    out = Path(out)
    backing_pairs = []
    backing_report = (diagnostics.get('cleanup') or {}).get('contour_backing') or {}
    backing_dir = out / 'contour-backing/layers'
    front_source = material.get('source')
    for patch in backing_report.get('patches') or []:
        rear_png = backing_dir / '{}.png'.format(patch.get('rear'))
        bbox = patch.get('contact_bbox')
        if rear_png.is_file() and bbox and front_source and Path(front_source).is_file():
            backing_pairs.append((str(rear_png), str(front_source), bbox))
    return backing_pairs


def run_gate_tail(out, *, renderer, plan, diagnostics, material, rig_spec, spine_file,
                  evidence_root=None, measure=True, write_evidence=True):
    """Evaluate the gate contract for one production directory and write
    gate-contract.json plus the evidence pack into it. Returns the updated
    diagnostics payload (the caller persists preview-diagnostics.json)."""
    out = Path(out)
    zorder_rows = collect_zorder_evidence(material, evidence_root, out)
    if zorder_rows:
        diagnostics.setdefault('ownership', {})['foreground_order_inversions'] = zorder_rows

    # Pivot-fallback disclosure (stage 2): when generation could not prove a
    # hinge and fell back to a semantic anchor, the human reviewer must see it
    # — the plan carries pivot_inferred per module; L2 yellow, never blocking.
    inferred = [{'module': m.get('id'), 'detail': m.get('pivot_inferred')}
                for m in (plan or {}).get('modules', []) if m.get('pivot_inferred')]
    if inferred:
        notes = diagnostics.setdefault('review_warnings', [])
        for row in inferred:
            note = '支点为回退推断（{}：{}）——无法证明铰点，人工终检请重点核对关节'.format(
                row['module'], row['detail'])
            if note not in notes:
                notes.append(note)

    joint_report = None
    if measure:
        from src.gates.joint_dislocation import measure as measure_joints
        prepared_dir = out / 'prepared'
        if (prepared_dir / 'layers').is_dir() and plan:
            try:
                joint_report = measure_joints(renderer, plan, prepared_dir)
            except Exception as exc:
                joint_report = {'measured': False, 'pairs': [], 'reason': str(exc)}

    from src.gates.contract import evaluate as evaluate_gate_contract
    canvas_size = None
    try:
        canvas_size = (int(renderer.source_width), int(renderer.source_height))
    except Exception:
        pass
    verdict = evaluate_gate_contract(
        diagnostics, joint_report=joint_report, canvas_size=canvas_size,
        export_valid=bool(spine_file))
    diagnostics['gate_contract'] = {
        'gate_version': verdict['gate_version'],
        'traffic_light': verdict['traffic_light'],
        'hard_failures': verdict['hard_failures'],
        'warn_count': len(verdict['warn']),
    }
    (out / 'gate-contract.json').write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding='utf-8')

    if joint_report is not None:
        diagnostics['joint_dislocation'] = {
            'measured': joint_report.get('measured'),
            'pairs': [{**{k: row.get(k) for k in ('child', 'parent', 'motion_type', 'measurable',
                                                 'max_separation_px', 'worst_time', 'exempt', 'reason')
                          if k in row},
                       **({'hinge': row['hinge']} if isinstance(row.get('hinge'), dict) else {})}
                      for row in joint_report.get('pairs', [])],
        }

    if write_evidence:
        try:
            from src.gates.evidence import write_evidence_pack
            backing_pairs = collect_backing_pairs(diagnostics, material, out)
            inventory = write_evidence_pack(
                out, renderer=renderer, rig_dir=renderer.rig_dir, joint_report=joint_report,
                backing_pairs=backing_pairs,
                overlay_image=material.get('source'), rig_spec=rig_spec)
            diagnostics['evidence_pack'] = inventory
        except Exception as exc:
            diagnostics['evidence_pack'] = {'error': str(exc)}
    return diagnostics
