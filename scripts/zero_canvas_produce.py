"""Generic zero-canvas production driver for the approved P4 10-31 batch:
prepare -> auto-calibrate -> compile -> rig -> contour_backing -> render,
reusing scripts/canvas_to_spine.run_preview end to end. No hand tuning: uniform
motion_scale 1.0 unless SEED_SCALES is given; the calibrator converges into the
healthy band.

Usage:
  python scripts/zero_canvas_produce.py --run-dir PATH [--preset heavy_weapon_full]

--run-dir is the portrait zero-canvas directory whose joint-intake was
assembled by scripts/zero_canvas_bind.py. The character identity is derived
from the directory layout and verified against the trusted batch roster's
registered foreground SHA-256 inside run_preview; there is no free-form
override. The batch runs under the eligibility-checked p4-pending-review
policy: while the preview is produced only the two P4 hard gates (rest-frame
pixel fidelity, two independent moving groups) block; everything else is a
per-portrait review note. run_preview itself stages, gates and publishes
atomically: a failed attempt is quarantined next to the run directory and
never reaches production/. Signoff, lock and export never see lenient
preview-time values.
"""
import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAFE_ID = re.compile(r'^[A-Za-z0-9_-]{1,64}$')


def resolve_run_dir(raw):
    """Confine the run directory inside the workspace root: absolute paths are
    allowed but never escape the root, and no symlink may teleport out."""
    try:
        run = Path(raw).expanduser().resolve()
    except OSError as exc:
        raise ValueError('run directory is not resolvable: {}'.format(exc))
    try:
        run.relative_to(ROOT)
    except ValueError:
        raise ValueError('run directory must stay inside the workspace root: {}'.format(run))
    return run


def derive_character(run):
    """Identity comes from the directory layout only: the numeric batch id is
    the parent of the zero-canvas run directory. There is no override."""
    if run.name != 'zero-canvas':
        raise ValueError('run directory must be the zero-canvas folder of a batch portrait')
    return validate_character(run.parent.name)


def validate_character(name):
    if not SAFE_ID.match(name or ''):
        raise ValueError('character must match {}: {!r}'.format(SAFE_ID.pattern, name))
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path,
                        help='portrait zero-canvas directory inside the workspace root')
    parser.add_argument('--preset', default='heavy_weapon_full')
    args = parser.parse_args()
    try:
        run = resolve_run_dir(args.run_dir)
        character = derive_character(run)
    except ValueError as exc:
        raise SystemExit(str(exc))
    preset = args.preset

    from src.gates.p4_batch import P4_REVIEW_POLICY, is_p4_review_character
    if not is_p4_review_character(character):
        raise SystemExit('{} is not an approved P4 batch character; this driver only produces '
                         'the 10-31 pending-review batch'.format(character))
    intake = run / 'joint-intake'
    production = run / 'production'
    if production.exists() or production.is_symlink():
        raise SystemExit('production already exists; move it away first')
    plan = json.loads((intake / 'plan.json').read_text())
    seed_path = os.environ.get('SEED_SCALES')
    if seed_path:
        seeds = json.loads(Path(seed_path).read_text())
        for module in plan['modules']:
            module['motion_scale'] = seeds.get(module['id'], 1.0)
    else:
        for module in plan['modules']:
            module['motion_scale'] = 1.0
    from src.pipeline.safe_fs import atomic_write_json
    atomic_write_json(run / 'production-seed-plan.json', plan, within=run)

    state = {'character': character, 'stages': {}, 'auto_calibrate': True,
             'review_mode': P4_REVIEW_POLICY, 'status': 'running'}

    def fail(kind, detail, exit_code=1):
        state['status'] = 'failed'
        state['failure'] = kind
        # run_preview already quarantined its staging output; this driver only
        # records the failure state next to the run directory and exits non-zero.
        atomic_write_json(run / 'produce-state-failed.json', state, within=run)
        print(character, kind, detail[:1200], flush=True)
        raise SystemExit(exit_code)

    try:
        from scripts.canvas_to_spine import P4HardGateFailure, run_preview
        # Pilot-trial rest exemption (lead decision 2026-12-09): the 18th
        # portrait intake is produced for motion review while its static rest
        # gauge still measures a nonzero rgbOnly deviation. The exemption
        # records the measurement into the production diagnostics; the gate
        # verdict stays failed and signoff/lock/export never consume this.
        if os.environ.get('ZERO_CANVAS_PILOT_TRIAL') == '1':
            # Opt-in only: an operator who consciously runs a pilot trial sets
            # this variable. Without it the rest gauge fails closed exactly as
            # before — batch production must never silently waive.
            from src.pipeline.canvas_ownership import set_pilot_rest_exemption
            set_pilot_rest_exemption(dict(
                reason='pilot trial produce 2026-12-09: rest gauge rgbOnly deviation recorded as '
                       'known deficiency; verdict unchanged, signoff/lock/export not opened'))
        from src.studio.vision_schema import VisionReviewRequired
        diagnostics = run_preview(
            intake / 'parts', run / 'production-seed-plan.json', production, evidence_root=ROOT,
            character=character, preset=preset, auto_calibrate=True, review_policy=P4_REVIEW_POLICY)
        calibration = json.loads((production / 'calibration/calibration-report.json').read_text())
        state['stages']['calibration'] = {
            'converged': calibration['converged'],
            'rounds': len(calibration['rounds']),
            'final_scales': calibration.get('final_scales'),
            'unresolved': calibration.get('unresolved')}
        contour = (diagnostics.get('cleanup') or {}).get('contour_backing') or {}
        state['stages']['contour'] = {
            'needs_review': contour.get('needs_review', []),
            'advisory': bool(contour.get('advisory')),
            'patches': len(contour.get('patches', [])),
            'placementWarnings': diagnostics.get('placement_warnings', [])}
        state['stages']['render'] = {
            'files_complete': diagnostics.get('files_complete'),
            'loop_seam_max_diff': diagnostics.get('loop_seam_max_diff'),
            'motion_floor': (diagnostics.get('motion_floor') or {}).get('status'),
            'review_gates': diagnostics.get('review_gates'),
            'review_warnings': diagnostics.get('review_warnings'),
            'exposure_stress': (diagnostics.get('exposure_stress') or {}).get('status')
                if isinstance(diagnostics.get('exposure_stress'), dict) else diagnostics.get('exposure_stress'),
            'placement_warnings': diagnostics.get('placement_warnings')}
        state['status'] = 'rendered'
        # Surface seams the local contour flushing could not back as a standard
        # occluded-backing work order for the AI-fill intake chain.
        backing_todo = contour.get('backing_todo') or []
        atomic_write_json(run / 'occluded-backing-todo.json',
                          {'version': 1, 'entries': backing_todo}, within=run)
        atomic_write_json(production / 'produce-state.json', state, within=production)
        print(character, 'RENDER_DONE', json.dumps(state['stages']['render'], ensure_ascii=False)[:1200], flush=True)
    except P4HardGateFailure as exc:
        state['error'] = {'code': 'HARD_GATES_FAILED', 'review_gates': exc.diagnostics.get('review_gates')}
        fail('HARD_GATES_FAILED', json.dumps({'review_gates': exc.diagnostics.get('review_gates')},
                                             ensure_ascii=False)[:900])
    except VisionReviewRequired as exc:
        code = getattr(exc, 'code', None) or 'VISION_BLOCKED'
        state['error'] = {'code': code, 'message': str(exc), 'details': getattr(exc, 'details', None)}
        fail(code, str(exc))
    except SystemExit:
        raise
    except Exception:
        state['error'] = {'traceback': traceback.format_exc()[-3000:]}
        fail('FAILED', traceback.format_exc()[-1200:])


if __name__ == '__main__':
    main()
