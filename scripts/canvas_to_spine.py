#!/usr/bin/env python3
"""Existing Canvas parts -> typed Spine rig -> eight-second offline preview.

No Canvas requests, service process, ownership slicing or automatic signoff.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.canvas_layer_rig import compile_canvas_layer_bindings
from src.pipeline.build_rig import build_rig
from src.render.renderer import SpineRenderer, find_ffmpeg, write_preview_mp4, over_bg
from src.export.exporter import export_standalone_html
from src.gates.contact_motion import (compare_premultiplied_rgba as _diff,
                                     premultiply_rgba as _pm, rest_difference_pass)
from src.gates.p4_batch import P4_REVIEW_POLICY


class P4HardGateFailure(RuntimeError):
    """The P4 pending-review preview rendered but its two hard gates could not
    be verified: the staging output was quarantined and nothing was published.
    Carries the gate evidence for the caller's failure report."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics or {}
        super().__init__('P4 hard gates failed: {}'.format(
            json.dumps(self.diagnostics.get('review_gates'), ensure_ascii=False)))



_C2S_RENDERER = None


def _c2s_ensure_pythonpath() -> None:
    root_str = str(ROOT)
    cur = os.environ.get('PYTHONPATH', '')
    parts = [x for x in cur.split(os.pathsep) if x]
    if root_str not in parts:
        os.environ['PYTHONPATH'] = os.pathsep.join([root_str] + parts)


def _c2s_worker_count(total_frames: int, long_edge: int) -> int:
    if total_frames <= 12 or long_edge <= 360 or multiprocessing.current_process().name != 'MainProcess':
        return 1
    cpus = os.cpu_count() or 4
    return max(1, min(12, cpus - 2, total_frames))


def _c2s_init_worker(rig_dir_str: str, render_scale: float) -> None:
    global _C2S_RENDERER
    _C2S_RENDERER = SpineRenderer(rig_dir_str, render_scale=render_scale)


def _c2s_render_time_worker(t: float):
    assert _C2S_RENDERER is not None
    return t, _C2S_RENDERER.frame(t)


def _c2s_render_dual_rgb_worker(task):
    idx, t = task
    assert _C2S_RENDERER is not None
    pm = _C2S_RENDERER.frame(t)
    dark = over_bg(pm, (17, 17, 17))
    light = over_bg(pm, (221, 221, 221))
    h, w = dark.shape[:2]
    ew, eh = w + (w % 2), h + (h % 2)
    if ew != w or eh != h:
        d_pad = np.full((eh, ew, 3), (17, 17, 17), dtype=np.uint8)
        l_pad = np.full((eh, ew, 3), (221, 221, 221), dtype=np.uint8)
        d_pad[:h, :w] = dark
        l_pad[:h, :w] = light
        dark, light = d_pad, l_pad
    return idx, np.ascontiguousarray(dark).tobytes(), np.ascontiguousarray(light).tobytes()


def _render_times_parallel(rig_dir: Path, times, *, render_scale: float, workers: int):
    if workers <= 1:
        ren = SpineRenderer(rig_dir, render_scale=render_scale)
        return {t: ren.frame(t) for t in times}
    _c2s_ensure_pythonpath()
    out = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_c2s_init_worker, initargs=(str(rig_dir), render_scale)) as pool:
        for t, frame in pool.map(_c2s_render_time_worker, times):
            out[t] = frame
    return out


def _preview_ffmpeg_cmd(ffmpeg_bin: str, out_path: Path, ew: int, eh: int, fps: int):
    return [
        ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{ew}x{eh}', '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an',
        str(out_path),
    ]


def _stream_dual_preview_mp4s(rig_dir: Path, dark_path: Path, light_path: Path, *, total: int, fps: int, render_scale: float, ffmpeg_bin: str, workers: int) -> None:
    probe = SpineRenderer(rig_dir, render_scale=render_scale)
    ew = probe.width + (probe.width % 2)
    eh = probe.height + (probe.height % 2)
    p_dark = subprocess.Popen(_preview_ffmpeg_cmd(ffmpeg_bin, dark_path, ew, eh, fps), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    p_light = subprocess.Popen(_preview_ffmpeg_cmd(ffmpeg_bin, light_path, ew, eh, fps), stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    tasks = [(i, i / float(fps)) for i in range(total)]
    try:
        assert p_dark.stdin is not None and p_light.stdin is not None
        if workers <= 1:
            for idx, t in tasks:
                pm = probe.frame(t)
                dark = over_bg(pm, (17, 17, 17))
                light = over_bg(pm, (221, 221, 221))
                if ew != probe.width or eh != probe.height:
                    d_pad = np.full((eh, ew, 3), (17, 17, 17), dtype=np.uint8)
                    l_pad = np.full((eh, ew, 3), (221, 221, 221), dtype=np.uint8)
                    d_pad[:probe.height, :probe.width] = dark
                    l_pad[:probe.height, :probe.width] = light
                    dark, light = d_pad, l_pad
                p_dark.stdin.write(np.ascontiguousarray(dark).tobytes())
                p_light.stdin.write(np.ascontiguousarray(light).tobytes())
                if idx % max(1, fps) == 0:
                    print(f'render {idx}/{total}', flush=True)
        else:
            _c2s_ensure_pythonpath()
            in_flight = max(workers * 2, 16)
            pending = deque()
            it = iter(tasks)
            with ProcessPoolExecutor(max_workers=workers, initializer=_c2s_init_worker, initargs=(str(rig_dir), render_scale)) as pool:
                for _ in range(min(in_flight, total)):
                    pending.append(pool.submit(_c2s_render_dual_rgb_worker, next(it)))
                while pending:
                    idx, d_bytes, l_bytes = pending.popleft().result()
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.append(pool.submit(_c2s_render_dual_rgb_worker, nxt))
                    p_dark.stdin.write(d_bytes)
                    p_light.stdin.write(l_bytes)
                    if idx % max(1, fps) == 0:
                        print(f'render {idx}/{total}', flush=True)
        p_dark.stdin.close()
        p_light.stdin.close()
        err_d = p_dark.stderr.read().decode('utf-8', errors='replace') if p_dark.stderr else ''
        err_l = p_light.stderr.read().decode('utf-8', errors='replace') if p_light.stderr else ''
        if p_dark.wait() != 0:
            raise RuntimeError(f'preview-dark encode failed: {err_d}')
        if p_light.wait() != 0:
            raise RuntimeError(f'preview-light encode failed: {err_l}')
    finally:
        for proc in (p_dark, p_light):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stderr is not None:
                proc.stderr.close()


class FrameSequence:
    """The existing encoder's sequence interface, backed by a temporary mmap."""
    def __init__(self, frames): self.frames = frames
    def __len__(self): return len(self.frames)
    def __getitem__(self, index): return self.frames[index]
    def __iter__(self): return iter(self.frames)


def _motion_default_root(explicit):
    return Path(explicit) if explicit else None
def _refresh_published_preview_evidence(out, diagnostics):
    """Recompute evidence digests after publish-time path rewrites.

    Four evidence files are JSON payloads that may contain absolute paths:
    the plan, the final parts manifest, the rig spec and the rig build report.
    Rewriting those paths necessarily changes their bytes, so a publish that
    only rewrote paths would leave motion_evidence_sha256 pointing at the
    pre-rename staging bytes. This helper re-digests exactly the files the
    renderer bound at generation time and atomically rewrites diagnostics in
    the final output. Binary evidence (frames, contact sheets, previews) is
    path-independent and is not rehashed or rewritten.
    """
    from src.pipeline.safe_fs import atomic_write_json
    import hashlib

    out = Path(out).resolve()
    diagnostics_path = out / 'preview-diagnostics.json'
    if not diagnostics_path.is_file():
        return {}
    stored = json.loads(diagnostics_path.read_text(encoding='utf-8'))
    evidence = dict(stored.get('motion_evidence_sha256') or {})
    if not stored.get('parts_dir'):
        return evidence
    parts_dir = Path(stored['parts_dir']).resolve()
    try:
        parts_dir.relative_to(out)
    except ValueError as exc:
        raise RuntimeError('published parts_dir escapes the preview output: {}'.format(parts_dir)) from exc
    rig_dir = out / 'rig'
    candidates = {'plan': out / 'motion-plan.json', 'parts': parts_dir / 'parts.json',
                  'spec': out / 'rig-spec/rig-spec.json', 'build': rig_dir / 'rig-build-report.json'}
    build_report = rig_dir / 'rig-build-report.json'
    if build_report.is_file():
        try:
            spine_file = json.loads(build_report.read_text(encoding='utf-8')).get('spineFile')
        except ValueError:
            spine_file = None
        if isinstance(spine_file, str) and spine_file and Path(spine_file).name == spine_file:
            candidates['spine'] = rig_dir / spine_file
    for name, file in candidates.items():
        if file.is_file():
            evidence[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    stored['motion_evidence_sha256'] = evidence
    atomic_write_json(diagnostics_path, stored, within=out)
    if isinstance(diagnostics, dict):
        diagnostics['motion_evidence_sha256'] = dict(evidence)
    return evidence


def run_preview(parts_dir, plan_path, out_dir, *, evidence_root=None,
                character='canvas_layers', preset='agile_full', fps=30, gain=1.0,
                cleanup=False, tweaks=None, recover_missing=True, motion_floor_required=False,
                auto_calibrate=False, motion_defaults_dir=None, review_policy=None, _staged=False):
    """Under the P4 pending-review policy the preview is always rendered into
    a fresh randomly-named staging directory next to the output, verified
    against the two hard gates, and only then published with a single atomic
    rename. A failed attempt is quarantined and never reaches the output path;
    direct API callers and both CLIs share exactly this guarantee."""
    if review_policy == P4_REVIEW_POLICY and not _staged:
        from src.pipeline.safe_fs import atomic_write_json, make_staging_dir, rewrite_absolute_path_prefixes
        from src.gates.p4_batch import is_p4_review_character, p4_hard_gates_pass, verify_p4_material

        parts_dir_check = Path(parts_dir).resolve()
        if not is_p4_review_character(character):
            raise ValueError('review policy {} is restricted to the approved P4 batch characters; '
                             '{} is not eligible'.format(P4_REVIEW_POLICY, character))
        intake_material = json.loads((parts_dir_check / 'parts.json').read_text(encoding='utf-8'))
        verify_p4_material(character, intake_material.get('originalSourceSHA256'))
        out = Path(out_dir).resolve()
        if out.exists() or out.is_symlink():
            raise ValueError('Use a new output directory; existing previews are preserved')
        staging = make_staging_dir(out.parent, prefix='.preview-staging-', within=out.parent)

        def quarantine():
            import shutil
            import time
            failed = out.parent / '.preview-failed-{}-{}'.format(os.getpid(), int(time.time() * 1000))
            if staging.exists():
                shutil.move(str(staging), str(failed))

        try:
            diagnostics = run_preview(
                parts_dir, plan_path, staging, evidence_root=evidence_root, character=character,
                preset=preset, fps=fps, gain=gain, cleanup=cleanup, tweaks=tweaks,
                recover_missing=recover_missing, motion_floor_required=motion_floor_required,
                auto_calibrate=auto_calibrate, motion_defaults_dir=motion_defaults_dir,
                review_policy=review_policy, _staged=True)
        except BaseException as exc:
            atomic_write_json(staging / 'preview-failed.json',
                              {'status': 'failed', 'reason': type(exc).__name__, 'message': str(exc)[:2000]},
                              within=staging)
            quarantine()
            raise
        if not p4_hard_gates_pass(diagnostics):
            failure = P4HardGateFailure(diagnostics)
            atomic_write_json(staging / 'preview-failed.json',
                              {'status': 'failed', 'reason': 'P4HardGateFailure',
                               'review_gates': diagnostics.get('review_gates')},
                              within=staging)
            quarantine()
            raise failure
        # Publish in one rename; the target was verified absent above, so a
        # pre-planted dangling symlink can never be followed. The rename is
        # atomic for the directory itself, but every JSON payload rendered
        # inside staging still records the pre-rename absolute location. A
        # published preview must be self-locating: rewrite those exact path
        # prefixes atomically before exposing the artifact as production, so
        # signoff re-checks can find the layered material instead of a
        # vanished .preview-staging-* directory.
        os.replace(staging, out)
        rewrite_report = rewrite_absolute_path_prefixes(out, staging, out, within=out.parent)
        if rewrite_report['remaining']:
            raise RuntimeError('published preview still references staging paths: {}'.format(
                rewrite_report['remaining']))
        serialized = json.dumps(diagnostics)
        path_spellings = []
        for pair in ((str(staging), str(out)),
                     (os.path.realpath(str(staging)), os.path.realpath(str(out)))):
            if pair[0] != pair[1] and pair not in path_spellings:
                path_spellings.append(pair)
        for old_path, new_path in path_spellings:
            serialized = serialized.replace(old_path, new_path)
        diagnostics = json.loads(serialized)
        _refresh_published_preview_evidence(out, diagnostics)
        return diagnostics
    return _run_preview_impl(parts_dir, plan_path, out_dir, evidence_root=evidence_root,
                             character=character, preset=preset, fps=fps, gain=gain, cleanup=cleanup,
                             tweaks=tweaks, recover_missing=recover_missing,
                             motion_floor_required=motion_floor_required,
                             auto_calibrate=auto_calibrate, motion_defaults_dir=motion_defaults_dir,
                             review_policy=review_policy, _staged=_staged)


def _run_preview_impl(parts_dir, plan_path, out_dir, *, evidence_root=None,
                      character='canvas_layers', preset='agile_full', fps=30, gain=1.0,
                      cleanup=False, tweaks=None, recover_missing=True, motion_floor_required=False,
                      auto_calibrate=False, motion_defaults_dir=None, review_policy=None, _staged=False):
    parts_dir, plan_path = Path(parts_dir).resolve(), Path(plan_path).resolve()
    out = Path(out_dir).resolve()
    if not isinstance(fps, int) or fps <= 0: raise ValueError('fps must be a positive integer')
    if not character or Path(character).name != character or character in ('.', '..'):
        raise ValueError('character must be a single file name')
    from src.gates.p4_batch import is_p4_review_character
    if review_policy == P4_REVIEW_POLICY:
        # The lenient P4 pending-review policy is bound to the trusted batch
        # list, never to a caller-controlled flag alone.
        if not is_p4_review_character(character):
            raise ValueError('review policy {} is restricted to the approved P4 batch characters; '
                             '{} is not eligible'.format(P4_REVIEW_POLICY, character))
        # Bind the batch identity to the actual material, not the caller's word:
        # the normalized foreground SHA-256 inside the intake parts manifest
        # must match the roster registration for this exact character.
        from src.gates.p4_batch import verify_p4_material
        intake_material = json.loads((parts_dir / 'parts.json').read_text(encoding='utf-8'))
        verify_p4_material(character, intake_material.get('originalSourceSHA256'))
    elif review_policy is not None:
        raise ValueError('unknown review policy: {!r}'.format(review_policy))
    ffmpeg = find_ffmpeg()
    if not ffmpeg: raise RuntimeError('ffmpeg is required for the eight-second preview')
    root = Path(evidence_root).resolve() if evidence_root else Path(os.path.commonpath([parts_dir, plan_path.parent]))
    # Existing compiler keeps all binding evidence under its declared root.
    out.relative_to(root)
    # A staged P4 recursion renders into the fresh staging directory the
    # wrapper just created; the emptiness proof is the wrapper's publish
    # contract, so only direct callers hit the preservation guard.
    if out.exists() and not _staged:
        raise ValueError('Use a new output directory; existing previews are preserved')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    source_parts_dir = parts_dir
    from src.studio.character_motion_defaults import merge_saved_motion_tweaks
    from src.pipeline.module_rig import canvas_motion_policy
    tweaks = merge_saved_motion_tweaks(parts_dir, plan, tweaks, _motion_default_root(motion_defaults_dir),
                                       character=character)
    requests, effective = canvas_motion_policy(plan, tweaks)
    material_tweaks = {'layers': (tweaks or {}).get('layers', {})}
    from src.pipeline.canvas_layer_cleanup import inspect_canvas_parts_warnings, prepare_canvas_parts
    if plan.get('general_rig') is True:
        cleanup = True
        motion_floor_required = True
    if review_policy == P4_REVIEW_POLICY:
        # The P4 pending-review contract is meaningless without the general rig
        # and its measured motion floor: never let a degenerate plan slide
        # through with vacuously passing gates.
        if plan.get('general_rig') is not True:
            raise ValueError('{} requires general_rig plans; refusing vacuous preview'.format(P4_REVIEW_POLICY))
    if cleanup or tweaks:
        parts_dir, plan, cleanup_report = prepare_canvas_parts(parts_dir, plan, out/'prepared',
            evidence_root=root, cleanup=cleanup, tweaks=material_tweaks, recover_missing=recover_missing)
    else:
        cleanup_report = inspect_canvas_parts_warnings(parts_dir, evidence_root=root, plan=plan)
    if auto_calibrate and plan.get('general_rig') is True:
        from src.pipeline.motion_calibrator import calibrate_general_plan
        plan, calibration_report = calibrate_general_plan(
            parts_dir, plan, out / 'calibration', evidence_root=root, character=character,
            preset=preset, source_parts_dir=source_parts_dir,
            tolerate_backing_needs_review=review_policy == P4_REVIEW_POLICY)
        (out / 'calibration').mkdir(parents=True, exist_ok=True)
        (out / 'calibration/calibration-report.json').write_text(
            json.dumps(calibration_report, ensure_ascii=False, indent=2))
        (out / 'plan-calibrated.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2))
        cleanup_report['auto_calibration'] = {
            'converged': calibration_report['converged'],
            'rounds': len(calibration_report['rounds']),
            'report': 'calibration/calibration-report.json'}
    rig_spec = compile_canvas_layer_bindings(parts_dir, plan, out / 'rig-spec',
        evidence_root=root, character=character, strict_placement=False, motion_floor_required=motion_floor_required)
    baseline_rig = out / 'rig'
    if any(value != 1 for value in effective.values()):
        baseline_rig = out / 'stress-baseline'
        build_rig(parts_dir, rig_spec, baseline_rig, preset=preset, gain=gain)
    rig_spec['canvas_motion_ratios'] = effective
    rig_spec['canvas_motion_requests'] = requests
    (out/'rig-spec/rig-spec.json').write_text(json.dumps(rig_spec, ensure_ascii=False, indent=2))
    build_rig(parts_dir, rig_spec, out / 'rig', preset=preset, gain=gain)
    backed = False
    if rig_spec['moduleContract'].get('generalRig'):
        backed_parts, backed_spec, backing_report = build_contour_candidate(
            parts_dir, plan, rig_spec, out, root, preset, gain, source_parts_dir=source_parts_dir,
            advisory=review_policy == P4_REVIEW_POLICY)
        if backed_parts != parts_dir:
            backed = True
            parts_dir, rig_spec = backed_parts, backed_spec
        cleanup_report['contour_backing'] = backing_report
    material = json.loads((parts_dir / 'parts.json').read_text(encoding='utf-8'))
    if motion_floor_required and not backed:
        _synchronize_exposed_contacts(out, parts_dir, material, rig_spec, baseline_rig)
    return render_preview(parts_dir, out/'rig', out, fps=fps, rig_spec=rig_spec,
                          plan_path=plan_path, cleanup_report=cleanup_report, stress_rig_dir=baseline_rig,
                          evidence_root=root, motion_floor_required=motion_floor_required, plan=plan,
                          review_policy=review_policy)


def build_contour_candidate(parts_dir, plan, spec, out, root, preset, gain, *, source_parts_dir=None,
                            advisory=False):
    from src.pipeline.contour_backing import (measure_contact_travel, measure_motion_exposure,
                                              measure_slot_travel, prepare_contour_backing)
    from src.studio.vision_schema import VisionReviewRequired

    # Advisory mode only ever activates through the eligibility-checked P4
    # pending-review policy in run_preview: an over-limit seam is left unbacked
    # and reported per portrait in review_warnings instead of blocking the
    # preview. Every other caller keeps the hard gate.
    if advisory not in (True, False):
        raise ValueError('advisory must be a boolean')
    rig = out / 'rig'
    renderer = SpineRenderer(rig)
    travel = measure_slot_travel(renderer.sk, spec['duration'], spec['fps'])
    folder = out / 'contour-backing'
    contract_modules = (spec.get('moduleContract') or {}).get('modules')
    contacts = measure_contact_travel(renderer.sk, (renderer.origin_x, renderer.origin_y),
                                      spec['duration'], spec['fps'], parts_dir, travel,
                                      evidence_root=root, source_parts_dir=source_parts_dir,
                                      contract_modules=contract_modules)
    parts, report = prepare_contour_backing(parts_dir, travel, folder, evidence_root=root,
                                           contact_travel=contacts, source_parts_dir=source_parts_dir,
                                           contract_modules=contract_modules)
    report['slot_travel_px'] = travel
    if report.get('displacement_warnings') and advisory:
        report['advisory'] = True

    def check_exposure(final_renderer):
        # Measured on the rig that will actually be published, after any backing.
        exposure = measure_motion_exposure(final_renderer, spec['duration'], spec['fps'])
        report['motion_exposure'] = exposure
        if not exposure['passed']:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'limit-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
            error = VisionReviewRequired(
                '动作中出现露底：最多 {} 个原本不透明的像素变成了封闭透明洞（t={}s）'.format(
                    exposure['enclosed_holes_max'], exposure['time_s']))
            error.code = 'CONTOUR_BACKING_LIMIT'
            raise error

    if parts == parts_dir:
        check_exposure(renderer)
        return parts_dir, spec, report
    rest = renderer.frame(0)
    del renderer
    revised = compile_canvas_layer_bindings(parts, plan, folder / 'rig-spec', evidence_root=root,
        character=spec['character'], strict_placement=False, motion_floor_required=True)
    for key in ('canvas_motion_ratios', 'canvas_motion_requests'):
        if key in spec:
            revised[key] = spec[key]
    candidate = folder / 'rig'
    try:
        build_rig(parts, revised, candidate, preset=preset, gain=gain)
    except VisionReviewRequired as exc:
        report['rejected'] = str(exc)
        raise _contour_rejection(report)
    candidate_renderer = SpineRenderer(candidate)
    comparison = _diff(candidate_renderer.frame(0), rest)
    report['rendered_rest_delta'] = comparison
    if not rest_difference_pass(comparison):
        report['rejected'] = 'rendered_rest_changed'
        raise _contour_rejection(report)
    check_exposure(candidate_renderer)
    del candidate_renderer
    rig.rename(folder / 'original-rig')
    candidate.rename(rig)
    (out / 'rig-spec/rig-spec.json').write_text(json.dumps(revised, ensure_ascii=False, indent=2))
    return parts, revised, report


def _contour_rejection(report):
    """A rejected contour candidate is a hard failure everywhere: it must block
    the preview, signoff, lock and export instead of silently rendering the
    unbacked rig."""
    from src.studio.vision_schema import VisionReviewRequired
    error = VisionReviewRequired('轮廓补底被拒收，阻断预览：{}'.format(report['rejected']))
    error.code = 'CONTOUR_BACKING_REJECTED'
    error.details = {'contour_backing': {key: report[key]
                                         for key in ('rejected', 'needs_review', 'patches') if key in report}}
    return error


def _synchronize_exposed_contacts(out, parts_dir, material, spec, baseline):
    from src.pipeline.build_rig import hardware_world_violations
    from src.gates.contact_motion import exposed_overlap_pairs, select_non_transitive_pairs, try_sync_pair, two_hand_grips
    from src.gates.preview_diagnostics import inspect_exposure_stress

    rig = out / 'rig'
    contract = spec['moduleContract']
    modules = contract['modules']
    duration = float(spec['duration'])
    times = [index * .5 for index in range(round(duration * 2))]
    renderer = SpineRenderer(rig)
    pressure, _ = inspect_exposure_stress(renderer, parts_dir, material, modules, times, gains=(1.,))
    pairs = exposed_overlap_pairs(pressure, parts_dir, material, modules)
    ik_bones = {bone for constraint in spec.get('ik', []) for bone in [*constraint['bones'], constraint['target']]}
    grips = {name for group in two_hand_grips(contract.get('contacts', [])) for name in group}
    grips |= {row['parent'] for row in modules if row['id'] in grips}
    protected = grips | {row['id'] for row in modules if row['bone'] in ik_bones}
    build_report = json.loads((rig / 'rig-build-report.json').read_text())
    selected, rejected = select_non_transitive_pairs(pairs, modules, protected,
                                                     ratios=spec.get('canvas_motion_ratios'), gain=build_report['gain'])
    accepted = []
    for pair in selected:
        revisions = []
        for location in dict.fromkeys([rig, baseline]):
            report = json.loads((location / 'rig-build-report.json').read_text())
            path = location / report['spineFile']
            candidate = try_sync_pair(json.loads(path.read_text()), modules, pair, duration, report['origin'])
            if candidate is None or (contract.get('generalRig') and hardware_world_violations(
                    candidate, contract, duration, spec['fps'], report.get('hardwareContours'),
                    pose_type=spec.get('pose_type'))):
                break
            revisions.append((path, candidate))
        else:
            for path, candidate in revisions:
                candidate['skeleton']['hash'] = hashlib.sha1(json.dumps(candidate, sort_keys=True).encode()).hexdigest()[:22]
                path.write_text(json.dumps(candidate, separators=(',', ':')) + chr(10))
            accepted.append(pair)
            continue
        rejected.append(pair)
    (out / 'contact-sync.json').write_text(json.dumps({'missing_backing_pairs': pairs, 'synced_pairs': accepted,
                                                       'rejected_pairs': rejected}, indent=2))


def render_preview(parts_dir, rig_dir, out_dir, *, fps=30, rig_spec=None, plan_path=None, cleanup_report=None,
                   stress_rig_dir=None, evidence_root=None, motion_floor_required=False, plan=None,
                   review_policy=None):
    """Same preview and diagnostics for Canvas and existing source-sliced rigs."""
    out=Path(out_dir).resolve();parts_dir=Path(parts_dir).resolve();rig_dir=Path(rig_dir).resolve()
    material=json.loads((parts_dir/'parts.json').read_text())
    report=json.loads((rig_dir/'rig-build-report.json').read_text())
    made={'report':report};character=report['character'];ffmpeg=find_ffmpeg()
    if not ffmpeg: raise RuntimeError('ffmpeg required')
    rig_spec=rig_spec or {};cleanup_report=cleanup_report or {}
    renderer = SpineRenderer(rig_dir)
    duration = float(made['report']['duration'])
    total = round(duration * fps)
    key_times = [0., 1.5, 3., 4.5, 6.]
    frames_at = {}
    long_edge = max(renderer.width, renderer.height)
    preview_scale = min(1.0, 1280.0 / float(long_edge)) if long_edge > 1600 else 1.0
    use_workers = _c2s_worker_count(total, long_edge)

    if preview_scale < 1.0 or use_workers > 1:
        # 1. Full native resolution (4K exact) for the 16 diagnostic/keyframe poses
        diag_times = sorted({round(i * 0.5, 6) for i in range(16)} | {round(t, 6) for t in key_times})
        diag_map = _render_times_parallel(rig_dir, diag_times, render_scale=1.0, workers=min(use_workers, len(diag_times)))
        dynamic_frames = {i * 0.5: diag_map[round(i * 0.5, 6)] for i in range(16)}
        for t in key_times:
            frames_at[t] = diag_map[round(t, 6)]
        frame_zero = diag_map[0.0]

        # 2. Stream preview-dark & preview-light MP4 directly into ffmpeg (zero 16GB temp memmap)
        _stream_dual_preview_mp4s(
            rig_dir,
            out / f'{character}-preview-dark.mp4',
            out / f'{character}-preview-light.mp4',
            total=total,
            fps=fps,
            render_scale=preview_scale,
            ffmpeg_bin=ffmpeg,
            workers=use_workers,
        )
    else:
        # Lightweight native path for small test canvases
        with tempfile.TemporaryDirectory(prefix='render-spool-', dir=out) as tmp:
            frames = np.memmap(Path(tmp) / 'frames.rgba', mode='w+', dtype='uint8',
                               shape=(total, renderer.height, renderer.width, 4))
            for i in range(total):
                frames[i] = renderer.frame(i / fps)
                if i % max(1, fps) == 0: print(f'render {i}/{total}', flush=True)
            dynamic_frames = {i*.5: frames[round(i*.5*fps)].copy() for i in range(16)}
            for t in key_times:
                frames_at[t] = (frames[round(t*fps)].copy() if round(t*fps) < total else renderer.frame(t))
            frame_zero = frames[0].copy()
            for theme, bg in [('dark', (17, 17, 17)), ('light', (221, 221, 221))]:
                write_preview_mp4(FrameSequence(frames), out / f'{character}-preview-{theme}.mp4',
                                  bg=bg, fps=fps, ffmpeg_bin=ffmpeg)
            del frames
    html = out / f'{character}-standalone-preview.html'
    export_standalone_html(out / 'rig', html, require_approved=False)
    snapshots = out / 'keyframes'; snapshots.mkdir()
    for t, frame in frames_at.items():
        Image.fromarray(over_bg(frame, (130, 130, 130))).save(snapshots / f't-{t:.1f}.png')
    if 'solidAlphaNormalization' in material:
        from src.pipeline.canvas_layer_cleanup import read_canvas_source
        source = Image.fromarray(read_canvas_source(material, evidence_root))
    elif any(((part.get('canvasLayer') or {}).get('provenance') or {}).get('operation')
             == 'canvas-source-attribution' for part in material.get('parts') or []):
        # Canvas mixed intakes are owned and validated against the normalized
        # artwork bytes; the raw PSD composite holds pre-normalization alpha
        # the solve deliberately redistributes, so it is not a valid gauge here.
        from src.pipeline.canvas_layer_cleanup import read_canvas_source
        source = Image.fromarray(read_canvas_source(material, evidence_root))
    else:
        source = Image.open(material.get('originalSource', material['source'])).convert('RGBA')
    panels = [('Original', over_bg(_pm(source), (130, 130, 130)))]
    panels += [(f't={t:.1f}s', over_bg(frame, (130, 130, 130))) for t, frame in frames_at.items()]
    tile_w, tile_h = 500, 690
    sheet = Image.new('RGB', (tile_w*3, tile_h*2), (130, 130, 130))
    draw = ImageDraw.Draw(sheet)
    for i, (label, array) in enumerate(panels):
        tile = Image.fromarray(array); tile.thumbnail((tile_w, tile_h-30))
        x, y = (i % 3)*tile_w, (i // 3)*tile_h
        sheet.paste(tile, (x+(tile_w-tile.width)//2, y+30))
        draw.text((x+12, y+8), label, fill=(255, 255, 255))
    sheet.save(out / 'contact-sheet-keyframes.jpg', quality=94)
    with Image.open(material['source']) as setup:
        reference = _pm(setup.convert('RGBA'))
    original_pm = _pm(source)
    # Canvas mixed-intake materials carry alpha-solved textures whose rest
    # composite cannot reproduce the artwork byte-exactly inside translucent
    # layer stacks. The approved relaxed gate (user approval 2026-12-08)
    # forgives premultiplied residuals up to 64 while any missing or extra
    # content pixel still fails; pure artist-PSD materials keep byte-exactness.
    pieces_for_provenance = material.get('pieces') or []
    canvas_intake_material = any(
        (piece.get('provenance') or {}).get('operation') == 'canvas-source-attribution'
        for piece in pieces_for_provenance)
    if not canvas_intake_material:
        canvas_intake_material = any(
            ((part.get('canvasLayer') or {}).get('provenance') or {}).get('operation')
            == 'canvas-source-attribution'
            for part in material.get('parts') or [])
    source_arr = np.asarray(source)
    reference_arr = np.asarray(Image.open(material['source']).convert('RGBA'))
    paths = [out/'rig'/'rig-build-report.json', out/'rig'/f'{character}.spine.json', html,
             out/f'{character}-preview-dark.mp4', out/f'{character}-preview-light.mp4']
    paths += list((out/'rig'/'images').glob('*.png'))
    from src.gates.preview_diagnostics import inspect_dynamic
    stress_renderer = (renderer if Path(stress_rig_dir).resolve() == rig_dir else SpineRenderer(stress_rig_dir)) if stress_rig_dir else None
    motion_floor = None
    # The baked motion plan is immutable evidence for every preview, not only
    # floor-scoped ones: the recheck digest chain anchors its bytes.
    (out/'motion-plan.json').write_text(json.dumps(plan or {}, ensure_ascii=False, indent=2), encoding='utf-8')
    if motion_floor_required and material.get('materialMode') == 'canvas_layers':
        from src.gates.motion_floor import inspect_motion_floor
        motion_floor = inspect_motion_floor(renderer.spine_path, rig_spec, material, plan or {},
                                            evidence_root=evidence_root, parts_root=parts_dir)
    dynamic = inspect_dynamic(renderer, dynamic_frames, np.asarray(source), out,
                              parts_dir=parts_dir, material=material, stress_renderer=stress_renderer)
    unadjusted_stress = None
    if motion_floor and motion_floor['status'] == 'pass' and motion_floor.get('qualified_reduction_module') and stress_renderer is not renderer:
        unadjusted_stress = dynamic.get('exposure_stress')
        dynamic = inspect_dynamic(renderer, dynamic_frames, np.asarray(source), out,
                                  parts_dir=parts_dir, material=material, stress_renderer=renderer)
    diagnostics = {
        'cleanup': cleanup_report, 'dynamic_checks': dynamic,
        'exposure_stress': dynamic.get('exposure_stress'),
        'dynamic_silhouette_ghost': dynamic.get('dynamic_silhouette_ghost'),
        'character': character, 'material_mode': material.get('materialMode','source_sliced'), 'duration': duration, 'fps': fps,
        'frame_count': total, 'files_complete': all(p.is_file() and p.stat().st_size > 0 for p in paths),
        'loop_seam_max_diff': _diff(frame_zero, renderer.frame(duration))['maxRGBA'],
        'rest_composite_diff': _diff(frame_zero, reference),
        'original_material_composite_diff': _diff(reference, original_pm),
        'original_rest_composite_diff': _diff(frame_zero, original_pm),
        'canvas_intake_material': canvas_intake_material,
        'setup_pose_composite_diff': _diff(renderer.frame(None), reference),
        'placement_warnings': rig_spec.get('placementWarnings', []),
        'advisory_notes': rig_spec.get('moduleContract', {}).get('advisoryNotes', {}),
        'source': str(material.get('originalSource', material['source'])), 'parts_dir': str(parts_dir), 'plan': str(plan_path),
        'new_canvas_calls': 0, 'visual_review': 'pending', 'export_approved': False,
        'files': {str(p.relative_to(out)): p.stat().st_size for p in paths},
    }
    from src.gates.human_preview import rest_fidelity_pass
    from src.studio.signoff_recheck import canvas_intake_material, refresh_rest_gate_evidence
    if canvas_intake_material(material):
        diagnostics = refresh_rest_gate_evidence(
            diagnostics, out=out, parts_dir=parts_dir, material=material,
            frame_zero=np.asarray(frame_zero), evidence_root=evidence_root)
    if motion_floor is not None:
        from src.gates.human_preview import REVIEW_POLICY, review_gates, review_warnings
        sync_path = out / 'contact-sync.json'
        if sync_path.is_file():
            diagnostics['contact_sync'] = json.loads(sync_path.read_text())
        if not rest_fidelity_pass(diagnostics):
            motion_floor['status'] = 'fail'
            from src.gates.contact_motion import canvas_intake_rest_pass, rest_difference_pass
            coverage = diagnostics.get('original_rest_coverage') or {}
            for key in ('original_material_composite_diff', 'original_rest_composite_diff'):
                failed = (not canvas_intake_rest_pass(diagnostics.get(key), coverage.get(key) or {})
                          if diagnostics.get('canvas_intake_material')
                          else not rest_difference_pass(diagnostics.get(key)))
                if failed:
                    motion_floor['issues'].append({'code': 'original_rest_composite_changed', 'comparison': key, **(diagnostics.get(key) or {})})
        diagnostics['source_sha256'] = material['originalSourceSHA256']
        diagnostics['motion_floor'] = motion_floor
        diagnostics['review_policy'] = review_policy or REVIEW_POLICY
        diagnostics['review_gates'] = review_gates(diagnostics)
        diagnostics['review_warnings'] = review_warnings(diagnostics)
        if unadjusted_stress is not None:
            diagnostics['unadjusted_exposure_stress'] = unadjusted_stress
    # The evidence digest chain is recorded for every published preview,
    # floor-scoped or not: signoff rechecks verify these exact bytes before
    # anything may be re-derived. spine is anchored by the immutable build
    # report's spineFile so a byte-level rig edit can never slip through.
    spine_file = (json.loads((rig_dir/'rig-build-report.json').read_text(encoding='utf-8')).get('spineFile')
                  if (rig_dir/'rig-build-report.json').is_file() else None)
    evidence_files = {'plan': out/'motion-plan.json', 'parts': parts_dir/'parts.json',
                      'spec': out/'rig-spec/rig-spec.json', 'build': rig_dir/'rig-build-report.json',
                      'stress_150': out/'stress-150-frame.jpg', 'seam': out/'seam-worst-crops.jpg',
                      'all_layers': out/'all-layers-sheet.jpg',
                      'preview_dark': out/f'{character}-preview-dark.mp4'}
    if isinstance(spine_file, str) and spine_file and Path(spine_file).name == spine_file:
        evidence_files['spine'] = rig_dir / spine_file
    diagnostics['motion_evidence_sha256'] = {
        name: hashlib.sha256(file.read_bytes()).hexdigest()
        for name, file in evidence_files.items() if file.is_file()
    }
    # The full six-gate general-rig verdict is the signoff vocabulary. A P4
    # pending-review preview deliberately stores no general_rig_gates, so the
    # server-side signoff/lock/export paths can never consume lenient
    # preview-time values: they must run their full hard-gate evaluation.
    if rig_spec.get('moduleContract', {}).get('generalRig') and review_policy != P4_REVIEW_POLICY:
        from src.gates.human_preview import general_rig_review_gates
        diagnostics['general_rig_gates'] = general_rig_review_gates(
            diagnostics, grip_failures=report.get('gripFailures'))
    # Merged-plan stage 1: unified gate contract + joint dislocation measurement
    # + L3 human-review evidence pack, shared with the read-only recompute
    # replay. Failures degrade to warnings in the contract output rather than
    # breaking the render pipeline.
    try:
        from src.gates.produce_tail import run_gate_tail
        diagnostics = run_gate_tail(
            out, renderer=renderer, plan=plan, diagnostics=diagnostics,
            material=material, rig_spec=rig_spec, spine_file=spine_file,
            evidence_root=evidence_root)
    except Exception as exc:
        diagnostics['gate_contract'] = {'error': str(exc)}
        diagnostics.setdefault('review_warnings', []).append(
            'gate contract evaluation failed: {}'.format(exc))
    (out/'preview-diagnostics.json').write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parts-dir', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--character', default='canvas_layers')
    parser.add_argument('--preset', default='agile_full', choices=['agile_full', 'heavy_weapon_full', 'bust_half'])
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--evidence-root', type=Path)
    parser.add_argument('--fps', default=30, type=int)
    parser.add_argument('--gain', default=1.0, type=float)
    parser.add_argument('--cleanup', action='store_true')
    parser.add_argument('--motion-floor', action='store_true', help='检查 P4 批次动作底线')
    parser.add_argument('--tweaks', type=Path, help='JSON layers/module settings')
    parser.add_argument('--auto-calibrate', action='store_true',
                        help='通用幅度自动校准（仅 general_rig，不写回原 plan）')
    parser.add_argument('--review-policy', default=None, choices=[P4_REVIEW_POLICY],
                        help='受限审核策略：p4-pending-review 仅对可信批次内角色开放，超限补底转逐张提示')
    args = parser.parse_args()
    try:
        result = run_preview(args.parts_dir, args.plan, args.out_dir, evidence_root=args.evidence_root,
                             character=args.character, preset=args.preset, fps=args.fps, gain=args.gain, cleanup=args.cleanup,
                             tweaks=json.loads(args.tweaks.read_text()) if args.tweaks else None,
                             motion_floor_required=args.motion_floor, auto_calibrate=args.auto_calibrate,
                             review_policy=args.review_policy)
    except P4HardGateFailure as failure:
        print(json.dumps({'status': 'failed', 'reason': 'P4HardGateFailure',
                          'review_gates': failure.diagnostics.get('review_gates')}, ensure_ascii=False))
        sys.exit(1)
    print(json.dumps({key: result[key] for key in ('character', 'files_complete', 'frame_count', 'loop_seam_max_diff')}, ensure_ascii=False))
    if args.review_policy == P4_REVIEW_POLICY:
        # Shared hard-gate exit logic with the batch producer: a P4 preview
        # whose two hard gates cannot be verified is a failure, not a report.
        from src.gates.p4_batch import p4_cli_exit_code
        sys.exit(p4_cli_exit_code(result))


if __name__ == '__main__': main()
