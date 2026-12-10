#!/usr/bin/env python3
"""Create a new parts directory with full-motion, rest-occluded rigid backing."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gates.contact_motion import compare_premultiplied_rgba, original_rest_pass, premultiply_rgba, rest_difference_pass
from src.gates.human_preview import review_gates, review_warnings
from src.gates.motion_floor import inspect_motion_floor
from src.gates.preview_diagnostics import inspect_dynamic_silhouette_ghost, inspect_exposure_stress, primary_pressure_status
from src.gates.review_binding import read_evidence_rgba, resolve_evidence_path
from src.pipeline.build_rig import build_rig
from src.pipeline.canvas_layer_cleanup import inspect_canvas_parts_warnings, read_preview_material
from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
from src.pipeline.canvas_layer_rig import compile_canvas_layer_bindings
from src.pipeline.local_hidden_backing import BACKING_ROLES_EXCLUDED, fill_opaque_backing, slot_canvas_motion
from src.render.renderer import SpineRenderer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_backing_candidate(renderer, parts_dir, spec, plan, root, expected, pressure):
    material = json.loads((parts_dir / 'parts.json').read_bytes())
    modules = spec['moduleContract']['modules']
    times = [index * .5 for index in range(round(spec['duration'] * 2))]
    with Image.open(material['source']) as image:
        setup = premultiply_rgba(image.convert('RGBA'))
    first = renderer.frame(0.)
    report = {'original_material_composite_diff': compare_premultiplied_rgba(setup, expected),
              'original_rest_composite_diff': compare_premultiplied_rgba(first, expected),
              'loop_seam_max_diff': compare_premultiplied_rgba(renderer.frame(spec['duration']), first)['maxRGBA'],
              'exposure_stress': pressure,
              'motion_floor': inspect_motion_floor(renderer.spine_path, spec, material, plan,
                                                  evidence_root=root, parts_root=parts_dir),
              'cleanup': inspect_canvas_parts_warnings(parts_dir, evidence_root=root, plan=plan)}
    report['dynamic_silhouette_ghost'], _ = inspect_dynamic_silhouette_ghost(renderer, parts_dir, material, modules, times)
    warnings = {warning['code'] for warning in report['cleanup']['warnings']}
    floor = report['motion_floor']
    checks = {'original_rest': original_rest_pass(report), 'loop_seam': report['loop_seam_max_diff'] <= 2,
              'seam_100': primary_pressure_status(pressure) == 'pass',
              'ghost_100': primary_pressure_status(report['dynamic_silhouette_ghost'], optional=True) != 'fail',
              'motion_floor': floor['status'] == 'pass' and floor.get('structure_checked') is True,
              'independent_groups': (floor.get('independent_motion_groups') or {}).get('status') == 'pass',
              'material_source': report['cleanup']['material_source_policy']['passed'] is True,
              'material_warnings': not warnings & {'canvas_original_rgb_drift', 'duplicate_layer_silhouette',
                                                   'local_layer_pixel_bleed', 'separated_soft_islands',
                                                   'unapproved_per_character_override'}}
    gates = review_gates(report)
    return {**report, 'checks': checks, 'review_gates': gates, 'review_warnings': review_warnings(report),
            'passed': all(gates.values()) and checks['material_source']}


def complete_local_backing(parts_dir, rig_dir, spec_path, plan_path, out, *, evidence_root):
    root, parts_dir, rig_dir, out = (Path(path).resolve() for path in (evidence_root, parts_dir, rig_dir, out))
    out.relative_to(root)
    out.mkdir(parents=True, exist_ok=False)
    report = {'status': 'failed_automatic_checks', 'stage': 'input_binding', 'production_approved': False,
              'parts_dir': None, 'rig_dir': None, 'patches': [], 'after': {'passed': False, 'checks': {}}}
    try:
        _prepare_and_check_backing(parts_dir, rig_dir, spec_path, plan_path, out, root, report)
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError, cv2.error) as exc:
        report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
    (out / 'local-backing-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def _prepare_and_check_backing(parts_dir, rig_dir, spec_path, plan_path, out, root, report):
    for directory in (parts_dir, rig_dir):
        directory.relative_to(root)
    parts, original = read_preview_material(parts_dir, evidence_root=root)
    spec_path = resolve_evidence_path(spec_path, root=root)
    spec = json.loads(spec_path.read_bytes())
    plan_path = resolve_evidence_path(plan_path, root=root)
    plan = json.loads(plan_path.read_bytes())
    build_path = resolve_evidence_path('rig-build-report.json', root=rig_dir)
    build = json.loads(build_path.read_bytes())
    spine = resolve_evidence_path(build.get('spineFile'), root=rig_dir)
    renderer = SpineRenderer(rig_dir, spine_json_path=spine)
    contract = spec['moduleContract']
    parts_sha = digest(parts_dir / 'parts.json')
    binding_fields = {'duration': 'duration', 'fps': 'fps', 'origin': 'origin', 'character': 'character',
                      'pose_type': 'poseType', 'body_height_px': 'bodyHeightPx'}
    if (contract != build.get('moduleContract')
            or any(spec.get(key) is None or spec[key] != build.get(field) for key, field in binding_fields.items())
            or plan.get('pose_type') != build.get('poseType')
            or parts['canvas'] != build.get('canvas') or contract.get('partsJsonSHA256') != parts_sha
            or build.get('partsJsonSHA256') != parts_sha or build.get('includeAnimation') is not True
            or type(build.get('gain')) not in (int, float) or build['gain'] != 1.
            or any(value != 1. for value in spec.get('canvas_motion_ratios', {}).values())
            or any(module.get('motion_scale', 1.) != 1. for module in contract['modules'])):
        raise ValueError('Backing requires the original parts and matching full-gain binding')
    report.update(source_sha256=parts['originalSourceSHA256'], parts_sha256=parts_sha, spec_sha256=digest(spec_path),
                  spine_sha256=digest(spine), plan_sha256=digest(plan_path), gain=1., stage='baseline_rest')
    width, height = parts['canvas']
    with Image.open(parts['source']) as image:
        baseline = premultiply_rgba(image.convert('RGBA'))
    expected = premultiply_rgba(original)
    report['baseline_rest'] = compare_premultiplied_rgba(baseline, expected)
    if not rest_difference_pass(report['baseline_rest']):
        report['after']['checks']['original_rest'] = False
        raise ValueError('Backing cannot repair a failed material rest composition')
    report['stage'] = 'measure_full_motion'
    modules = {module['id']: module for module in contract['modules']}
    rows = sorted(parts['parts'], key=lambda part: part['drawOrder'])
    by_name = {part['name']: part for part in rows}
    slots = {slot['name']: slot for slot in renderer.sk.slots}
    margin = min(12, max(2, round(max(width, height) * .0015)))
    alphas, covers, demands = {}, {}, {}
    last_time, transforms = None, {}

    def layer_rgba(part):
        layer = part['canvasLayer']
        return read_evidence_rgba(layer['image'], layer['sha256'], (width, height), root=root)[2]

    def alpha(part):
        name = part['name']
        if name not in alphas:
            alphas[name] = layer_rgba(part)[..., 3].copy()
        return alphas[name]

    def cover(part):
        name = part['name']
        if name not in covers:
            union = np.zeros((height, width), bool)
            for front in rows:
                if (front.get('enabled', True) and front['drawOrder'] > part['drawOrder']
                        and modules[front['moduleId']]['role'] not in BACKING_ROLES_EXCLUDED):
                    union |= alpha(front) == 255
            covers[name] = union
        return covers[name]

    def observe(region, gap, anchor):
        nonlocal last_time
        if not anchor or len(region['layers']) < 2:
            return
        instant = region['time']
        if last_time != instant:
            transforms.clear()
            last_time = instant

        def motion(bone):
            if bone not in transforms:
                transforms[bone] = slot_canvas_motion(renderer, bone, instant)
            return transforms[bone]

        left, top, _, _ = region['bbox']
        crop_origin = np.array([[1., 0., left], [0., 1., top], [0., 0., 1.]])
        gap_height, gap_width = gap.shape
        corners = np.array([[0, 0, 1], [gap_width, 0, 1], [0, gap_height, 1], [gap_width, gap_height, 1]])
        best = None
        for name in region['layers']:
            part, slot = by_name[name], slots.get(name)
            module = modules[part['moduleId']]
            provenance = part['canvasLayer']['provenance']
            if (not slot or module['shape'] != 'rigid' or module['role'] in BACKING_ROLES_EXCLUDED
                    or provenance['operation'] != 'local-direct-split'
                    or 'hidden_backing' in provenance['local_derivation']):
                continue
            _, _, _, attachment = renderer.sk.attachment_vertices(slot)
            if attachment.get('type', 'region') != 'region':
                continue
            transform = np.linalg.solve(motion(slot['bone']), motion(anchor)) @ crop_origin
            mapped = corners @ transform[:2].T
            x0, y0 = np.maximum(0, np.floor(mapped.min(axis=0)).astype(int) - 1)
            x1, y1 = np.minimum([width, height], np.ceil(mapped.max(axis=0)).astype(int) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            transform[:2, 2] -= [x0, y0]
            support = np.s_[y0:y1, x0:x1]
            mask = cv2.warpAffine(gap.astype(np.uint8), transform[:2], (x1 - x0, y1 - y0),
                                  flags=cv2.INTER_NEAREST) > 0
            mask &= (alpha(part)[support] == 0) & cover(part)[support]
            count = int(mask.sum())
            if count and (best is None or count > best[0]):
                best = count, name, support, mask
        if best:
            _, name, support, mask = best
            if name not in demands:
                demands[name] = np.zeros((height, width), bool)
            demands[name][support] |= mask

    times = [index * .5 for index in range(round(spec['duration'] * 2))]
    pressure, _ = inspect_exposure_stress(renderer, parts_dir, parts, contract['modules'], times,
                                          gains=(1.,), observe_gap=observe)
    report.update(before=pressure, stage='synthesize_backing')
    source = resolve_evidence_path(parts['originalSource'], root=root)
    manifest = {'version': 1, 'material_mode': 'canvas_layers', 'source_image': str(source),
                'source_sha256': parts['originalSourceSHA256'], 'image_size': [width, height], 'pieces': []}
    patches = report['patches']
    composed = Image.new('RGBA', (width, height))
    for part in rows:
        layer = part['canvasLayer']
        name = part['name']
        path, sha = Path(layer['image']), layer['sha256']
        provenance = copy.deepcopy(layer['provenance'])
        rgba = layer_rgba(part)
        if name in demands:
            rgba, mask = fill_opaque_backing(rgba, cover(part), demands[name], margin)
            if mask.any():
                path = out / f'{name}.png'
                mask_path = out / f'{name}-hidden-backing.png'
                demand_path = out / f'{name}-full-motion-demand.png'
                Image.fromarray(rgba).save(path)
                Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                Image.fromarray(demands[name].astype(np.uint8) * 255).save(demand_path)
                sha = digest(path)
                provenance['result_asset_sha256'] = sha
                evidence = {'mask': str(mask_path), 'sha256': digest(mask_path), 'pixels': int(mask.sum()),
                            'demand': str(demand_path), 'demand_sha256': digest(demand_path),
                            'baseline_image': layer['image'],
                            'baseline_layer_sha256': layer['sha256'], 'margin_px': margin}
                provenance['local_derivation']['hidden_backing'] = evidence
                patches.append({'layer': name, **evidence})
        if part.get('enabled', True):
            composed.alpha_composite(Image.fromarray(rgba))
        manifest['pieces'].append({'id': name, 'module_id': part['moduleId'], 'kind': part['kind'],
            'parent': part['parent'], 'pivot': part['pivot'], 'draw_order': part['drawOrder'], 'label': part.get('label'),
            'image': str(path), 'sha256': sha, 'enabled': part.get('enabled', True), 'provenance': provenance})
    composed_pm = premultiply_rgba(composed)
    difference = compare_premultiplied_rgba(composed_pm, baseline)
    report.update(rest_change=difference, stage='candidate_rest')
    if not (rest_difference_pass(difference) and rest_difference_pass(compare_premultiplied_rgba(composed_pm, expected))):
        report['after']['checks']['original_rest'] = False
        raise ValueError('Hidden backing changed the rest composition')
    if 'per_character_override' in parts:
        manifest['per_character_override'] = parts['per_character_override']
    candidate_parts, candidate_spec, candidate_renderer, candidate_pressure = parts_dir, spec, renderer, pressure
    if patches:
        report['stage'] = 'rebind'
        materialize_canvas_layer_parts(manifest, out / 'parts', evidence_root=root)
        candidate_parts = out / 'parts'
        candidate_spec = compile_canvas_layer_bindings(candidate_parts, plan, out / 'rig-spec', evidence_root=root,
                                                        character=spec['character'], strict_placement=False,
                                                        motion_floor_required=bool(contract.get('motionFloorVersion')))
        build_rig(candidate_parts, candidate_spec, out / 'rig', preset=build['preset'], gain=1.)
        candidate_renderer = SpineRenderer(out / 'rig')
        if any(candidate_renderer.sk.json.get(key) != renderer.sk.json.get(key)
               for key in ('bones', 'ik', 'slots', 'animations')):
            raise ValueError('Backing may change textures, not the original motion or rig topology')
        candidate_material = json.loads((candidate_parts / 'parts.json').read_bytes())
        report['stage'] = 'candidate_pressure'
        candidate_pressure, _ = inspect_exposure_stress(candidate_renderer, candidate_parts, candidate_material,
            candidate_spec['moduleContract']['modules'], times, gains=(1.,))
    report['stage'] = 'post_checks'
    report['after'] = inspect_backing_candidate(candidate_renderer, candidate_parts, candidate_spec, plan, root,
                                               expected, candidate_pressure)
    if report['after']['passed']:
        report.update(parts_dir=str(candidate_parts), rig_dir=str(candidate_renderer.rig_dir),
                      status='pending_studio_checks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('parts-dir', 'rig-dir', 'rig-spec', 'plan', 'out-dir', 'evidence-root'):
        parser.add_argument('--' + argument, required=True)
    args = parser.parse_args()
    try:
        result = complete_local_backing(args.parts_dir, args.rig_dir, args.rig_spec, args.plan, args.out_dir,
                                        evidence_root=args.evidence_root)
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + chr(10))
    print(json.dumps({'status': result['status'], 'parts_dir': result['parts_dir'], 'patches': result['patches'],
                      'checks': result['after']['checks'], 'error': result.get('error')}, ensure_ascii=False))
    sys.exit(0 if result['after']['passed'] else 2)
