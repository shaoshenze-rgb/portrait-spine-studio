"""Generic zero-canvas intake binder: assemble material.json + plan.json for any portrait.

Usage:
  python scripts/zero_canvas_bind.py RUN_DIR BIND_JSON [--w W --h H]

RUN_DIR is the portrait zero-canvas directory containing candidate-parts.json,
psd-foreground.png and solid-alpha-normalization.json (produced by
scripts/psd_zero_canvas_prepare.py). BIND_JSON declares per-module specs:

  {"modules": [
     {"id": "legs", "role": "lower_body", "kind": "static", "parent": null,
      "motion": "static", "anchors": [[1800, 2900]], "motion_scale": 1.0,
      "pieces": ["legs"]},
     {"id": "cape", "role": "cape", "kind": "soft", "parent": "torso",
      "motion": "soft_bend", "anchors": [[2100,1500],[2400,1850],[2700,2200]],
      "pieces": ["cape", "gold_trim"]}
   ],
   "pose_type": "grounded", "anatomy": "humanoid_full"}

Anchor coordinates are in the working frame (width/height given by --w/--h);
they snap to the nearest solid pixel of the module's union mask. Modules of
kind=static emit static_reason automatically. This is the generic form of the
pilot bind step: mechanism lives here, per-portrait data in the JSON.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, *, within):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from src.pipeline.safe_fs import atomic_write_json
    atomic_write_json(path, value, within=within)


STATIC_REASONS = {
    'ground': '原画地面投影',
    'background_effect': '原画背景幽影，静置残像',
    'lower_body': '站姿双腿与地面接触，锁定下身',
    'pet': '静态宠物／坐骑，按原画支撑静置',
    'prop': '静态道具，按原画位置静置',
    'effect_group': '静态特效，按原画位置静置',
}


def static_reason(role, name):
    """Per-module static justification: never claim ground contact for a role
    that has none. An unknown role still names itself instead of borrowing the
    lower-body excuse."""
    if role in STATIC_REASONS:
        return STATIC_REASONS[role]
    return '静态{}，按原画位置静置'.format(role if role != 'static' else '元素')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('bind_json', type=Path)
    parser.add_argument('--w', type=int, required=False)
    parser.add_argument('--h', type=int, required=False)
    args = parser.parse_args()

    # The root is pinned to this repository, never the caller's cwd; the
    # normalized run directory must stay inside it before anything is written.
    try:
        run = args.run_dir.expanduser().resolve()
        run.relative_to(ROOT)
    except (OSError, ValueError):
        raise SystemExit('run_dir must stay inside the workspace root')
    bind = read(args.bind_json)
    intake = run / 'joint-intake'
    # Preflight before any write: a rerun must never end up with a fresh
    # plan/material manifest pointing at stale parts from the previous bind.
    if intake.exists():
        raise SystemExit('joint-intake already exists; move it away first (never overwrite)')
    rows = read(run / 'candidate-parts.json')
    by_name = {row['name']: row for row in rows}

    src_png = run / 'psd-foreground.png'
    with Image.open(src_png) as im:
        W, H = im.size
    if args.w and args.h:
        W, H = args.w, args.h

    specs = {}
    for m in bind['modules']:
        pieces = m.get('pieces') or [m['id']]
        specs[m['id']] = (m['role'], m['kind'], m.get('parent'), m['motion'],
                          [tuple(a) for a in m['anchors']], float(m.get('motion_scale', 1.0)), pieces)

    types = {}
    for name, (_, _, _, _, _, _, pieces) in specs.items():
        mask = np.zeros((H, W), np.uint8)
        for p in pieces:
            row = by_name.get(p)
            if row is None:
                raise ValueError(f'module {name}: unknown candidate piece {p!r}')
            img_path = row['canvasLayer']['image']
            img_path = img_path if Path(img_path).is_absolute() else str((run / img_path).resolve())
            with Image.open(img_path) as im:
                arr = np.asarray(im.convert('RGBA'))
                if arr.shape[0] != H or arr.shape[1] != W:
                    raise ValueError(f'{p}: layer size {arr.shape[:2]} != working frame {(H, W)}')
                mask |= (arr[..., 3] > 15).astype(np.uint8)
        types[name] = mask

    modules = []
    connections = []
    placements = []
    for name, (role, kind, parent, motion, anchors, scale, pieces) in specs.items():
        mask = types[name]
        y, x = np.nonzero(mask)
        coords = np.column_stack((x, y))
        if not len(coords):
            raise ValueError(name + ' no solid support')
        parent_dist = {parent: cv2.distanceTransform(1 - types[parent], cv2.DIST_L2, 5)} if parent and parent in types else {}

        def select(pt, last):
            if any(isinstance(v, float) for v in pt):
                return pt
            distance = np.sum((coords - pt) ** 2, axis=1, dtype=float)
            if last is not None:
                distance[np.sum((coords - last) ** 2, axis=1) < 16] = np.inf
            if pt == anchors[0] and parent in parent_dist:
                hd = parent_dist[parent][y, x]
                distance += 1200 * np.maximum(hd - 3, 0) ** 2
            return coords[distance.argmin()]

        points = []
        for pt in anchors:
            points.append(select(pt, points[-1] if points else None))
        normalized = [[float(px) / W, float(py) / H] for px, py in points]
        m = dict(id=name, role=role, motion_type=kind, parent=parent, motion=motion,
                 pivot=normalized[0], confidence=.9, motion_scale=scale)
        if kind == 'soft':
            m['centerline'] = normalized
        if kind == 'static':
            m['static_reason'] = static_reason(role, name)
        modules.append(m)
        if parent:
            connections.append(dict(id='attach_' + name, a=parent, b=name,
                                    type='grip' if role == 'weapon' else 'attachment',
                                    point=normalized[0]))
        for p in pieces:
            row = by_name[p]
            placements.append(dict(id=p, module_id=name, kind='rigid' if kind == 'static' else kind,
                                   parent=parent, pivot=[float(v) for v in points[0]],
                                   draw_order=row['drawOrder'], **row['canvasLayer']))
    missing = set(by_name) - {x['id'] for x in placements}
    assert sorted(x['id'] for x in placements) == sorted(by_name), 'every piece must be placed: ' + str(missing)
    plan = dict(pose_type=bind.get('pose_type', 'grounded'), anatomy=bind.get('anatomy', 'humanoid_full'),
                modules=modules, connections=connections, general_rig=True)
    from scripts.canvas_handoff import sha
    manifest = dict(version=1, material_mode='canvas_layers', image_size=[W, H],
                    source_image=str(src_png.resolve()), source_sha256=sha(src_png), pieces=placements)
    norm_record = run / 'solid-alpha-normalization.json'
    if norm_record.exists():
        manifest['solidAlphaNormalization'] = read(norm_record)
    # Serialize concurrent binds of the same run directory, then publish the
    # whole joint-intake atomically: parts, plan and material are assembled
    # inside a unique staging directory owned by this process and swapped into
    # place with a single rename. An interruption can never leave a fresh
    # manifest pointing at missing or half-written parts, and a foreign
    # process's staging directory is never removed.
    import contextlib
    from src.pipeline.safe_fs import make_staging_dir, open_lock_file
    lock_path = run / '.joint-intake.lock'
    with open_lock_file(lock_path, within=run):
        with contextlib.ExitStack() as stack:
            staging = make_staging_dir(run, prefix='.joint-intake-staging-', within=run)
            stack.callback(shutil.rmtree, staging, ignore_errors=True)
            try:
                materialize_canvas_layer_parts(manifest, staging / 'parts', evidence_root=ROOT)
                # The composite reference inside parts.json is written while
                # the intake still lives in staging; repoint it at the final
                # published location before the rename so the manifest never
                # references a path that vanishes with the staging directory.
                composite_reference = str((intake / 'parts' / 'setup_composite.png').resolve())
                parts_manifest_path = staging / 'parts' / 'parts.json'
                parts_manifest = json.loads(parts_manifest_path.read_text())
                if parts_manifest.get('source') != composite_reference:
                    parts_manifest['source'] = composite_reference
                    write(parts_manifest_path, parts_manifest, within=run)
                write(staging / 'plan.json', plan, within=run)
                write(staging / 'material.json', manifest, within=run)
                os.replace(staging, intake)
            except BaseException:
                raise
            else:
                # Rename moved the directory itself; nothing is left to clean up.
                stack.pop_all()
    print('plan + material written for', run.name, flush=True)


if __name__ == '__main__':
    main()
