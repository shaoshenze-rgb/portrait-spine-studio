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


def _hinge_contact(child_mask, parent_mask, *, role=None, motion_type=None):
    """Delegate to the shared hinge selector in the joint gate. Masks here are
    the binder's uint8 union supports (alpha > 15); the gate works on boolean
    masks, conversion is identity."""
    from src.gates.joint_dislocation import select_hinge
    return select_hinge(child_mask.astype(bool), parent_mask.astype(bool),
                        motion_type=motion_type, role=role)


def _nearest_support(coords, point, *, max_distance=24.0):
    """Nearest solid-support pixel of the module to `point` when within
    max_distance px, else None. A pivot must hang on real support, but the
    anatomical hinge is routinely a few pixels inside the occluding parent."""
    if not len(coords):
        return None
    distance = np.sum((coords - np.asarray(point, dtype=float)) ** 2, axis=1, dtype=float)
    index = int(distance.argmin())
    if float(np.sqrt(distance[index])) <= float(max_distance):
        return coords[index]
    return None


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


_FX_PIECE_PREFIXES = ('fx_', 'ornament', 'effect')
# Guardrail 3 (2026-12-10): effect/ornament pieces spatially attached to an
# independently articulated limb must ride that limb's bone, never the static
# torso. Portrait 14 (fx_haze/fx_flame stuck to the torso while the claws
# swung), 15 (ornament_a/b sheared off the arm) and 22 (fx_highlights trouser
# island frozen on the torso) all came from this mistake. Two detector shapes:
# (a) one whole piece massed (>=70%) on a single limb; (b) a single connected
# island (>=2,000px, >=80% on one limb) inside a cross-body effect layer —
# that island must be split out and re-parented. Ambient scatter effects
# crossing the whole body stay well below both ratios.
_FX_HOST_MIN_RATIO = 0.70
_FX_ISLAND_MIN_PX = 2000
_FX_ISLAND_MIN_RATIO = 0.80


def _is_limb_motion(role, kind):
    return role in ('arm', 'leg', 'lower_body', 'upper_leg', 'limb', 'weapon') and kind != 'static'


def validate_effect_piece_attachments(pieces_alpha, types, specs):
    """Fail-closed spatial check for effect pieces bound to the wrong host.

    `pieces_alpha` maps piece id -> alpha mask (uint8); `types` maps module
    id -> union mask; `specs` maps module id -> the parsed module spec tuple
    (role, kind, parent, motion, anchors, scale, pieces).
    """
    limb_hosts = {name for name, (role, kind, *_rest) in specs.items() if _is_limb_motion(role, kind)}
    if not limb_hosts:
        return
    dilated = {}
    for host in limb_hosts:
        dilated[host] = cv2.dilate(types[host], np.ones((9, 9), np.uint8)).astype(bool)

    problems = []
    for name, (_role, _kind, parent, _motion, _anchors, _scale, pieces) in specs.items():
        for piece in pieces:
            low = piece.lower()
            if not low.startswith(_FX_PIECE_PREFIXES):
                continue
            if name in limb_hosts or parent in limb_hosts:
                continue  # already riding a limb bone
            alpha = pieces_alpha.get(piece)
            if alpha is None:
                continue
            mask_bool = alpha.astype(bool)
            total = int(np.count_nonzero(mask_bool))
            if total == 0:
                continue
            ratios = {}
            for host, region in dilated.items():
                hit = int(np.count_nonzero(mask_bool & region))
                if hit:
                    ratios[host] = hit / total
            worst = max(ratios.items(), key=lambda kv: kv[1], default=(None, 0.0))
            if worst[0] and worst[1] >= _FX_HOST_MIN_RATIO and worst[0] != name:
                problems.append(
                    f'{piece}: {total}px，{worst[1]*100:.0f}% 落在独立运动肢体 {worst[0]} 上'
                    f'却挂在 {name}（父骨骼 {parent or "root"}）——特效必须改挂 {worst[0]}，'
                    '否则肢体一动光效就脱壳。')
                continue
            # Cross-body effect layers: hunt for a single connected island
            # that itself belongs to one limb.
            count, labels, stats, _centroids = cv2.connectedComponentsWithStats(alpha, 8)
            island_hits = {}
            for comp in range(1, count):
                area = int(stats[comp, cv2.CC_STAT_AREA])
                if area < _FX_ISLAND_MIN_PX:
                    continue
                island = labels == comp
                for host, region in dilated.items():
                    ratio = np.count_nonzero(island & region) / area
                    if ratio >= _FX_ISLAND_MIN_RATIO:
                        island_hits.setdefault(host, []).append(area)
            for host, areas in island_hits.items():
                if host == name or host == parent:
                    continue
                problems.append(
                    f'{piece}: 单连通域 {max(areas)}px ≥80% 落在独立运动肢体 {host} 上'
                    f'却挂在 {name}——按连通域拆出该岛并改挂 {host} 的父骨骼。')
    if problems:
        raise ValueError(
            '特效/饰品部件挂错宿主骨骼（随肢体运动的光效焊死在静止躯干上会脱壳撕裂）：\n  - '
            + '\n  - '.join(problems))


def digest_rows_from_candidates(rows):
    """Replicate validate_leaf_group + groups_to_digest_rows over candidate rows.

    Leaf groups are consecutive same-index rows in draw order; single-member
    spec ids are the member name, multi-member groups adopt the first member's
    name. Rows without psd provenance (canvas-attributed pieces) never join a
    leaf group — same rows the verifier groups. The PSD-leaf path/visibility
    checks of validate_leaf_group ran at intake time over the parent rows; a
    component split never changes indices, paths or ordering, so re-running
    the byte-level grouping here recomputes exactly what verification derives."""
    native = [row for row in rows if (row['canvasLayer']['provenance'].get('psd_indices'))]
    native.sort(key=lambda row: row['drawOrder'])
    groups = []
    for position, row in enumerate(native):
        key = tuple(row['canvasLayer']['provenance']['psd_indices'])
        if (position == 0 or groups[-1]['key'] != key
                or groups[-1]['rows'][-1]['drawOrder'] != row['drawOrder'] - 1):
            groups.append({'key': key, 'rows': []})
        groups[-1]['rows'].append(row)
    digest_rows = []
    for group in groups:
        members = [row['name'] for row in group['rows']]
        digest_rows.append({'spec_id': members[0],
                            'psd_indices': tuple(group['key']),
                            'draw_order': group['rows'][0]['drawOrder'],
                            'member_names': members})
    return digest_rows


def _update_partition_digest(run, original_rows, by_name):
    """Recompute the ownership recipe's partition digest after component splits.

    The digest fingerprints WHICH members each leaf group decomposes into; a
    geometric component split changes exactly that. The recipe file itself is
    updated in place so the downstream verifier (which replays the identical
    grouping over the final split rows) keeps agreeing — fail-closed when no
    recipe is referenced rather than silently leaving a stale digest."""
    ownership_ref = None
    for row in original_rows:
        ref = row['canvasLayer']['provenance'].get('ownership')
        if ref:
            ownership_ref = ref
            break
    if ownership_ref is None:
        return
    recipe_path = ownership_ref['file']
    recipe_path = Path(recipe_path) if Path(recipe_path).is_absolute() else (run / recipe_path)
    if not recipe_path.is_file():
        raise ValueError('component split cannot update the missing ownership recipe: '
                         + str(recipe_path))
    from src.pipeline.partition import groups_digest
    recipe = json.loads(recipe_path.read_text(encoding='utf-8'))
    parent = recipe.get('psd_parent')
    if not isinstance(parent, dict) or parent.get('mode') != 'partition':
        return
    rows_now = sorted(by_name.values(), key=lambda row: row['drawOrder'])
    recomputed = groups_digest(digest_rows_from_candidates(rows_now))
    declared = parent.get('partition_digest')
    if declared and declared != groups_digest(digest_rows_from_candidates(
            sorted(original_rows, key=lambda row: row['drawOrder']))):
        raise ValueError(
            'ownership recipe partition digest does not match the pre-split candidate rows — '
            'refusing to rewrite evidence that does not describe this intake')
    if declared == recomputed:
        return
    parent['partition_digest'] = recomputed
    parent['partition_digest_component_split'] = {
        'rule': 'cross-body-component-overlap-v1',
        'pre_split_digest': declared,
    }
    write(recipe_path, recipe, within=run)
    # The rewrite changes the recipe bytes: every piece row referencing it
    # must carry the new digest, or the ownership verifier fails closed on a
    # stale reference. The reference is shared verbatim by all rows of this
    # intake (the binder inherits it per child), so update all of them.
    from src.pipeline.canvas_layer_parts import _sha
    new_recipe_sha = _sha(recipe_path)
    updated = 0
    for row in by_name.values():
        ref = row['canvasLayer']['provenance'].get('ownership')
        if ref and Path(ref['file']) == Path(ownership_ref['file']):
            ref['sha256'] = new_recipe_sha
            updated += 1
    if not updated:
        raise ValueError('component split rewrote the ownership recipe but no piece row references it')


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
    solid_types = {}
    pieces_alpha = {}
    piece_present = {}

    def piece_image_path(piece_name):
        ref = by_name[piece_name]['canvasLayer']['image']
        return ref if Path(ref).is_absolute() else str((run / ref).resolve())

    def load_piece_rgba(piece_name):
        with Image.open(piece_image_path(piece_name)) as im:
            arr = np.asarray(im.convert('RGBA'))
        if arr.shape[0] != H or arr.shape[1] != W:
            raise ValueError(f'{piece_name}: layer size {arr.shape[:2]} != working frame {(H, W)}')
        return arr

    def rebuild_module_masks(piece_names_of_module):
        """Recompute module union masks and per-piece alpha maps from specs.

        Every piece is read exactly once here; the geometry split below keeps
        its own full-alpha masks for the present-pixel test."""
        types.clear()
        solid_types.clear()
        pieces_alpha.clear()
        piece_present.clear()
        for module_name, pieces in piece_names_of_module.items():
            mask = np.zeros((H, W), np.uint8)
            solid = np.zeros((H, W), np.uint8)
            for p in pieces:
                if p not in by_name:
                    raise ValueError(f'module {module_name}: unknown candidate piece {p!r}')
                arr = load_piece_rgba(p)
                piece_mask = (arr[..., 3] > 15).astype(np.uint8)
                pieces_alpha[p] = pieces_alpha.get(p, np.zeros((H, W), np.uint8)) | piece_mask
                piece_present[p] = (arr[..., 3] > 0)
                mask |= piece_mask
                solid |= (arr[..., 3] >= 128).astype(np.uint8)
            types[module_name] = mask
            solid_types[module_name] = solid

    rebuild_module_masks({name: spec[6] for name, spec in specs.items()})

    # Generic cross-body component split (geometry-only, no piece/module names):
    # a single artist layer can carry disconnected strokes belonging to several
    # anatomically distinct parts; binding the whole rigid piece to one module
    # detaches the strokes of every other part when that module moves. Before
    # any validation, each piece's significant connected components (alpha > 2)
    # are overlap-tested against the dilated rest unions of every module; a
    # component predominantly overlapping ONE other module is reassigned there
    # and the piece splits into an exact pixel partition — one child per target
    # module. Correctly painted single-object pieces are a strict no-op.
    # Scope: only pieces the artwork itself declares as effects — the existing
    # fx_/ornament/effect prefix convention validate_effect_piece_attachments
    # already uses. Garment and body pieces are anatomy: cutting them by paint
    # overlap is an artistic judgment the geometry rule must never make.
    from scripts.canvas_handoff import sha
    from src.pipeline.cross_part_split import extract_child, split_plan
    split_assignments = {p: module for module, spec in specs.items() for p in spec[6]}
    plan_all = split_plan(piece_present, load_piece_rgba, split_assignments, size=(W, H))
    # Only effect-convention pieces are allowed to split; garment/body split
    # decisions are computed as analysis context but deliberately discarded.
    # Canvas-attributed layers keep an owner map this binder does not
    # rewrite. Splitting them renames the pieces and then fails closed in
    # verify_canvas_ownership. Only PSD native leaves have a partition
    # recipe that _update_partition_digest keeps consistent.
    plan_split = {}
    for piece, groups in plan_all.items():
        if not piece.lower().startswith(_FX_PIECE_PREFIXES):
            continue
        provenance = (by_name[piece].get('canvasLayer') or {}).get('provenance') or {}
        if provenance.get('operation') != 'psd-native-layer':
            continue
        plan_split[piece] = groups
    if plan_split:
        split_dir = run / 'component-split-pieces'
        split_dir.mkdir(parents=True, exist_ok=True)
        new_rows = []
        name_of_group = {}
        for row in sorted(by_name.values(), key=lambda r: r['drawOrder']):
            piece = row['name']
            groups = plan_split.get(piece)
            if groups is None:
                new_rows.append(row)
                continue
            rgba = load_piece_rgba(piece)
            # Deterministic child order: largest group first, then module id.
            ordered = sorted(groups.items(), key=lambda kv: (-int(np.count_nonzero(kv[1])), kv[0]))
            names = []
            for index, (target_module, group_mask) in enumerate(ordered, 1):
                child = piece + '_' + str(index)
                if child in by_name:
                    raise ValueError(f'component split name collision: {child}')
                texture = extract_child(rgba, group_mask)
                out_path = split_dir / (child + '.png')
                Image.fromarray(texture).save(out_path)
                digest = sha(out_path)
                provenance = dict(row['canvasLayer']['provenance'])
                provenance['result_asset_sha256'] = digest
                # Honest split provenance: the child derives from the parent
                # layer through the geometric component-split rule; the PSD
                # indices/paths and ownership reference of the parent leaf are
                # inherited verbatim because the child paints a strict subset
                # of that same leaf.
                provenance['component_split'] = {
                    'rule': 'cross-body-component-overlap-v1',
                    'parent_piece': piece,
                    'parent_sha256': row['canvasLayer']['sha256'],
                    'assigned_module': target_module,
                    'group_index': index,
                    'group_count': len(ordered),
                    'pixel_count': int(np.count_nonzero(group_mask)),
                }
                child_row = dict(row, name=child)
                child_row['canvasLayer'] = dict(row['canvasLayer'],
                                                image=str(out_path.resolve()), sha256=digest,
                                                provenance=provenance)
                new_rows.append(child_row)
                names.append(child)
                # Update the binding: the child joins the module its paint
                # predominantly overlaps; the parent's module keeps only the
                # groups that still predominantly overlap it.
                spec = list(specs[target_module])
                spec[6] = list(spec[6]) + [child]
                specs[target_module] = tuple(spec)
                split_assignments[child] = target_module
            # Renumber draw orders densely AFTER collecting all rows below;
            # children of one piece must stay consecutive (the leaf-group
            # verifier requires it) while their order matches paint size.
            name_of_group[piece] = names
            for module, spec in list(specs.items()):
                if piece in spec[6]:
                    spec_list = list(spec)
                    spec_list[6] = [p for p in spec[6] if p != piece]
                    specs[module] = tuple(spec_list)
            split_assignments.pop(piece, None)
            by_name.pop(piece)
        # Dense deterministic renumbering preserving stack order: original
        # draw order first, intra-piece children consecutive and ordered by
        # their paint size (largest first, matching the child numbering).
        new_rows.sort(key=lambda r: (r['drawOrder'], r['name']))
        by_name = {}
        for position, row in enumerate(new_rows):
            row = dict(row, drawOrder=position)
            by_name[row['name']] = row
        rebuild_module_masks({name: spec[6] for name, spec in specs.items() if spec[6]})
        for name, spec in specs.items():
            if not spec[6]:
                raise ValueError(
                    f'module {name}: component split moved its entire paint to other modules — '
                    'the piece bound here overlapped other modules so completely that nothing '
                    'remains; re-bind with the correct host module')
        # The ownership recipe's partition digest fingerprints which leaf
        # groups decompose into which members; a split changes exactly that,
        # so the declared digest must be recomputed over the split rows —
        # verification replays the identical computation. Pure-PSD stacks
        # only: canvas-attributed pieces record no psd_indices and keep the
        # original rows untouched.
        if any('component_split' in (row['canvasLayer']['provenance']) for row in by_name.values()):
            _update_partition_digest(run, rows, by_name)
    validate_effect_piece_attachments(pieces_alpha, types, specs)

    modules = []
    connections = []
    placements = []
    airborne = bind.get('pose_type') == 'airborne'
    for name, (role, kind, parent, motion, anchors, scale, pieces) in specs.items():
        mask = types[name]
        y, x = np.nonzero(mask)
        coords = np.column_stack((x, y))
        if not len(coords):
            raise ValueError(name + ' no solid support')
        # Airborne lower-body generality (22nd portrait regression 2026-12-10):
        # legs that hang free must rotate around the hip junction, never around
        # the feet — a pivot snapped into the bottom half of the leg mask pins
        # the ankles in mid-air and flings the hips instead. The pivot anchor of
        # any airborne rigid lower-body module is therefore snapped inside the
        # upper 45% of the mask's vertical extent only; the remaining centerline
        # anchors keep the full support. A mask with no support in that band is
        # rejected rather than silently re-anchored at the feet.
        pivot_coords = coords
        if airborne and role == 'lower_body' and kind == 'rigid':
            y_min, y_max = int(coords[:, 1].min()), int(coords[:, 1].max())
            hip_ceiling = y_min + int((y_max - y_min) * 0.45)
            pivot_coords = coords[coords[:, 1] <= hip_ceiling]
            if not len(pivot_coords):
                raise ValueError(
                    name + ': airborne lower-body mask has no solid support in its upper 45% '
                    '(hip band y<=%d of [%d..%d]); cannot anchor the rotation pivot at the hip'
                    % (hip_ceiling, y_min, y_max))
        parent_dist = {parent: cv2.distanceTransform(1 - types[parent], cv2.DIST_L2, 5)} if parent and parent in types else {}

        # Hinge-driven pivot (stage 2): a movable part must rotate around its
        # contact junction with the parent, never around a mask-extent default
        # (bottom end, bbox center). The hinge is the exit-seam cluster on the
        # child contour — hip band for lower bodies, chain root for soft
        # chains, centroid-side junction for limbs. When the contact band is
        # too wide or the cluster too scattered to prove a single hinge, the
        # semantic fallback fires and the plan records pivot_inferred for the
        # human-review yellow; feet/edge/bbox defaults are never reinstated.
        hinge_point = None
        pivot_inferred = None
        if kind != 'static' and parent and parent in types:
            # Hinge contact is measured on the SOLID support (alpha >= 128,
            # the same threshold the ownership/verifier chain uses): the
            # semi-transparent fringe widens an anatomically narrow seam into
            # hundreds of pixels (on the 18th portrait the leg/hip junction
            # reads 671px at alpha>15 but 32px solid), which would bury every
            # provable hinge behind the width gate. Support snapping and
            # centerline geometry keep the full >15 support so the pivot
            # still lands on real material.
            parent_mask = solid_types[parent]
            child_mask = solid_types[name]
            if int((child_mask & cv2.dilate(parent_mask, np.ones((5, 5), np.uint8))).sum()):
                hinge = _hinge_contact(child_mask, parent_mask, role=role, motion_type=kind)
                if hinge is not None and hinge['contact_width_px'] <= 40 and hinge['p90_radius_px'] <= 40:
                    snapped = _nearest_support(coords, (hinge['x'], hinge['y']))
                    if snapped is not None:
                        hinge_point = snapped
                        if kind == 'soft' and len(anchors) > 1:
                            # Pass-through chains (sashes, stoles, ribbons
                            # threading across the torso) make the narrow
                            # contact a body CROSSING, not the chain root:
                            # overriding the artist anchor there swings the
                            # whole free end around the crossing and measures
                            # strictly worse (the 22nd portrait sash: 37.78 ->
                            # 50.53px). A root hinge is only believable when it
                            # sits near one end of the chain itself; a
                            # mid-chain narrow contact keeps the anchor.
                            anchor0 = np.asarray(anchors[0], dtype=float)
                            ends = np.array([anchor0, np.asarray(anchors[-1], dtype=float)])
                            end_distance = float(np.sqrt(((ends - np.asarray(snapped, dtype=float)) ** 2).sum(axis=1).min()))
                            if end_distance > 96.0:
                                hinge_point = None
                                pivot_inferred = ('narrow contact {:.0f}px from chain ends — '
                                                  'pass-through crossing, anchor kept'.format(end_distance))
                elif hinge is not None:
                    pivot_inferred = ('contact band {:.0f}px / spread {:.0f}px too wide '
                                      'for a provable hinge'.format(
                                          hinge['contact_width_px'], hinge['p90_radius_px']))
        if hinge_point is None and kind != 'static' and parent and parent in types and pivot_inferred is None:
            pivot_inferred = 'no shared boundary with parent or hinge outside support'

        def select(pt, last, support=None):
            if any(isinstance(v, float) for v in pt):
                return pt
            target = support if support is not None else coords
            distance = np.sum((target - pt) ** 2, axis=1, dtype=float)
            if last is not None:
                distance[np.sum((target - last) ** 2, axis=1) < 16] = np.inf
            # Lower-body modules are exempt from the parent-distance penalty:
            # their anatomical pivot IS the hip junction, which the torso
            # garment usually covers. Penalizing pivots inside the parent mask
            # pushes the anchor away from the hip toward bare leg surface (or
            # worse, toward the feet) — the exact failure mode this correction
            # exists to prevent. Other rigid extremities (arms gripping into
            # the torso silhouette is rare and usually wrong) keep the penalty.
            # The parent-distance penalty is a fallback-only device: it exists
            # to keep anchor-snapped pivots from digging into the occluding
            # parent when no real hinge was found. Once the pivot comes from
            # the measured hinge junction, penalizing parent-adjacent support
            # would actively push limbs and chains OFF their true joint.
            if pt == anchors[0] and parent in parent_dist and role != 'lower_body' and hinge_point is None:
                hd = parent_dist[parent]
                hx = np.clip(np.round(target[:, 0]).astype(int), 0, W - 1)
                hy = np.clip(np.round(target[:, 1]).astype(int), 0, H - 1)
                distance += 1200 * np.maximum(hd[hy, hx] - 3, 0) ** 2
            return target[distance.argmin()]

        points = []
        for idx, pt in enumerate(anchors):
            support = pivot_coords if idx == 0 else None
            points.append(select(pt, points[-1] if points else None, support=support))
        # Hinge pivot overrides the snapped first anchor for movable parts.
        # Static parts keep their declared support untouched.
        if hinge_point is not None and kind != 'static':
            points[0] = hinge_point
        elif kind != 'static' and pivot_inferred is not None and parent and parent in types:
            # Semantic fallback when no provable hinge exists: lower bodies
            # anchor at the top-center of their own support (the hip band),
            # soft chains at the support end nearest the parent body. Never
            # the bottom end, never a bbox default.
            fallback = None
            if role == 'lower_body' and kind == 'rigid':
                y_min, y_max = int(coords[:, 1].min()), int(coords[:, 1].max())
                band = coords[coords[:, 1] <= y_min + max(1, int((y_max - y_min) * 0.3))]
                if len(band):
                    mid_x = (float(band[:, 0].min()) + float(band[:, 0].max())) / 2.0
                    nearest = band[np.abs(band[:, 0].astype(float) - mid_x).argmin()]
                    fallback = nearest
            # Soft chains (hair/tails/capes) deliberately get NO geometric
            # fallback: wrap-around chains invalidate every centroid/direction
            # heuristic — on the 17th portrait the cloth appendages wind around
            # the torso, so the support pixel nearest the parent's centroid is
            # the chain MIDDLE, 1100px away from the true root the artist
            # anchored; on the 22nd portrait the wide-contact sash corrected
            # the same way measures WORSE (37.78 -> 57.22px). Without a
            # provable hinge, overriding the artist's anchor is pure invention:
            # the anchor is kept verbatim and the joint is recorded as
            # pivot_inferred for human review instead.
            if fallback is not None:
                # Fallback overrides are evidence-weak by definition (no
                # provable hinge). Moving the pivot only a little gains
                # nothing yet still risks regression on wide-contact garments
                # whose anchor was already near the true root — so a fallback
                # may only override when it corrects a MEANINGFUL pivot error.
                delta = float(np.hypot(float(fallback[0]) - float(points[0][0]),
                                       float(fallback[1]) - float(points[0][1])))
                if delta < 48.0:
                    pivot_inferred = None
                else:
                    points[0] = fallback
        normalized = [[float(px) / W, float(py) / H] for px, py in points]
        m = dict(id=name, role=role, motion_type=kind, parent=parent, motion=motion,
                 pivot=normalized[0], confidence=.9, motion_scale=scale)
        if pivot_inferred is not None and hinge_point is None:
            m['pivot_inferred'] = pivot_inferred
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
