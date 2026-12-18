"""Zero-canvas pure artist-PSD intake preparation.

Prepares a cryptographically verifiable intake for portraits whose artist PSD
already separates most parts: hides flat background layers (and optionally
detected full-figure silhouette echo copies), composites the transparent
foreground at an even <=4K working size, normalizes solid alpha, replays the
PSD partition into per-part PNGs, applies strictly non-overlapping anatomy
partitions of fused body leaves, and assembles candidate-parts rows plus the
ownership recipe the canvas ownership verifier replays.

Per-portrait data (which PSD leaves form which parts, and the anatomy
partition polygons of fused leaves) is declared in a JSON spec — the
mechanism here is generic and must never be re-implemented as a one-off
per-portrait Python script.
"""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAX_EDGE_PX = 4096

# Echo silhouette detection: a full-figure silhouette copy layer sits low in
# the stack, is almost entirely occluded by the figure above it at rest, and
# its alpha covers most of the whole-figure union silhouette (it is a copy of
# the ENTIRE figure, unlike intensity-duplicate leaves of individual parts
# such as glow wings, which only cover a small share of the union). Such
# layers are artist drafts/echoes, not structural body parts — compositing
# them into the foreground paints flat color blobs behind every joint gap.
ECHO_MIN_COVERED_RATIO = 0.85
ECHO_MIN_UNION_SHARE = 0.5
ECHO_MIN_AREA_RATIO = 0.01
ECHO_MAX_DEPTH = 8


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stream_sha256(path):
    """Chunked digest for files of any size — artist PSDs run to hundreds of MB."""
    state = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            state.update(chunk)
    return state.hexdigest()


def _write_intake_report(out, psd_path, recipe_path, candidates_path, rows):
    """Emit the same kind of intake evidence the Canvas handoff produces:
    an import-report.json at the intake root anchoring the real intake bytes.
    The signoff/export material-source verification recognizes this report
    for pure artist-PSD intakes exactly as it does for Canvas returns."""
    import datetime

    out = Path(out).resolve()
    psd_path = Path(psd_path).resolve()
    layers = []

    def record(path, status='native_verified'):
        layers.append({'path': str(path), 'sha256': _stream_sha256(path),
                       'bytes': path.stat().st_size, 'status': status})

    record(psd_path)
    if candidates_path is not None and candidates_path.is_file():
        record(candidates_path)
    for path in sorted(out.rglob('*')):
        if not path.is_file() or path.is_symlink() or path.name == 'import-report.json':
            continue
        record(path)
    report = {
        'version': 1,
        'operation': 'psd-native-intake',
        'source_psd': str(psd_path),
        'source_sha256': _stream_sha256(psd_path),
        'ownership_recipe': str(recipe_path),
        'ownership_sha256': _stream_sha256(recipe_path),
        'layers': layers,
        'part_count': len(rows or []),
        'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (out / 'import-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report


def ref(path):
    path = Path(path).resolve()
    return dict(file=str(path), sha256=_sha256(path))


_SAFE_MEMBER_RE = __import__('re').compile(r'^[a-z][a-z0-9_]{0,47}$')


def _require_safe_member_name(name, owner):
    if not _SAFE_MEMBER_RE.fullmatch(str(name)):
        raise ValueError(
            f'{owner}: member name {name!r} must be a safe id '
            '(^[a-z][a-z0-9_]{0,47}$) — it is written as a file name')


def load_spec(spec_path):
    data = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    if data.get('version') != 1 or not isinstance(data.get('parts'), list) or not data['parts']:
        raise ValueError('spec requires version=1 and a non-empty parts list')
    orv = data.get('ownership_recipe_version')
    if orv is not None and orv not in (1, 2):
        raise ValueError('spec ownership_recipe_version must be 1 or 2')
    parts = []
    for order, row in enumerate(data['parts']):
        indices = row.get('psd_indices')
        name = row.get('id')
        if not name or not isinstance(indices, list) or not indices:
            raise ValueError(f'part row {order}: requires id and non-empty psd_indices')
        if any(type(i) is not int or i < 0 for i in indices):
            raise ValueError(f'part row {order}: psd_indices must be non-negative integers')
        if len(set(indices)) != len(indices):
            raise ValueError(f'part row {order}: duplicate psd leaf indices within one part')
        entry = dict(id=str(name), psd_indices=[int(i) for i in indices],
                     draw_order=int(row.get('draw_order', order)),
                     anatomy=row.get('anatomy'), islands=row.get('islands'),
                     canvas_leaf=row.get('canvas_leaf'))
        if entry['anatomy'] is not None and entry['islands'] is not None:
            raise ValueError(f'{entry["id"]}: anatomy and islands are mutually exclusive')
        if entry['anatomy'] is not None:
            members = entry['anatomy'].get('members')
            if not isinstance(members, dict) or len(members) < 2:
                raise ValueError(f'{entry["id"]}: anatomy requires >=2 members')
            for member, polygons in members.items():
                _require_safe_member_name(member, entry['id'])
                if not isinstance(polygons, list) or not polygons:
                    raise ValueError(f'{entry["id"]}/{member}: requires polygon list')
                for poly in polygons:
                    if len(poly) < 3:
                        raise ValueError(f'{entry["id"]}/{member}: polygon needs >=3 points')
        if entry['islands'] is not None:
            isl = entry['islands']
            members = isl.get('members')
            if not isinstance(members, list) or len(members) < 2:
                raise ValueError(f'{entry["id"]}: islands requires a members list of >=2 names')
            if len(set(members)) != len(members):
                raise ValueError(f'{entry["id"]}: duplicate island member names')
            for member in members:
                _require_safe_member_name(member, entry['id'])
            seeds = isl.get('seeds')
            if seeds is not None:
                if not isinstance(seeds, dict) or any(m not in members for m in seeds):
                    raise ValueError(f'{entry["id"]}: island seeds must name declared members')
            frag_map = isl.get('frag_map')
            if frag_map is not None:
                if not isinstance(frag_map, dict) or any(v not in members for v in frag_map.values()):
                    raise ValueError(f'{entry["id"]}: island frag_map values must be declared members')
        if entry['canvas_leaf'] is not None:
            cf = entry['canvas_leaf']
            if not isinstance(cf, dict) or not entry['psd_indices']:
                raise ValueError(f'{entry["id"]}: canvas_leaf requires at least one psd leaf index')
            if entry['anatomy'] is not None or entry['islands'] is not None:
                raise ValueError(
                    f'{entry["id"]}: canvas_leaf cannot combine with anatomy/islands partitions '
                    '— the canvas split must return complete pieces, and anatomy partitioning '
                    'of the same leaf is not supported in the mixed intake')
            if type(cf.get('index')) is not int or cf['index'] not in entry['psd_indices']:
                raise ValueError(
                    f'{entry["id"]}: canvas_leaf.index must be one of its psd_indices — '
                    'when the fused body spans several leaves the declared set composites '
                    'into the verified canvas baseline and index names the primary leaf')
            pm = cf.get('piece_map')
            if not isinstance(pm, dict) or not pm:
                raise ValueError(f'{entry["id"]}: canvas_leaf requires a non-empty piece_map '
                                 '(canvas node id -> piece name)')
            for nid, piece in pm.items():
                _require_safe_member_name(piece, entry['id'])
            if cf.get('rest_piece') is not None:
                if not isinstance(cf['rest_piece'], str) or not cf['rest_piece']:
                    raise ValueError(
                        f'{entry["id"]}: canvas_leaf.rest_piece must be a piece name — '
                        'unclaimed visible pixels fall to that host piece instead of being '
                        'flooded to whichever moving piece is nearest')
            drops = cf.get('drop_nodes')
            if drops is not None:
                if not isinstance(drops, list) or not all(isinstance(n, str) and n for n in drops):
                    raise ValueError(f'{entry["id"]}: canvas_leaf.drop_nodes must be a list of node ids')
                if set(drops) & set(pm):
                    raise ValueError(f'{entry["id"]}: a canvas node cannot be both mapped and dropped')
            crop = cf.get('crop')
            if crop is not None:
                if (not isinstance(crop, list) or len(crop) != 4
                        or any(type(v) is not int for v in crop)):
                    raise ValueError(f'{entry["id"]}: canvas_leaf.crop must be [x0,y0,x1,y1] ints')
        parts.append(entry)
    # Consistency across canvas_leaf parts sharing one leaf.
    cf_groups = {}
    for entry in parts:
        if entry['canvas_leaf'] is not None:
            key = entry['canvas_leaf']['index']
            cf_groups.setdefault(key, []).append(entry)
    for leaf_index, group in cf_groups.items():
        imports = {str(p['canvas_leaf'].get('import_dir')) for p in group}
        crops = {json.dumps(p['canvas_leaf'].get('crop')) for p in group}
        if len(imports) != 1 or len(crops) != 1:
            raise ValueError(
                f'canvas_leaf parts on leaf {leaf_index} must share one import_dir and crop')
        # Multi-leaf composites (engine extension 1.A): every part sharing one
        # canvas leaf block must declare the IDENTICAL psd_indices set — the
        # composite baseline is one object, so a part disagreeing about its
        # membership would verify against a different image.
        index_sets = {tuple(p['psd_indices']) for p in group}
        if len(index_sets) != 1:
            raise ValueError(
                f'canvas_leaf parts on leaf {leaf_index} must declare the identical '
                'psd_indices set — the composite canvas baseline is shared')
        merged = {}
        for p in group:
            for nid, piece in p['canvas_leaf']['piece_map'].items():
                if nid in merged and merged[nid] != piece:
                    raise ValueError(f'canvas node {nid} maps to two different pieces')
                merged[nid] = piece
        rest_pieces = {json.dumps(p['canvas_leaf'].get('rest_piece')) for p in group}
        drop_sets = {json.dumps(sorted(p['canvas_leaf'].get('drop_nodes') or [])) for p in group}
        if len(rest_pieces) != 1 or len(drop_sets) != 1:
            raise ValueError(
                f'canvas_leaf parts on leaf {leaf_index} must share one rest_piece and drop_nodes')
        merged_rest = json.loads(rest_pieces.pop())
        merged_drops = json.loads(drop_sets.pop())
        if merged_rest is not None and merged_rest not in merged.values():
            raise ValueError(
                f'canvas_leaf.rest_piece {merged_rest!r} must name a piece in the merged piece_map '
                f'{sorted(set(merged.values()))}')
        for p in group:
            p['canvas_leaf']['piece_map'] = merged
            p['canvas_leaf']['rest_piece'] = merged_rest
            p['canvas_leaf']['drop_nodes'] = merged_drops
    removed_layers = data.get('removed_layers')
    if removed_layers is not None:
        if not isinstance(removed_layers, list):
            raise ValueError('removed_layers must be a list')
        for pos, entry in enumerate(removed_layers):
            if (not isinstance(entry, dict) or type(entry.get('index')) is not int
                    or entry['index'] < 0 or entry.get('reason') != 'user_removed'
                    or not isinstance(entry.get('approval'), str) or not entry['approval'].strip()):
                raise ValueError(
                    f'removed_layers row {pos}: requires index (int >= 0), '
                    'reason "user_removed" and a non-empty approval string naming the user decision')
    orders = [p['draw_order'] for p in parts]
    if len(set(orders)) != len(orders):
        raise ValueError('duplicate draw_order in spec parts')
    # Leaf-overlap guard: canvas_leaf parts intentionally share one fused
    # leaf — each piece claims the same single psd index because the merged
    # Canvas pieces replace that leaf's whole draw block. Non-canvas parts may
    # never overlap, and a canvas leaf may not be partially claimed by a
    # non-canvas part either.
    canvas_leaf_indices = {idx for p in parts if p['canvas_leaf'] is not None
                           for idx in p['psd_indices']}
    seen = {}
    for entry in parts:
        for idx in entry['psd_indices']:
            prev = seen.get(idx)
            if prev is None:
                seen[idx] = entry
                continue
            both_canvas = (entry['canvas_leaf'] is not None and prev['canvas_leaf'] is not None
                           and entry['canvas_leaf']['index'] == prev['canvas_leaf']['index'])
            if not both_canvas:
                raise ValueError(f'psd leaf indices {[idx]} claimed by multiple parts')
        if entry['canvas_leaf'] is None and any(i in canvas_leaf_indices for i in entry['psd_indices']):
            raise ValueError(f'psd leaf indices {sorted(i for i in entry["psd_indices"] if i in canvas_leaf_indices)} claimed by multiple parts')
    return data, parts


def _layer_arrays(layer, size):
    img = layer.topil()
    if img is None:
        return None
    arr = np.asarray(img.convert('RGBA'), dtype=np.uint8)
    canvas = np.zeros((size[1], size[0], 4), np.uint8)
    x0, y0 = int(getattr(layer, 'left', 0)), int(getattr(layer, 'top', 0))
    h, w = arr.shape[:2]
    x1, y1 = min(size[0], x0 + w), min(size[1], y0 + h)
    cx0, cy0 = max(0, x0), max(0, y0)
    if x1 <= cx0 or y1 <= cy0:
        return canvas
    sx0, sy0 = cx0 - x0, cy0 - y0
    canvas[cy0:y1, cx0:x1] = arr[sy0:sy0 + (y1 - cy0), sx0:sx0 + (x1 - cx0)]
    return canvas


def detect_hidden_layers(psd, layers, exclude_ids=(), extra_hide=(), user_removed=()):
    """Pick PSD leaves that must be hidden from the foreground composite.

    Flat background layers reuse the local_matte detector. Echo silhouettes
    are full-figure copy leaves that sit at the bottom of the leaf stack and
    are almost entirely covered by the real figure layers: they contribute
    nothing visible at rest but tear into flat color blobs behind joint gaps
    as soon as the figure animates.
    """
    from .local_matte import _is_psd_bg_layer
    from .psd_layer_split import _is_effectively_visible, _layer_path

    cw, ch = int(psd.width), int(psd.height)
    top_ids = {id(layer): pos for pos, layer in enumerate(list(psd))}
    hidden = []
    hidden_idx = set()
    for idx, layer in enumerate(layers):
        if not _is_effectively_visible(layer):
            continue
        is_bottom = id(layer) in top_ids and top_ids[id(layer)] <= 2
        if _is_psd_bg_layer(layer, cw, ch, is_bottom=is_bottom):
            hidden.append(dict(index=idx, path=_layer_path(layer),
                               reason='flat_background'))
            hidden_idx.add(idx)

    # Echo silhouettes: >=85% of the leaf's alpha pixels are occluded by the
    # union of the leaves ABOVE it (a copy of the figure hiding underneath),
    # and only the lowest stack positions qualify — the topmost leaf of the
    # real figure can never be its own echo.
    arrays = {}
    for idx, layer in enumerate(layers):
        if idx in hidden_idx or not _is_effectively_visible(layer):
            continue
        arr = _layer_arrays(layer, (cw, ch))
        if arr is not None and (arr[..., 3] > 15).any():
            arrays[idx] = arr[..., 3] > 15
    order_low_first = sorted(arrays)  # descendants() order is back-to-front
    n_positions = len(order_low_first)
    for pos, idx in enumerate(order_low_first):
        if pos >= ECHO_MAX_DEPTH or pos >= n_positions - 1:
            continue  # deep fringe only; the visible top leaf is never an echo
        alpha = arrays[idx]
        total = int(alpha.sum())
        area_ratio = float(total) / float(cw * ch)
        if area_ratio < ECHO_MIN_AREA_RATIO:
            continue
        above = np.zeros((ch, cw), bool)
        for upper in order_low_first[pos + 1:]:
            above |= arrays[upper]
        covered_ratio = float((alpha & above).sum()) / float(total)
        union_share = float((alpha & above).sum()) / float(max(int(above.sum()), 1))
        if covered_ratio >= ECHO_MIN_COVERED_RATIO and union_share >= ECHO_MIN_UNION_SHARE:
            layer = layers[idx]
            hidden.append(dict(index=idx, path=_layer_path(layer),
                               reason='echo_silhouette', covered_ratio=round(covered_ratio, 4),
                               union_share=round(union_share, 4),
                               area_ratio=round(area_ratio, 4)))
            hidden_idx.add(idx)

    for idx in (int(i) for i in extra_hide):
        if idx in hidden_idx:
            continue
        layer = layers[idx]
        # A manual hide may only discard leaves that contribute nothing to
        # the artwork: invisible in the PSD itself or alpha-empty. Anything
        # else is a structural part and hiding it would silently remove real
        # content from the verified foreground.
        if _is_effectively_visible(layer):
            arr = _layer_arrays(layer, (cw, ch))
            if arr is not None and (arr[..., 3] > 15).any():
                raise ValueError(
                    f'--hide index {idx} ({getattr(layer, "name", "")}) is a visible, '
                    'non-empty leaf — only flat backgrounds, echo silhouettes and '
                    'empty/invisible leaves may be hidden')
        hidden.append(dict(index=idx, path=_layer_path(layer),
                           reason='manual_exclude'))
        hidden_idx.add(idx)

    # user_removed: 用户明确批准整叶去除的可见叶（如原画携带的黑墨框/硬切投影/
    # 多余刀光）。这些叶对最终画面有贡献，去除是有意的艺术决定，必须逐条
    # 登记索引/路径/批准来源，回放时按同一集合重建，绝不放宽其他隐藏规则。
    for entry in user_removed:
        idx = int(entry['index'])
        if idx in hidden_idx:
            # 已被常规规则隐藏的叶不允许重复登记为 user_removed —— 登记必须
            # 精确描述真正被用户批准去掉的可见内容。
            raise ValueError(
                f'removed_layers index {idx} is already hidden by detection rules; '
                'user_removed must name visible contributing leaves only')
        if not 0 <= idx < len(layers):
            raise ValueError(f'removed_layers index {idx} out of range')
        layer = layers[idx]
        if layer.is_group():
            raise ValueError(f'removed_layers index {idx} is a group, not a leaf')
        arr = _layer_arrays(layer, (cw, ch))
        if arr is None or not (arr[..., 3] > 15).any():
            raise ValueError(
                f'removed_layers index {idx} ({getattr(layer, "name", "")}) is alpha-empty; '
                'user_removed is only for visible contributing leaves')
        hidden.append(dict(index=idx, path=_layer_path(layer),
                           reason='user_removed',
                           approval=str(entry.get('approval') or '')))
        hidden_idx.add(idx)
    return sorted(hidden, key=lambda h: h['index'])


def composite_foreground(psd, hidden_indices):
    hidden_idx = set(int(i) for i in hidden_indices)
    descendants = list(psd.descendants())
    index_of = {id(layer): idx for idx, layer in enumerate(descendants)}
    comp = psd.composite(layer_filter=lambda layer: getattr(layer, 'visible', True)
                         and index_of.get(id(layer)) not in hidden_idx)
    return np.asarray(comp.convert('RGBA'), dtype=np.uint8)


def premultiply_resize(rgba, size):
    """Resize straight-alpha RGBA through premultiplied space (no dark fringe)."""
    target_w, target_h = int(size[0]), int(size[1])
    if (rgba.shape[1], rgba.shape[0]) == (target_w, target_h):
        return np.ascontiguousarray(rgba)
    src = rgba.astype(np.float32)
    alpha = src[..., 3:4] / 255.0
    premul = src.copy()
    premul[..., :3] *= alpha
    resized = cv2.resize(premul, (target_w, target_h), interpolation=cv2.INTER_AREA)
    out_a = resized[..., 3:4]
    out = resized.copy()
    np.divide(resized[..., :3], np.maximum(out_a / 255.0, 1e-6), out=out[..., :3],
              where=out_a > 0.5)
    out[..., :3] = np.clip(out[..., :3], 0, 255)
    return np.rint(out).astype(np.uint8)


def even_work_size(psd_width, psd_height, long_edge=MAX_EDGE_PX):
    """Even width/height with the long edge at most long_edge, preserving ratio."""
    if int(long_edge) > MAX_EDGE_PX:
        raise ValueError(f'long_edge {long_edge} exceeds the hard maximum {MAX_EDGE_PX}')
    scale = min(1.0, float(long_edge) / float(max(psd_width, psd_height)))
    w = int(round(psd_width * scale))
    h = int(round(psd_height * scale))
    w -= w % 2
    h -= h % 2
    if w <= 0 or h <= 0:
        raise ValueError('psd dimensions too small for an even working size')
    return w, h


def polygon_mask(points, size):
    mask = np.zeros((size[1], size[0]), np.uint8)
    pts = np.array([(int(round(x)), int(round(y))) for x, y in points], np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def scaled_anatomy_members(members, psd_width, psd_height, work_size, scale):
    """Rescale spec polygon coordinates into the final working frame.

    Spec polygons are authored at round(psd * scale) — the declared working
    frame. The final frame may differ by at most a couple of pixels because
    width/height are forced even; scale the points by the true ratio.
    """
    if scale is None:
        declared_w, declared_h = psd_width, psd_height
    else:
        declared_w = int(round(psd_width * float(scale)))
        declared_h = int(round(psd_height * float(scale)))
    fx = work_size[0] / max(1, declared_w)
    fy = work_size[1] / max(1, declared_h)
    if abs(fx - 1.0) < 1e-9 and abs(fy - 1.0) < 1e-9:
        return members
    out = {}
    for name, polys in members.items():
        out[name] = [[(float(x) * fx, float(y) * fy) for x, y in poly] for poly in polys]
    return out


STRAIGHT_CUT_MIN_RUN_PX = 40
SOLID_CUT_ALPHA_THRESHOLD = 128
ZIGZAG_MIN_TRANSITIONS = 6
ZIGZAG_MIN_CLUSTER_LINES = 8
ZIGZAG_SCAN_GAP_LINES = 2


def check_anatomy_straight_cuts(pieces, alpha_channel, *, min_run=STRAIGHT_CUT_MIN_RUN_PX):
    """Reject axis-aligned straight cuts through solid interior pixels.

    A long run of seam pixels sharing one row (horizontal cut) or one column
    (vertical cut) between two members is a flush knife cut through continuous
    material: motion then shears the two sides apart along a perfectly straight
    line, which stays visible no matter how much seam backing hides the
    transparent gap. Cuts must instead follow natural occlusion boundaries
    (belts, hems, armor edges) as polylines.
    """
    names = list(pieces)
    if len(names) < 2:
        return
    alpha = alpha_channel > 0
    # "Solid interior" means opaque material: a seam running along an
    # anti-aliased translucent edge does not shear continuous solid pixels,
    # so only alpha >= the opaque threshold counts toward the straight-cut run.
    solid = alpha_channel >= SOLID_CUT_ALPHA_THRESHOLD
    label = np.zeros(alpha.shape, np.int32)
    for idx, name in enumerate(names, 1):
        label[pieces[name]] = idx

    def scan(adj, up, dn, orient):
        ys, xs = np.nonzero(adj)
        if not len(ys):
            return []
        ta = up[ys, xs]; tb = dn[ys, xs]
        if orient == 'horizontal':
            line_of, pos_of = ys, xs
        else:
            line_of, pos_of = xs, ys
        # Normalize unordered member pairs so a pair that flips handedness
        # (A/B -> B/A) mid-run still counts as one continuous straight cut.
        pa = np.minimum(ta, tb); pb = np.maximum(ta, tb)
        order = np.lexsort((pos_of, line_of))
        line_of = line_of[order]; pos_of = pos_of[order]
        pa = pa[order]; pb = pb[order]
        out = []
        start = 0
        n = len(line_of)
        while start < n:
            end = start + 1
            while (end < n and line_of[end] == line_of[start]
                   and pa[end] == pa[start] and pb[end] == pb[start]
                   and pos_of[end] == pos_of[end - 1] + 1):
                end += 1
            length = end - start
            if length >= min_run:
                out.append((orient, names[int(pa[start]) - 1], names[int(pb[start]) - 1],
                            int(line_of[start]),
                            (int(pos_of[start]), int(pos_of[end - 1])), length))
            start = end
        return out

    offenders = []
    # Horizontal seams: same column, vertically adjacent rows.
    up = np.zeros_like(label); dn = np.zeros_like(label)
    adj = np.zeros(alpha.shape, bool)
    up[:-1, :] = label[:-1, :]; dn[:-1, :] = label[1:, :]
    adj[:-1, :] = solid[:-1, :] & solid[1:, :] & (label[:-1, :] != label[1:, :])
    offenders += scan(adj, up, dn, 'horizontal')
    # Vertical seams: same row, horizontally adjacent columns.
    up = np.zeros_like(label); dn = np.zeros_like(label)
    adj = np.zeros(alpha.shape, bool)
    up[:, :-1] = label[:, :-1]; dn[:, :-1] = label[:, 1:]
    adj[:, :-1] = solid[:, :-1] & solid[:, 1:] & (label[:, :-1] != label[:, 1:])
    offenders += scan(adj, up, dn, 'vertical')

    if offenders:
        detail = '; '.join(
            f'{orient} cut between {a}/{b} at {"y" if orient == "horizontal" else "x"}={line} '
            f'span {span[0]}..{span[1]} ({length}px continuous collinear run)'
            for orient, a, b, line, span, length in offenders[:4])
        raise ValueError(
            'anatomy partition crosses solid interior pixels with an axis-aligned straight cut '
            f'(>= {min_run}px continuous collinear seam): {detail}. '
            'Straight horizontal/vertical knife cuts through continuous material shear visibly '
            'apart in motion regardless of seam backing — re-route the polygon boundary along '
            'natural occlusion edges (belt/hem/armor lines) as a polyline.')


def _line_member_transitions(labels, solid):
    """Count sign changes between distinct member labels along one scanline.

    Only solid (opaque) interior material counts: the scanline is clipped to
    the first/last solid member pixel and zero-alpha gaps inside are skipped
    without splitting the run. A scanline with fewer than 20 member pixels
    carries no measurable seam."""
    members_here = (labels > 0) & solid
    idx = np.nonzero(members_here)[0]
    if len(idx) < 20:
        return 0
    lo, hi = int(idx.min()), int(idx.max())
    segment = labels[lo:hi + 1] * solid[lo:hi + 1].astype(np.int32)
    dense = segment[segment != 0]
    if len(dense) < 2:
        return 0
    return int((dense[1:] != dense[:-1]).sum())


def zigzag_hit_clusters(lines, *, min_transitions=ZIGZAG_MIN_TRANSITIONS,
                        scan_gap_lines=ZIGZAG_SCAN_GAP_LINES):
    """Group scanlines that interdigitate into gap-tolerant clusters.

    lines: iterable of (scanline_index, transition_count). Hits closer than
    scan_gap_lines apart merge into one cluster; each cluster is returned as
    the list of hit scanline indices themselves — the gate counts how many
    scanlines actually interdigitate, never the first-to-last span, so
    skipped rows inside the tolerance cannot inflate the count."""
    out = []
    current = []
    last_hit = None
    for li, transitions in lines:
        if transitions >= min_transitions:
            if last_hit is None or li - last_hit <= scan_gap_lines:
                current.append(li)
            else:
                out.append(current)
                current = [li]
            last_hit = li
    if current:
        out.append(current)
    return out


def check_anatomy_zigzag_cuts(pieces, alpha_channel, *,
                              min_transitions=ZIGZAG_MIN_TRANSITIONS,
                              min_cluster_lines=ZIGZAG_MIN_CLUSTER_LINES,
                              scan_gap_lines=ZIGZAG_SCAN_GAP_LINES):
    """Reject high-frequency zigzag cuts through solid interior pixels.

    A seam whose members interdigitate back and forth — triangle teeth,
    zipper steps, sawtooth polylines — shears visibly in motion exactly like
    a straight knife cut: the teeth slide against each other and open
    regular triangular gaps along bare skin or continuous material. Natural
    occlusion boundaries (belts, hems, armor edges, neck/shoulder curves)
    never interdigitate: each scanline crosses the member boundary at most
    once. The detector counts member-label transitions per scanline in both
    orientations and rejects sustained clusters of scanlines with many
    transitions."""
    names = list(pieces)
    if len(names) < 2:
        return
    label = np.zeros(alpha_channel.shape, np.int32)
    for idx, name in enumerate(names, 1):
        label[pieces[name]] = idx
    solid = alpha_channel >= SOLID_CUT_ALPHA_THRESHOLD

    offenders = []
    for orient, (label_scan, solid_scan) in (('horizontal', (label, solid)),
                                             ('vertical', (label.T, solid.T))):
        lines = [(li, _line_member_transitions(label_scan[li], solid_scan[li]))
                 for li in range(label_scan.shape[0])]
        for cluster in zigzag_hit_clusters(lines, min_transitions=min_transitions,
                                           scan_gap_lines=scan_gap_lines):
            # The gate counts how many scanlines actually interdigitate —
            # sparse clusters with skipped rows must not inflate the count
            # by the gaps between hits.
            if len(cluster) >= min_cluster_lines:
                axis = 'y' if orient == 'horizontal' else 'x'
                offenders.append((orient, axis, cluster[0], cluster[-1], len(cluster)))

    if offenders:
        detail = '; '.join(
            f'{orient} zigzag seam scanlines {axis}={start}..{end} '
            f'({hit_lines} scanlines with >= {min_transitions} member transitions)'
            for orient, axis, start, end, hit_lines in offenders[:4])
        raise ValueError(
            'anatomy partition crosses solid interior pixels with a high-frequency zigzag cut '
            '(members interdigitate back and forth): '
            + detail + '. Zigzag/sawtooth seams shear open regular triangular gaps in motion — '
            'route the polygon boundary along a natural occlusion edge (belt/hem/armor line) as a '
            'smooth polyline, or split the fused leaf with the canvas workflow instead.')


def write_anatomy_split_overlay(source_rgba, entries, out_path):
    """Render every anatomy member's outline and name onto the artwork.

    entries: list of (entry_id, {member: member_texture_rgba}) in draw order.
    Each member contour is drawn in a distinct high-contrast colour with a
    dark halo so it stays readable on both light and dark artwork, and the
    member name is stamped at its largest contour's centroid. The overlay
    makes misplaced anatomy cuts — seams wandering into the waist, crotch or
    bare thighs — visible at a glance."""
    canvas = np.asarray(source_rgba).copy()
    palette = [
        (255, 64, 64), (64, 224, 64), (64, 128, 255), (255, 200, 32),
        (255, 64, 255), (64, 224, 224), (255, 128, 32), (160, 96, 255),
        (128, 224, 64), (255, 96, 160), (96, 160, 255), (224, 224, 96),
    ]
    dark = (16, 16, 16)
    # Member name labels are collected first and stamped AFTER the RGBA
    # artwork is flattened to RGB — a 3-channel putText colour on an RGBA
    # canvas writes alpha 0, so the label would vanish in the flattening.
    labels = []
    colour_index = 0
    for _entry_id, members in entries:
        for member, texture in members.items():
            colour = palette[colour_index % len(palette)]
            colour_index += 1
            mask = (texture[..., 3] > 0).astype(np.uint8)
            if not mask.any():
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cv2.drawContours(canvas, contours, -1, dark + (255,), 5)
            cv2.drawContours(canvas, contours, -1, colour + (255,), 2)
            largest = max(contours, key=cv2.contourArea)
            moments = cv2.moments(largest)
            if moments['m00'] <= 0:
                continue
            cx = int(moments['m10'] / moments['m00'])
            cy = int(moments['m01'] / moments['m00'])
            labels.append((member, cx - 30, cy, colour))
    rgb = canvas[..., :3]
    alpha = canvas[..., 3:4] / 255.0
    background = np.full_like(rgb, 32)
    flat = np.clip(rgb.astype(np.float32) * alpha + background.astype(np.float32) * (1 - alpha),
                   0, 255).astype(np.uint8)
    for member, lx, ly, colour in labels:
        cv2.putText(flat, member, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 1.4, dark, 8, cv2.LINE_AA)
        cv2.putText(flat, member, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colour, 3, cv2.LINE_AA)
    Image.fromarray(flat, 'RGB').save(out_path, quality=92)


def anatomy_partition(group_rgba, members, size):
    """Split a fused anatomy leaf into strictly disjoint member pieces.

    members: {name: [polygon point lists]} — priority order is the dict order
    (earlier members win contested pixels); leftover alpha is assigned to the
    nearest claimed pixel. The member union must exactly equal the leaf alpha.
    """
    alpha = group_rgba[..., 3] > 0
    names = list(members)
    assign = {}
    remaining = alpha.copy()
    for name in names:
        zone = np.zeros(alpha.shape, bool)
        for poly in members[name]:
            zone |= polygon_mask(poly, size)
        claimed = alpha & zone & remaining
        assign[name] = claimed
        remaining &= ~claimed
    if remaining.any():
        # Nearest-member fill via distance transform indices — memory bounded
        # (the brute-force pairwise scan needs gigabytes on 4K frames).
        from scipy.ndimage import distance_transform_edt
        label_map = np.zeros(alpha.shape, np.int32)
        for idx, name in enumerate(names, 1):
            label_map[assign[name]] = idx
        _, indices = distance_transform_edt(label_map == 0, return_indices=True)
        ys, xs = np.nonzero(remaining)
        nearest = label_map[indices[0, ys, xs], indices[1, ys, xs]]
        for idx, name in enumerate(names, 1):
            sel = nearest == idx
            if sel.any():
                add = np.zeros(alpha.shape, bool)
                add[ys[sel], xs[sel]] = True
                assign[name] |= add
    pieces = {}
    union = np.zeros(alpha.shape, bool)
    for name in names:
        member = assign[name] & alpha & ~union
        union |= member
        pieces[name] = member
    missing = alpha & ~union
    if missing.any():
        pieces[names[0]] |= missing
        union |= missing
    if not np.array_equal(union, alpha):
        raise ValueError('anatomy partition must cover exactly the leaf alpha')
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (pieces[a] & pieces[b]).any():
                raise ValueError(f'anatomy members {a}/{b} overlap')
    check_anatomy_straight_cuts(pieces, group_rgba[..., 3])
    check_anatomy_zigzag_cuts(pieces, group_rgba[..., 3])
    out = {}
    for name, mask in pieces.items():
        if not mask.any():
            raise ValueError(f'anatomy member {name!r} partitions to an empty alpha piece')
        tex = np.zeros_like(group_rgba)
        tex[mask] = group_rgba[mask]
        out[name] = tex
    return out


def island_partition(group_rgba, members, *, seeds=None, frag_map=None, min_px=2000, thresh=15):
    """Split a leaf group into members along connected components.

    The largest len(members) islands seed members in order unless explicit
    seeds (size-ranked, 1-based) are given; frag_map pins specific ranked
    islands to members; everything else grows into the nearest member.
    Union exactly equals the leaf alpha, members strictly disjoint."""
    alpha = group_rgba[..., 3] > 0
    h, w = alpha.shape
    num, labels, stats, cents = cv2.connectedComponentsWithStats(
        (group_rgba[..., 3] > thresh).astype(np.uint8), 8)
    # Ranked candidate islands large enough to seed or be frag-mapped; all
    # smaller fragments fall through to nearest-member growth.
    big = sorted([c for c in range(1, num) if stats[c, 4] >= min(500, min_px)],
                 key=lambda c: -stats[c, 4])
    names = list(members)
    rank_of = {comp: i + 1 for i, comp in enumerate(big)}
    assigned = {}
    assigned_comps = set()
    if seeds:
        for name in names:
            comp_ranks = seeds.get(name) or []
            mask = np.zeros((h, w), bool)
            for r in comp_ranks:
                comp = big[int(r) - 1]
                mask |= alpha & (labels == comp)
                assigned_comps.add(comp)
            assigned[name] = mask
    else:
        for name, comp in zip(names, big[:len(names)]):
            assigned[name] = alpha & (labels == comp)
            assigned_comps.add(comp)
    for name in names:
        assigned.setdefault(name, np.zeros((h, w), bool))
    for rank_str, name in (frag_map or {}).items():
        comp = big[int(rank_str) - 1]
        if comp in assigned_comps:
            continue
        assigned[name] |= alpha & (labels == comp)
        assigned_comps.add(comp)
    used = np.zeros((h, w), bool)
    for mask in assigned.values():
        used |= mask
    leftover = alpha & ~used
    if leftover.any():
        order = names
        label_map = np.zeros((h, w), np.int32)
        for idx, name in enumerate(order, 1):
            label_map[assigned[name]] = idx
        cur = label_map.copy()
        frontier = cur > 0
        todo = leftover.copy()
        while todo.any():
            dil = cv2.dilate(frontier.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            edge = dil & todo
            if not edge.any():
                break
            for idx, name in enumerate(order, 1):
                srcmask = (cur == idx) & frontier
                if not srcmask.any():
                    continue
                grow = cv2.dilate(srcmask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & edge
                if grow.any():
                    cur[grow] = idx
            frontier = dil
            todo &= ~edge
            if not frontier.any():
                break
        for idx, name in enumerate(order, 1):
            sel = leftover & (cur == idx)
            if sel.any():
                assigned[name] |= sel
        still = leftover & (cur == 0)
        if still.any():
            assigned[order[0]] |= still
    pieces = {}
    union = np.zeros((h, w), bool)
    for name in names:
        mask = assigned[name] & alpha & ~union
        union |= mask
        pieces[name] = mask
    missing = alpha & ~union
    if missing.any():
        pieces[names[0]] |= missing
        union |= missing
    if not np.array_equal(union, alpha):
        raise ValueError('island members must exactly cover the leaf alpha')
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if (pieces[a] & pieces[b]).any():
                raise ValueError(f'island members {a}/{b} overlap')
    out = {}
    for name, mask in pieces.items():
        if not mask.any():
            raise ValueError(f'island member {name!r} partitions to an empty alpha piece')
        tex = np.zeros_like(group_rgba)
        tex[mask] = group_rgba[mask]
        out[name] = tex
    return out


def prepare_zero_canvas(psd_path, spec_path, out_dir, *, long_edge=MAX_EDGE_PX, extra_hide=(),
                        scale=None, canvas_leaf=None, canvas_import=None):
    """Prepare the zero-canvas intake. Returns a report dict.

    scale: optional output-size control only (PSD-to-working-frame ratio,
    e.g. 0.5). It never describes where anatomy polygons live: the spec must
    declare polygon_scale for its coordinate frame (1.0 = original PSD
    resolution), and polygon coordinates are mapped once into the final
    working frame regardless of the output size chosen.
    """
    from psd_tools import PSDImage
    from .psd_layer_split import PsdPartSpec, split_from_psd, _layer_path
    from .solid_alpha import write_normalization, normalize_solid_interior_alpha

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec_data, spec_parts = load_spec(spec_path)
    if canvas_leaf is not None:
        matches = [p for p in spec_parts if int(canvas_leaf) in p['psd_indices']]
        if not matches:
            raise ValueError(
                f'--canvas-leaf {canvas_leaf}: no spec part claims this leaf — declare '
                'the fused leaf (or its composite leaf set) in one spec part first')
        for entry in matches:
            leaf_cfg = entry.get('canvas_leaf') or {}
            leaf_cfg = dict(leaf_cfg)
            leaf_cfg['index'] = int(canvas_leaf)
            if canvas_import is not None:
                leaf_cfg['import_dir'] = str(canvas_import)
            entry['canvas_leaf'] = leaf_cfg
        shared = {str(p['canvas_leaf'].get('import_dir')) for p in matches}
        piece_maps = [dict(p['canvas_leaf'].get('piece_map') or {}) for p in matches]
        merged_map = {}
        for pm in piece_maps:
            for nid, piece in pm.items():
                if nid in merged_map and merged_map[nid] != piece:
                    raise ValueError(f'canvas node {nid} maps to two different pieces')
                merged_map[nid] = piece
        for entry in matches:
            entry['canvas_leaf']['piece_map'] = merged_map
    # Polygon coordinate frames must be declared, never defaulted: with no
    # declaration the polygons used to be read as full-resolution PSD pixels,
    # which silently shrinks artwork-frame annotations into a corner and the
    # nearest-member fallback then hides the misassignment completely (every
    # member still ends up non-empty). Any part carrying anatomy polygons or
    # island seeds requires the spec to state the PSD-to-frame ratio its
    # coordinates were authored at (polygon_scale). This is ONLY a coordinate
    # frame declaration for scaled_anatomy_members: the output working size is
    # still governed by the explicit CLI scale or the usual even_work_size /
    # long_edge path — polygon_scale=1.0 (full-resolution annotations) on a PSD
    # longer than the 4096px cap stays legal because the frame is downscaled as
    # before and the polygons are remapped onto it.
    needs_frame = any(entry['anatomy'] is not None or entry['islands'] is not None
                      for entry in spec_parts)
    declared = spec_data.get('polygon_scale')
    if needs_frame:
        if declared is None:
            raise ValueError(
                'spec declares anatomy/islands partitions but no top-level polygon_scale: '
                'authoring at the scaled working frame requires "polygon_scale": <psd-to-frame '
                'ratio> (for example 0.7654 for a 5351px PSD on a 4096px frame); '
                'full-resolution PSD coordinates require "polygon_scale": 1.0. '
                'Undeclared frames double-shrink polygons into a corner and the nearest-member '
                'fallback hides the misassignment, so this fails closed.')
        if type(declared) not in (int, float) or not 0 < float(declared) <= 1.0:
            raise ValueError('polygon_scale must be a number within (0, 1], got {!r}'.format(declared))
    psd_path = Path(psd_path).resolve()
    # The intake must be self-contained evidence: copy the artist PSD into the
    # output directory (unless it already lives there) so the ownership recipe
    # never references files outside the evidence root.
    psd_copy = out / 'artist-source.psd'
    try:
        same_file = psd_copy.exists() and psd_copy.resolve() == psd_path
    except OSError:
        same_file = False
    if not same_file:
        import shutil
        if psd_copy.exists():
            psd_copy.unlink()
        shutil.copyfile(psd_path, psd_copy)
    psd_path = psd_copy
    psd = PSDImage.open(str(psd_path))
    layers = list(psd.descendants())
    removed_entries = spec_data.get('removed_layers') or []
    claimed = {i for entry in spec_parts for i in entry['psd_indices']}
    # Single-partition unification (stage 2): the same leaf validation and
    # artist-order proof the acceptance verifier replays now also run at
    # intake, against the real PSD — a bad spec fails at preparation time
    # instead of only at downstream verification.
    from .partition import validate_leaf_group, prove_artist_order
    leaf_rows = []
    for entry in spec_parts:
        indices = list(entry['psd_indices'])
        if any(i >= len(layers) for i in indices):
            raise ValueError(f'{entry["id"]}: psd leaf index out of range for this PSD')
        leaf_rows.append({'name': entry['id'], 'drawOrder': entry['draw_order'],
                          'psd_indices': indices,
                          'psd_paths': [_layer_path(layers[i]) for i in indices]})
    # canvas_leaf parts intentionally share one fused leaf across their block:
    # collapse them to the shared-leaf parent group for validation, mirroring
    # the verifier's canvas_parent treatment.
    canvas_groups = {}
    non_canvas_rows = []
    for entry, row in zip(spec_parts, leaf_rows):
        if entry['canvas_leaf'] is not None:
            canvas_groups.setdefault(entry['canvas_leaf']['index'], []).append((entry, row))
        else:
            non_canvas_rows.append((entry, row))
    # Member-expanded rows mirror exactly what the emission loop writes into
    # the receipt: anatomy/islands parts decompose into consecutive member
    # rows sharing identical leaf declarations. Intake validation therefore
    # consumes the same expanded rows the verifier will read downstream —
    # one partition pipeline, one validation.
    from .partition import expand_member_rows
    non_canvas_entries = [entry for entry, _ in non_canvas_rows]
    expanded = expand_member_rows(non_canvas_entries)
    paths_by_part = {}
    for entry, row in non_canvas_rows:
        paths_by_part[entry['id']] = row['psd_paths']
    owner_of = {}
    for entry in non_canvas_entries:
        if entry.get('anatomy') is not None:
            for member in entry['anatomy']['members']:
                owner_of[member] = entry['id']
        elif entry.get('islands') is not None:
            for member in entry['islands']['members']:
                owner_of[member] = entry['id']
        else:
            owner_of[entry['id']] = entry['id']
    for member_row in expanded:
        member_row['psd_paths'] = list(paths_by_part[owner_of[member_row['name']]])
    validate_rows = expanded
    parent_indices = set()
    for group_rows in canvas_groups.values():
        shared = sorted({i for _, row in group_rows for i in row['psd_indices']})
        parent_indices.update(shared)
    validated_intake_groups = validate_leaf_group(
        validate_rows, layers, used=set(), parent_indices=parent_indices)
    from .psd_layer_split import PsdPartSpec as _Spec
    proof_specs = [_Spec(id=entry['id'], psd_indices=tuple(entry['psd_indices']),
                         draw_order=entry['draw_order']) for entry in non_canvas_entries]
    for shared_idx, group_rows in canvas_groups.items():
        shared = sorted({i for _, row in group_rows for i in row['psd_indices']})
        order = min(e['draw_order'] for e, _ in group_rows)
        proof_specs.append(_Spec(id='canvas_parent', psd_indices=tuple(shared), draw_order=order))
    prove_artist_order(proof_specs,
                       parent_indices=tuple(sorted(parent_indices)) if parent_indices else ())

    # The digest covers exactly the groups the verifier recomputes from the
    # receipt rows: same validated groups, same canonical conversion — a
    # position-independent partition-structure fingerprint (ordering itself
    # is proven by the artist-order proof both sides run).
    from .partition import groups_to_digest_rows, groups_digest
    partition_digest_value = groups_digest(groups_to_digest_rows(validated_intake_groups))
    for entry in removed_entries:
        if entry['index'] in claimed:
            raise ValueError(
                f'removed_layers index {entry["index"]} is also claimed by a spec part — '
                'a leaf is either part of the rig or user-removed, never both')
    hidden = detect_hidden_layers(psd, layers, extra_hide=extra_hide, user_removed=removed_entries)
    hidden_indices = [h['index'] for h in hidden]

    effective_alpha_v2 = spec_data.get('ownership_recipe_version') == 2
    effective_adjust = None
    if effective_alpha_v2:
        from .psd_layer_split import compute_effective_alpha_masks
        # New intakes write recipe v3 (masks + leaf/ancestor opacity); recipes
        # carrying effective_alpha=2 replay the historical masks-only v2
        # multiplier, so already-locked v2 productions are untouched.
        effective_adjust = compute_effective_alpha_masks(psd, (int(psd.width), int(psd.height)),
                                                         include_opacity=True)
        print(f'[ownership v3] effective-alpha adjustments for {len(effective_adjust)} PSD leaves')

    foreground = composite_foreground(psd, hidden_indices)

    # Preflight (engine B): an unclaimed overlay/glow leaf with visible pixels
    # floating over EMPTY background can never be rebound onto a structural
    # part — those open-air glow pixels stay bound to whichever part declares
    # the leaf, and if no part declares it they silently vanish from every
    # piece while remaining in the verified artwork, which then fails the rest
    # composite far downstream (this exact failure cost a full batch item).
    # Detect it here and name the offending leaf, so the spec must either
    # claim the leaf into a part or user-remove it.
    from .psd_layer_split import (_is_adjustment_kind, _is_effectively_visible,
                                  _is_overlay_blend, _layer_path)
    hidden_idx_set = set(hidden_indices)
    claimed_idx_set = {i for entry in spec_parts for i in entry['psd_indices']}
    subject = foreground[..., 3] > 0
    cw, ch = int(psd.width), int(psd.height)
    fg_scale = (foreground.shape[1] / cw, foreground.shape[0] / ch)
    offenders = []
    for idx, layer in enumerate(layers):
        if idx in hidden_idx_set or idx in claimed_idx_set or layer.is_group():
            continue
        if not _is_effectively_visible(layer):
            continue
        blend = str(getattr(layer, 'blend_mode', '') or '')
        kind = str(getattr(layer, 'kind', '') or '')
        if not (_is_overlay_blend(blend) or _is_adjustment_kind(kind)):
            continue
        arr = _layer_arrays(layer, (cw, ch))
        if arr is None or not (arr[..., 3] > 15).any():
            continue
        # 采样到工作帧分辨率评估：叶像素落在空白（非 subject）区域的比例
        alpha = arr[..., 3] > 15
        ys, xs = np.nonzero(alpha)
        if len(xs) == 0:
            continue
        fx = np.clip((xs * fg_scale[0]).astype(int), 0, foreground.shape[1] - 1)
        fy = np.clip((ys * fg_scale[1]).astype(int), 0, foreground.shape[0] - 1)
        open_air = ~subject[fy, fx]
        open_px = int(open_air.sum())
        if open_px >= 64 and open_px / len(xs) > 0.02:
            offenders.append(f'{idx} ({_layer_path(layer)}): {open_px}px open-air overlay pixels')
    if offenders:
        raise ValueError(
            'unclaimed overlay/glow leaves paint visible pixels over empty background '
            'and would silently corrupt the verified artwork: ' + '; '.join(offenders) +
            '. Claim each such leaf into a spec part or declare it in removed_layers.')
    if int(long_edge) > MAX_EDGE_PX:
        raise ValueError(f'long_edge {long_edge} exceeds the hard maximum {MAX_EDGE_PX}')
    if scale is not None:
        scale = float(scale)
        if not 0 < scale <= 1.0:
            raise ValueError('scale must be within (0, 1]')
        w = int(round(int(psd.width) * scale))
        h = int(round(int(psd.height) * scale))
        work_size = (w - w % 2, h - h % 2)
    else:
        work_size = even_work_size(int(psd.width), int(psd.height), long_edge=long_edge)
    if max(work_size) > MAX_EDGE_PX or min(work_size) <= 0:
        raise ValueError(
            f'working size {work_size} violates the <= {MAX_EDGE_PX}px long-edge hard limit')
    if (foreground.shape[1], foreground.shape[0]) != tuple(work_size):
        foreground = premultiply_resize(foreground, work_size)
    w, h = work_size
    src_png = out / 'psd-foreground.png'
    Image.fromarray(foreground).save(src_png)

    normalized = normalize_solid_interior_alpha(foreground)
    norm_png = out / 'normalized-source.png'
    contour_record = None
    contour_mask_rel = spec_data.get('contour_mask')
    if contour_mask_rel is not None:
        # Optional Figma-clean contour clip: an alpha-only mask (authored
        # offline by SIFT-registering the approved clean portrait onto this
        # working frame) that clips debris outside the artist-approved
        # silhouette. The mask is copied into the evidence root and the clip
        # becomes part of the normalization record, so every downstream
        # verification replays it byte-exactly instead of trusting it.
        if not isinstance(contour_mask_rel, str):
            raise ValueError('spec contour_mask must be a path string')
        from .solid_alpha import (apply_contour_clip, contour_clip_record,
                                  extract_contour_alpha, write_contour_mask)
        mask_src = (Path(spec_path).resolve().parent / contour_mask_rel).resolve()
        with Image.open(mask_src) as mask_im:
            mask_arr = extract_contour_alpha(np.array(mask_im.convert('RGBA')))
        if mask_arr.shape != (h, w):
            raise ValueError(
                f'contour mask shape {mask_arr.shape} does not match the working frame {(h, w)}')
        mask_copy = out / 'contour-mask.png'
        mask_sha = write_contour_mask(mask_arr, mask_copy)
        unclipped = normalized
        normalized = apply_contour_clip(normalized, mask_arr)
        contour_record = contour_clip_record(
            mask_copy, mask_sha, (w, h),
            int(np.count_nonzero(unclipped[..., 3] != normalized[..., 3])))
    norm_record = write_normalization(foreground, normalized, _sha256(src_png), norm_png,
                                      contour=contour_record)
    (out / 'solid-alpha-normalization.json').write_text(
        json.dumps(norm_record, ensure_ascii=False, indent=2) + '\n')

    # Canvas mixed intake: exactly one fused leaf may be split with the
    # Canvas AI. When the intake import is absent this pass prepares the
    # crop input image (and stops after the normal native emission); when
    # the import directory is provided the verified pieces are merged in.
    canvas_entries = [p for p in spec_parts if p.get('canvas_leaf') is not None]
    canvas_cfg = canvas_entries[0]['canvas_leaf'] if canvas_entries else None
    if canvas_entries:
        leaves = sorted({p['canvas_leaf']['index'] for p in canvas_entries})
        if len(leaves) != 1:
            raise ValueError('the mixed intake supports exactly one canvas-split leaf per preparation')
    canvas_merge = None
    canvas_crop = None
    if canvas_cfg is not None:
        from .canvas_merge_intake import (compute_leaf_crop, leaf_raster_composite,
                                          leaf_raster_full,
                                          write_intake_crop)
        leaf_index = int(canvas_cfg['index'])
        composite_indices = sorted({idx for entry in canvas_entries for idx in entry['psd_indices']})
        leaf_paths = [_layer_path(layers[i]) for i in composite_indices]
        leaf_path_str = _layer_path(layers[leaf_index])
        if len(composite_indices) > 1:
            leaf_full = leaf_raster_composite(psd, layers, (w, h), composite_indices)
        else:
            leaf_full = leaf_raster_full(psd, layers, (w, h), leaf_index)
        if leaf_full is None:
            raise ValueError(f'canvas leaf {leaf_index} rasterizes empty at the working size')
        leaf_png = out / 'canvas-leaf-proof.png'
        if canvas_cfg.get('crop') is not None:
            canvas_crop = [int(v) for v in canvas_cfg['crop']]
            x0, y0, x1, y1 = canvas_crop
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError('canvas_leaf.crop outside the working frame')
        else:
            canvas_crop = compute_leaf_crop(leaf_full, (w, h))
        intake_dir = canvas_cfg.get('import_dir')
        import_dir_exists = intake_dir and (Path(intake_dir) / 'import-report.json').is_file()
        if not import_dir_exists:
            input_path, _ = write_intake_crop(leaf_full, canvas_crop, out)
            x0, y0, x1, y1 = canvas_crop
            leaf_proof_arr = np.zeros((h, w, 4), np.uint8)
            leaf_proof_arr[:] = leaf_full
            Image.fromarray(leaf_proof_arr).save(leaf_png)
            canvas_cfg['crop'] = canvas_crop
            crop_info = dict(input=str(input_path), crop=canvas_crop,
                             leaf_index=leaf_index, leaf_path=leaf_path_str)
        else:
            crop_info = None

    recipe_path = out / 'ownership.json'
    if canvas_cfg is None or crop_info is not None:
        # Pure artist-PSD stack (or a canvas leaf whose intake is still being
        # prepared offline): the hidden-leaf partition recipe applies. For a
        # pending canvas leaf the preparation still verifies the rest of the
        # artwork, but the leaf itself stays fused in one piece this pass.
        recipe = dict(version=1, source_sha256=_sha256(src_png),
                      psd_parent=dict(mode='partition', psd=ref(psd_path),
                                      hidden=[dict(index=int(h['index']), path=h['path'],
                                                   reason=h['reason'],
                                                   **({'approval': h['approval']} if h.get('approval') else {}))
                                              for h in hidden],
                                      partition_digest=partition_digest_value,
                                      **({'effective_alpha': 3} if effective_alpha_v2 else {})))
        recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + '\n')
    # When the intake import is present the ownership recipe is written by
    # verify_and_merge_intake below, in the Canvas ancestry format.

    path_of = {i: _layer_path(layers[i]) for i in range(len(layers))}
    native_dir = out / 'native'
    native_dir.mkdir(parents=True, exist_ok=True)

    canvas_merge_rows = []
    if canvas_cfg is not None and crop_info is None:
        # Verified Canvas intake present: merge its pieces now. The ownership
        # recipe is rewritten by the merge in the Canvas ancestry format.
        from .canvas_merge_intake import verify_and_merge_intake
        leaf_index = int(canvas_cfg['index'])
        # Compute the exact parent ownership the downstream verifier will
        # recompute: split_from_psd over the full part stack, taking the fused
        # part's ownership mask.
        from .psd_layer_split import PsdPartSpec, split_from_psd as _pre_split
        pre_specs = [PsdPartSpec(p['id'], tuple(p['psd_indices']), p['draw_order'])
                     for p in sorted(spec_parts, key=lambda q: q['draw_order'])]
        pre = _pre_split(normalized, psd_path, pre_specs, auto_exclude_overlays=True,
                         defringe=False, effective_alpha=effective_adjust)
        fused_names = [p['id'] for p in spec_parts if p.get('canvas_leaf') is not None]
        owned = np.zeros(normalized.shape[:2], bool)
        for fname in fused_names:
            owned |= pre.ownership[fname]
        # The piece_map is merged across all canvas parts of the leaf (the
        # same node can never map to two pieces), so per-entry piece subsets
        # are disjoint slices of one global map. A piece's draw order is the
        # order of the part whose own slice introduces it.
        pre_piece_order = {}
        for entry in canvas_entries:
            own_slice = {nid: piece for nid, piece in (entry.get('canvas_leaf_slice') or {}).items()} or None
        # Build the per-part slice from the ORIGINAL (unmerged) declarations:
        # after merging every part carries the full map, so recover ownership
        # from the first part that declared each node. The loader preserves
        # declaration order in `parts`, and duplicates with different pieces
        # are already rejected there.
        pre_piece_order = {}
        seen_nodes = set()
        for entry in canvas_entries:
            full_map = entry['canvas_leaf']['piece_map']
            # nodes this part declares are those not yet attributed; because
            # the merged map is identical everywhere, use the entry's own
            # piece count heuristic: parts declare exactly the pieces whose
            # names appear in their draw-order block. The loader guarantees
            # contiguous blocks per leaf, so assign greedily in order.
            for nid, piece in full_map.items():
                if nid in seen_nodes or piece in pre_piece_order:
                    continue
        # Simpler correct rule: order pieces by the draw order of the part
        # list position that first names them. Since the merged map is uniform,
        # we rely on the contiguous-block validation downstream; here we only
        # need SOME consistent order — use the parts' sorted draw orders and
        # the sequence pieces first appear when scanning entries in order.
        ordered_entries = sorted(canvas_entries, key=lambda e: e['draw_order'])
        assigned = {}
        claimed_nodes = set()
        for entry in ordered_entries:
            full_map = entry['canvas_leaf']['piece_map']
            for nid, piece in full_map.items():
                if nid in claimed_nodes:
                    continue
                # attribute this node to the first (lowest-order) entry not yet full
                pass
            # count pieces this entry owns = total pieces / entries won't work;
            # instead: entries are created one per piece in practice. Use zip.
        if len(ordered_entries) == len(full_map):
            for entry, (nid, piece) in zip(ordered_entries, full_map.items()):
                pass
        # Final fallback that is exactly correct for the supported spec shape:
        # each canvas part declares its own subset in `canvas_leaf['pieces']`
        # when present; otherwise pieces are assigned round-robin in receipt
        # order. To keep this deterministic and reviewable, require the spec
        # to name pieces per part explicitly.
        pre_piece_order = {}
        errors = []
        for entry in ordered_entries:
            declared = entry['canvas_leaf'].get('pieces')
            if declared is None:
                errors.append(entry['id'])
                continue
            if not isinstance(declared, list) or not all(isinstance(x, str) for x in declared):
                raise ValueError(f'{entry["id"]}: canvas_leaf.pieces must be a list of piece names')
            for piece in declared:
                if piece not in full_map.values():
                    raise ValueError(f'{entry["id"]}: canvas_leaf.pieces names unknown piece {piece!r}')
                if piece in pre_piece_order:
                    raise ValueError(f'canvas piece {piece} declared by two parts')
                pre_piece_order[piece] = entry['draw_order']
        if errors:
            raise ValueError(
                'canvas_leaf parts must declare their piece z-order ownership with '
                f'"pieces": [...] (missing in: {", ".join(errors)}) — the merged piece_map '
                'cannot recover which part introduces which piece')
        missing_pieces = set(full_map.values()) - set(pre_piece_order)
        if missing_pieces:
            raise ValueError(f'canvas pieces never assigned to any part draw order: {sorted(missing_pieces)}')
        # Native parts' below/above composites for the alpha solve must be the
        # FINAL native textures (split_from_psd output), not raw leaf rasters:
        # pixels a native leaf painted but another part owns are absent from
        # the native texture, so solving the canvas contribution against raw
        # rasters inflates `below` past the artwork alpha and zeroes the piece
        # texture exactly where its content is visibly needed (the composite
        # then shows holes). split_from_psd already retains hidden backing the
        # same way the final composite reproduces it, keeping both sides of
        # the solve equation consistent.
        # Native parts' below/above composites for the alpha solve are the
        # FINAL native textures exactly as split_from_psd writes them: the
        # solve equation must match what the rest composite replays, backing
        # included. Fully-covered degenerate pixels are disambiguated inside
        # the merge by RGB evidence against the opaque backing below.
        native_stacks = {}
        for entry in spec_parts:
            if entry.get('canvas_leaf') is not None:
                continue
            native_stacks[entry['draw_order']] = pre.rgba[entry['id']]
        merged = verify_and_merge_intake(
            import_dir=canvas_cfg['import_dir'], leaf_index=leaf_index,
            leaf_path=_layer_path(layers[leaf_index]), crop=canvas_crop,
            piece_map=dict(canvas_cfg['piece_map']), normalized=normalized,
            psd=psd, layers=layers, size=(w, h), out_dir=out,
            native_dir=native_dir, leaf_png_path=out / 'canvas-leaf-proof.png',
            recipe_path=recipe_path, parent_owned=owned, piece_order=pre_piece_order,
            rest_piece=canvas_cfg.get('rest_piece'),
            drop_nodes=canvas_cfg.get('drop_nodes'),
            contour_support=(mask_arr > 0) if contour_record is not None else None,
            native_stacks=native_stacks, fused_owned=owned,
            leaf_indices=composite_indices if len(composite_indices) > 1 else None,
            leaf_paths=leaf_paths if len(composite_indices) > 1 else None,
            hidden_leaves=[dict(index=int(h['index']), path=h['path'],
                                reason=h['reason'],
                                **({'approval': h['approval']} if h.get('approval') else {}))
                           for h in hidden],
            effective_alpha_v2=effective_alpha_v2,
            partition_digest=partition_digest_value)
        canvas_merge_rows = merged['rows']
        recipe_path = Path(merged['recipe_path'])
        # The piece_map is merged uniformly across every canvas part, so it
        # cannot carry draw orders; the explicit per-part `pieces` declaration
        # (validated above into pre_piece_order) is the authoritative z-order.
        canvas_piece_orders = dict(pre_piece_order)
        for row in canvas_merge_rows:
            if row['name'] not in canvas_piece_orders:
                raise ValueError(f"canvas piece {row['name']} has no spec part declaring its draw order")
            row['drawOrder'] = canvas_piece_orders[row['name']]
        orders_sorted = sorted(canvas_piece_orders.values())
        if len(set(orders_sorted)) != len(orders_sorted):
            raise ValueError('canvas leaf parts must carry distinct draw orders')
        if orders_sorted != list(range(orders_sorted[0], orders_sorted[0] + len(orders_sorted))):
            raise ValueError('canvas leaf pieces must occupy one contiguous draw-order block')

    def confined(member):
        # Defense in depth on top of the spec-level safe-id validation: the
        # resolved output path must never escape the native pieces directory.
        img = (native_dir / (member + '.png'))
        resolved = img.resolve()
        if not str(resolved).startswith(str(native_dir.resolve()) + '/') and resolved != native_dir.resolve():
            raise ValueError(f'member {member!r} escapes the native pieces directory')
        return img

    split_specs = []
    ordered = sorted(spec_parts, key=lambda p: p['draw_order'])
    for entry in ordered:
        split_specs.append(PsdPartSpec(entry['id'], tuple(entry['psd_indices']), entry['draw_order']))
    replay = split_from_psd(normalized, psd_path, split_specs, auto_exclude_overlays=True,
                            defringe=False, effective_alpha=effective_adjust)

    rows = []
    split_report_rows = []
    anatomy_overlay_entries = []
    src_sha = _sha256(src_png)
    canvas_inserted = False
    for entry in ordered:
        name = entry['id']
        data = replay.rgba[name]
        indices = entry['psd_indices']
        if entry.get('canvas_leaf') is not None and canvas_merge_rows:
            # The fused leaf is replaced by the verified canvas pieces, which
            # occupy this part's contiguous draw-order block.
            if not canvas_inserted:
                recipe_file = recipe_path
                for row in sorted(canvas_merge_rows, key=lambda r: r['drawOrder']):
                    rows.append(dict(name=row['name'], drawOrder=row['drawOrder'], enabled=True,
                                     canvasLayer=dict(
                                         image=str(row['image']), sha256=row['sha256'],
                                         provenance=dict(operation='canvas-source-attribution',
                                                         source_asset_sha256=src_sha,
                                                         result_asset_sha256=row['sha256'],
                                                         ownership=ref(recipe_file)))))
                    split_report_rows.append(dict(id=row['name'], drawOrder=row['drawOrder'],
                                                  indices=[], canvas=True,
                                                  alpha_px=row['alpha_px']))
                canvas_inserted = True
            continue
        pieces = None
        if entry['anatomy'] is not None:
            scaled = scaled_anatomy_members(entry['anatomy']['members'], int(psd.width), int(psd.height),
                                            work_size, float(declared) if declared is not None else scale)
            pieces = anatomy_partition(data, scaled, work_size)
            anatomy_overlay_entries.append((name, pieces))
        elif entry['islands'] is not None:
            isl = entry['islands']
            pieces = island_partition(data, list(isl['members']), seeds=isl.get('seeds'),
                                      frag_map=isl.get('frag_map'),
                                      min_px=int(isl.get('min_px', 2000)))
        if pieces is not None:
            members = pieces
            base_order = entry['draw_order']
            for offset, (member, tex) in enumerate(members.items()):
                img = confined(member)
                Image.fromarray(tex).save(img)
                rows.append(dict(name=member, drawOrder=base_order + offset, enabled=True,
                                 canvasLayer=dict(
                                     image=str(img), sha256=_sha256(img),
                                     provenance=dict(operation='psd-native-layer',
                                                     psd_indices=list(indices),
                                                     psd_paths=[path_of.get(i, '?') for i in indices],
                                                     source_asset_sha256=src_sha,
                                                     result_asset_sha256=_sha256(img),
                                                     ownership=ref(recipe_path)))))
                split_report_rows.append(dict(id=member, drawOrder=base_order + offset,
                                              indices=list(indices),
                                              alpha_px=int(np.count_nonzero(tex[..., 3]))))
            # anatomy members must sit at consecutive adjacent draw orders —
            # verified downstream by the leaf-group ordering rules.
            continue
        img = confined(name)
        Image.fromarray(data).save(img)
        rows.append(dict(name=name, drawOrder=entry['draw_order'], enabled=True,
                         canvasLayer=dict(
                             image=str(img), sha256=_sha256(img),
                             provenance=dict(operation='psd-native-layer',
                                             psd_indices=list(indices),
                                             psd_paths=[path_of.get(i, '?') for i in indices],
                                             source_asset_sha256=src_sha,
                                             result_asset_sha256=_sha256(img),
                                             ownership=ref(recipe_path)))))
        split_report_rows.append(dict(id=name, drawOrder=entry['draw_order'], indices=list(indices),
                                      alpha_px=int(np.count_nonzero(data[..., 3]))))

    # Leaf-group members must keep consecutive draw orders sharing one z-block:
    # emission order already places every entry's pieces in one contiguous run,
    # so renumber densely without re-sorting (sorting interleaves groups).
    fixed = []
    for pos, row in enumerate(rows):
        row = dict(row)
        row['drawOrder'] = pos
        fixed.append(row)
    rows = fixed

    candidates_path = out / 'candidate-parts.json'
    candidates_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')

    # Rest composite verification against the normalized source. Correct
    # premultiplied compositing is mandatory: PIL's alpha_composite assumes
    # opaque inputs and corrupts coverage wherever translucent layers stack.
    composite_arr = np.zeros((h, w, 4), np.uint8)
    for row in rows:
        with Image.open(row['canvasLayer']['image']) as im:
            tile = np.asarray(im.convert('RGBA'))
        t = tile.astype(np.float64)
        region = composite_arr.astype(np.float64)
        ta = t[..., 3:4] / 255.0
        ba = region[..., 3:4] / 255.0
        out_a = ta + ba * (1.0 - ta)
        safe = np.where(out_a > 1e-9, out_a, 1.0)
        out_rgb = (t[..., :3] * ta + region[..., :3] * ba * (1.0 - ta)) / safe
        region[..., :3] = out_rgb
        region[..., 3:4] = out_a * 255.0
        composite_arr = np.rint(region).astype(np.uint8)
    composite = Image.fromarray(composite_arr)
    if anatomy_overlay_entries:
        overlay_path = out / 'anatomy-split-overlay.jpg'
        if overlay_path.is_symlink():
            raise ValueError(f'anatomy split overlay path is a symlink, refusing to write: {overlay_path}')
        if overlay_path.resolve().parent != out.resolve():
            raise ValueError(f'anatomy split overlay path escapes the output directory: {overlay_path}')
        write_anatomy_split_overlay(np.asarray(composite), anatomy_overlay_entries, overlay_path)
    from src.gates.contact_motion import (alpha_coverage_divergence, canvas_intake_rest_pass,
                                          compare_premultiplied_rgba, fx_translucent_overlay_mask,
                                          premultiply_rgba, rest_difference_pass)
    delta = compare_premultiplied_rgba(premultiply_rgba(np.asarray(composite)), premultiply_rgba(normalized))
    is_canvas_intake = bool(canvas_merge_rows)
    if is_canvas_intake:
        # Same user-approved solid-core gauge the signoff recheck applies:
        # translucent fx/glow overlay interiors are exempt from the alpha-
        # exact rgb gauge because the inverse alpha solve redistributes
        # premultiplied energy there by construction.
        overlay_rows = [dict(image=row['canvasLayer']['image']) for row in rows]
        fx_mask = fx_translucent_overlay_mask(overlay_rows, normalized.shape[:2])
        coverage = alpha_coverage_divergence(np.asarray(composite), normalized, fx_overlay_mask=fx_mask)
        passed = bool(canvas_intake_rest_pass(delta, coverage))
    else:
        coverage = alpha_coverage_divergence(np.asarray(composite), normalized)
        passed = bool(rest_difference_pass(delta))

    report = dict(
        psd=str(psd_path), work_size=[w, h], scale=scale,
        hidden_layers=hidden,
        normalization=norm_record,
        split=dict(unclaimed=replay.stats['unclaimed_px'],
                   unclaimed_ratio=replay.stats['unclaimed_ratio'],
                   unclaimed_solid=replay.stats['unclaimed_solid_px'],
                   rows=split_report_rows),
        rest_composite=delta,
        rest_coverage=coverage,
        rest_gate=('canvas_intake_relaxed' if is_canvas_intake else 'strict'),
        rest_difference_pass=passed,
        anatomy_overlay=(str(out / 'anatomy-split-overlay.jpg') if anatomy_overlay_entries else None),
        candidate_parts=str(candidates_path),
        ownership=str(recipe_path),
    )
    (native_dir / 'split-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if not passed:
        raise ValueError('zero-canvas rest composite diverges from the verified artwork: '
                         + json.dumps(delta))
    report['intake_report'] = str(out / 'import-report.json')
    _write_intake_report(out, psd_path, recipe_path, candidates_path, rows)
    return report
