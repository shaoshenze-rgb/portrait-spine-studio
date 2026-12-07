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
                     anatomy=row.get('anatomy'), islands=row.get('islands'))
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
        parts.append(entry)
    orders = [p['draw_order'] for p in parts]
    if len(set(orders)) != len(orders):
        raise ValueError('duplicate draw_order in spec parts')
    seen = set()
    for entry in parts:
        overlap = seen.intersection(entry['psd_indices'])
        if overlap:
            raise ValueError(f'psd leaf indices {sorted(overlap)} claimed by multiple parts')
        seen.update(entry['psd_indices'])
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


def detect_hidden_layers(psd, layers, exclude_ids=(), extra_hide=()):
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
                        scale=None):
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
    hidden = detect_hidden_layers(psd, layers, extra_hide=extra_hide)
    hidden_indices = [h['index'] for h in hidden]

    foreground = composite_foreground(psd, hidden_indices)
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
    norm_record = write_normalization(foreground, normalized, _sha256(src_png), norm_png)
    (out / 'solid-alpha-normalization.json').write_text(
        json.dumps(norm_record, ensure_ascii=False, indent=2) + '\n')

    recipe = dict(version=1, source_sha256=_sha256(src_png),
                  psd_parent=dict(mode='partition', psd=ref(psd_path),
                                  hidden=[dict(index=int(h['index']), path=h['path'],
                                               reason=h['reason']) for h in hidden]))
    recipe_path = out / 'ownership.json'
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + '\n')

    path_of = {i: _layer_path(layers[i]) for i in range(len(layers))}
    native_dir = out / 'native'
    native_dir.mkdir(parents=True, exist_ok=True)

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
                            defringe=False)

    rows = []
    split_report_rows = []
    anatomy_overlay_entries = []
    src_sha = _sha256(src_png)
    for entry in ordered:
        name = entry['id']
        data = replay.rgba[name]
        indices = entry['psd_indices']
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

    # Rest composite verification against the normalized source.
    composite = Image.new('RGBA', (w, h))
    for row in rows:
        with Image.open(row['canvasLayer']['image']) as im:
            composite.alpha_composite(im.convert('RGBA'))
    if anatomy_overlay_entries:
        overlay_path = out / 'anatomy-split-overlay.jpg'
        if overlay_path.is_symlink():
            raise ValueError(f'anatomy split overlay path is a symlink, refusing to write: {overlay_path}')
        if overlay_path.resolve().parent != out.resolve():
            raise ValueError(f'anatomy split overlay path escapes the output directory: {overlay_path}')
        write_anatomy_split_overlay(np.asarray(composite), anatomy_overlay_entries, overlay_path)
    from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
    delta = compare_premultiplied_rgba(premultiply_rgba(np.asarray(composite)), premultiply_rgba(normalized))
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
        rest_difference_pass=passed,
        anatomy_overlay=(str(out / 'anatomy-split-overlay.jpg') if anatomy_overlay_entries else None),
        candidate_parts=str(candidates_path),
        ownership=str(recipe_path),
    )
    (native_dir / 'split-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if not passed:
        raise ValueError('zero-canvas rest composite diverges from the verified artwork: '
                         + json.dumps(delta))
    return report
