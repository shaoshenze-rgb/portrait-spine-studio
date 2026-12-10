"""Local, source-constrained cleanup of already aligned Canvas layers."""
from __future__ import annotations
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from src.gates.review_binding import read_evidence_rgba, resolve_evidence_path
from .split_parts import _components
from .local_body_split import separated_soft_islands


def dilate(mask, radius=1):
    try:
        import cv2
        k = int(radius) * 2 + 1
        return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    except Exception:
        return np.asarray(Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.MaxFilter(radius*2+1))) > 0


def defringe_rgba(rgba, *, max_radius=None):
    """Decontaminate white or desaturated mid-gray halo on semi-transparent edges.

    Scales search radius with resolution (3px at <=1600px up to 10px at 4K),
    preserves opaque pixels (alpha >= 245), preserves alpha smoothness, and
    leaves saturated glowing VFX edges untouched.
    """
    layer = np.asarray(rgba, dtype=np.uint8).copy()
    if layer.ndim != 3 or layer.shape[2] != 4 or not layer.size:
        return layer, 0
    h, w = layer.shape[:2]
    alpha = layer[..., 3]
    solid = alpha >= 245
    semi = (alpha > 3) & (alpha < 245)
    if not solid.any() or not semi.any():
        return layer, 0

    steps = (
        max(3, min(10, int(round(3.0 * max(h, w) / 1600.0))))
        if max_radius is None
        else max(1, int(max_radius))
    )

    # Restrict work to the tight ROI around semi-transparent pixels for 4K speed
    ys, xs = np.nonzero(semi)
    margin = steps + 2
    y0, y1 = max(0, int(ys.min()) - margin), min(h, int(ys.max()) + margin + 1)
    x0, x1 = max(0, int(xs.min()) - margin), min(w, int(xs.max()) + margin + 1)

    sub_rgb = layer[y0:y1, x0:x1, :3].astype(np.float32)
    sub_solid = solid[y0:y1, x0:x1]
    sub_semi = semi[y0:y1, x0:x1]
    if not sub_solid.any():
        return layer, 0

    colors = None
    reachable = None
    try:
        import cv2

        dist, labels = cv2.distanceTransformWithLabels(
            (~sub_solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        s_rows, s_cols = np.nonzero(sub_solid)
        sr = s_rows[labels - 1]
        sc = s_cols[labels - 1]
        colors = sub_rgb[sr, sc]
        reachable = dist <= float(steps) + 0.5
    except Exception:
        known = sub_solid.copy()
        colors = sub_rgb.copy()
        sh, sw = sub_solid.shape
        for _ in range(steps):
            sums = np.zeros_like(colors)
            counts = np.zeros((sh, sw), np.float32)
            pad = np.pad(known, 1)
            cp = np.pad(colors, ((1, 1), (1, 1), (0, 0)))
            for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
                k = pad[dy : dy + sh, dx : dx + sw]
                sums += cp[dy : dy + sh, dx : dx + sw] * k[..., None]
                counts += k
            take_step = (~known) & (counts > 0)
            if not take_step.any():
                break
            colors[take_step] = sums[take_step] / counts[take_step, None]
            known |= take_step
        reachable = known

    edge = sub_semi & reachable
    if not edge.any():
        return layer, 0

    px_rgb = sub_rgb
    px_max = px_rgb.max(axis=2)
    px_min = px_rgb.min(axis=2)
    px_chroma = px_max - px_min
    px_sat = px_chroma / np.maximum(px_max, 1.0)
    px_lum = 0.299 * px_rgb[..., 0] + 0.587 * px_rgb[..., 1] + 0.114 * px_rgb[..., 2]

    in_max = colors.max(axis=2)
    in_min = colors.min(axis=2)
    in_sat = (in_max - in_min) / np.maximum(in_max, 1.0)
    in_lum = 0.299 * colors[..., 0] + 0.587 * colors[..., 1] + 0.114 * colors[..., 2]

    # 1) White/bright backdrop spill (preserving saturated glowing VFX edges)
    white_halo = ((px_rgb - colors).mean(axis=2) > 12.0) & (px_sat <= in_sat + 0.08)
    # 2) Desaturated neutral mid-gray backdrop spill on colored/dark armor & cloth
    gray_halo = (
        (in_sat >= 0.18)
        & (px_sat <= in_sat - 0.14)
        & ((px_lum - in_lum) > 12.0)
        & (px_chroma <= 28.0)
    )
    take = edge & (white_halo | gray_halo)
    count = int(take.sum())
    if count:
        layer[y0:y1, x0:x1, :3][take] = np.rint(colors[take]).clip(0, 255).astype(np.uint8)
    return layer, count


def clean_layer(layer_rgba, original_rgba, *, effect_mode='keep', preserve_source_pixels=False,
                occluded=None):
    if effect_mode not in ('keep', 'omit', 'original_extract'):
        raise ValueError('effect_mode must be keep/omit/original_extract')
    layer = np.asarray(layer_rgba, dtype=np.uint8).copy()
    if layer.shape != original_rgba.shape: raise ValueError('Layer and source sizes must match')
    source_support = original_rgba[..., 3] > 0
    fg = source_support if preserve_source_pixels else dilate(original_rgba[...,3] > 8)
    occupied = layer[...,3] > 0
    outside = occupied & ~fg
    stats = {'removed_outside_pixels':int(outside.sum()),
             'outside_ratio_before':float(outside.sum()/max(1,occupied.sum())), 'outside_ratio_after':0.,
             'effect_mode':effect_mode}
    layer[~fg] = 0
    if preserve_source_pixels:
        safe = ~fg if occluded is None else (~fg | occluded)
        faint = (layer[..., 3] > 0) & (layer[..., 3] <= 3)
        layer[faint & safe] = 0
        corrected, _ = defringe_rgba(layer)
        fringe = np.any(corrected[..., :3] != layer[..., :3], axis=2)
        layer[fringe & safe] = corrected[fringe & safe]
        # A visible edge whose RGB matches the source can be intentional.
        differs_from_source = np.any(layer[..., :3] != original_rgba[..., :3], axis=2)
        stats['visible_residue_pixels'] = int(((fringe | faint) & ~safe & differs_from_source).sum())
        stats['defringed_pixels'] = int((fringe & safe).sum())
        stats['removed_hidden_faint_pixels'] = int((faint & safe).sum())
        return layer, stats
    layer[layer[...,3] <= 3] = 0
    layer, defringed_px = defringe_rgba(layer)
    stats['defringed_pixels'] = int(defringed_px)
    if effect_mode == 'original_extract':
        rgb=original_rgba[...,:3].astype(float)
        warm=(rgb[...,0]>150)&(rgb[...,0]>rgb[...,1]*1.15)&(rgb[...,1]>rgb[...,2]*1.1)
        take=(layer[...,3]>0)&warm
        layer[:]=0;layer[take]=original_rgba[take]
    # omit retains geometry/material for the rig but disables its drawing slot.
    return layer, stats


def check_missing_original_regions(original_rgba, composite_rgba, min_area=400):
    missing=(original_rgba[...,3]>=180)&(composite_rgba[...,3]<40)
    labels=_components(np.pad(missing,1))[1:-1,1:-1];counts=np.bincount(labels.ravel())
    regions=[]
    for label in np.flatnonzero(counts >= min_area):
        if label==0:continue
        ys,xs=np.nonzero(labels==label)
        regions.append({'area_px':int(counts[label]),'bbox':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]})
    return sorted(regions,key=lambda r:r['area_px'],reverse=True)



def _downsample_rgba(rgba, max_edge=1024):
    h, w = rgba.shape[:2]
    if max(h, w) <= max_edge:
        return rgba
    scale = max_edge / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    try:
        import cv2
        return cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)
    except Exception:
        return np.asarray(Image.fromarray(rgba).resize((nw, nh), Image.Resampling.BILINEAR))


def _max_connected_area(mask, open_px=0):
    u8 = mask.astype(np.uint8)
    if not u8.any():
        return 0
    try:
        import cv2
        if open_px > 0:
            k = np.ones((open_px * 2 + 1, open_px * 2 + 1), np.uint8)
            u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, k)
            if not u8.any():
                return 0
        n, _, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
    except Exception:
        labels = _components(np.pad(u8 > 0, 1))[1:-1, 1:-1]
        counts = np.bincount(labels.ravel())
        return int(counts[1:].max()) if len(counts) > 1 else 0


def check_original_fidelity(original_rgba, composite_rgba, layers=None):
    """Measure visible RGB fidelity of assembled layers against original portrait."""
    orig = _downsample_rgba(original_rgba)
    comp = _downsample_rgba(composite_rgba)
    both = (orig[..., 3] >= 180) & (comp[..., 3] >= 180)
    compared = int(both.sum())
    if compared == 0:
        return {'rgb_mae': 0.0, 'high_diff_ratio': 0.0, 'min_layer_rgb_mae': 0.0,
                'min_layer_high_diff_ratio': 0.0, 'max_drift_patch_ratio': 0.0,
                'compared_pixels': 0, 'drifted': False}
    orig_rgb = orig[..., :3].astype(np.int16)
    comp_diff = np.abs(comp[..., :3].astype(np.int16) - orig_rgb).mean(axis=2)
    comp_vals = comp_diff[both]
    rgb_mae = float(comp_vals.mean())
    high_ratio = float((comp_vals > 40.0).mean())

    min_mae, min_high = rgb_mae, high_ratio
    best_map = np.where(both, comp_diff, np.inf)
    if layers:
        best = np.full(both.shape, np.inf, dtype=np.float32)
        for layer in layers:
            if not layer.get('enabled', True) or layer.get('effect_mode') == 'omit':
                continue
            la = _downsample_rgba(layer['rgba'])
            solid = both & (la[..., 3] >= 160)
            if solid.any():
                d = np.abs(la[..., :3].astype(np.int16) - orig_rgb).mean(axis=2)
                best = np.minimum(best, np.where(solid, d, np.inf))
        cov = both & np.isfinite(best)
        if cov.any():
            bvals = best[cov]
            min_mae = float(bvals.mean())
            min_high = float((bvals > 40.0).mean())
            best_map = best

    drift_mask = both & np.isfinite(best_map) & (best_map > 45.0)
    max_patch = float(_max_connected_area(drift_mask, open_px=1) / max(1, compared))
    drifted = compared >= 200 and (min_mae > 18.0 or min_high > 0.10 or max_patch > 0.03)
    return {
        'rgb_mae': round(rgb_mae, 2),
        'high_diff_ratio': round(high_ratio, 4),
        'min_layer_rgb_mae': round(min_mae, 2),
        'min_layer_high_diff_ratio': round(min_high, 4),
        'max_drift_patch_ratio': round(max_patch, 4),
        'compared_pixels': compared,
        'drifted': bool(drifted),
    }


def _check_duplicate_silhouettes(layers, original_rgba):
    orig = _downsample_rgba(original_rgba)
    orig_fg = orig[..., 3] >= 180
    fg_area = int(orig_fg.sum())
    min_area = max(250, int(0.005 * max(1, fg_area)))
    entries = []
    for layer in sorted(layers, key=lambda item: item['draw_order']):
        if not layer.get('enabled', True) or layer.get('effect_mode') == 'omit':
            continue
        if layer.get('role') == 'effect_group':
            continue
        la = _downsample_rgba(layer['rgba'])
        mask = la[..., 3] >= 160
        if fg_area > 0:
            mask = mask & orig_fg
        if int(mask.sum()) >= min_area:
            entries.append((layer['id'], mask, la[..., :3].astype(np.int16)))
    warnings = []
    for i in range(len(entries)):
        id_a, m_a, rgb_a = entries[i]
        for j in range(i + 1, len(entries)):
            id_b, m_b, rgb_b = entries[j]
            inter_mask = m_a & m_b
            inter = int(inter_mask.sum())
            if not inter:
                continue
            iou = float(inter / max(1, int((m_a | m_b).sum())))
            if iou >= 0.72:
                odiff = np.abs(rgb_a - rgb_b).mean(axis=2)[inter_mask]
                overlap_mae = float(odiff.mean())
                same_ratio = float((odiff <= 20.0).mean())
                if iou >= 0.88 or overlap_mae <= 22.0 or same_ratio >= 0.65:
                    warnings.append({
                        'code': 'duplicate_layer_silhouette',
                        'layers': [id_a, id_b],
                        'iou': round(iou, 3),
                        'overlap_rgb_mae': round(overlap_mae, 1),
                        'suggestion': '两层轮廓高度重叠且像素雷同（重影/重复整图），禁止采用，须剔除重影或回 Canvas 重拆',
                    })
    return warnings


def inspect_local_layer_warnings(layers, original_rgba):
    """Check actual textures, not an upstream splitter's self-reported warnings."""
    warnings = []
    siblings = {}
    for layer in sorted(layers, key=lambda item: item['draw_order']):
        if not layer.get('enabled', True) or layer.get('effect_mode') == 'omit':
            continue
        opaque = layer['rgba'][..., 3] >= 120
        if layer.get('kind') == 'soft' and layer.get('role') != 'effect_group':
            islands = separated_soft_islands(opaque)
            if islands:
                warnings.append({'code': 'separated_soft_islands', 'layer': layer['id'],
                                 'islands': islands, 'suggestion': 'split by depth or into independent left/right pieces'})
        provenance = layer.get('provenance') or {}
        derivation = provenance.get('local_derivation')
        if not isinstance(derivation, dict):
            continue
        parent = derivation.get('parent_aligned_sha256') or derivation.get('source_sha256') or provenance.get('source_asset_sha256') or provenance.get('result_asset_sha256')
        if not parent:
            continue
        family = siblings.setdefault(parent, [])
        valid = opaque & (original_rgba[..., 3] >= 180)
        rgb = layer['rgba'][..., :3]
        from_source = np.max(np.abs(rgb.astype(np.int16) - original_rgba[..., :3]), axis=2) <= 3
        for lower, lower_opaque, lower_from_source in family:
            overlap = valid & lower_opaque
            area = int(overlap.sum())
            if area <= 250:
                continue
            shared = overlap & from_source & lower_from_source
            left = lower['rgba'][..., :3][shared].astype(np.int16)
            right = rgb[shared]
            duplicate = int((np.max(np.abs(left - right), axis=1) <= 2).sum())
            ratio = duplicate / area
            if duplicate > 250 and ratio > .60:
                warnings.append({'code': 'local_layer_pixel_bleed', 'layers': [lower['id'], layer['id']],
                                 'duplicate_pixels': duplicate, 'overlap_pixels': area,
                                 'duplicate_ratio': ratio, 'suggestion': 'replace copied colors with lower-layer underlap'})
        family.append((layer, opaque, from_source))
    warnings.extend(_check_duplicate_silhouettes(layers, original_rgba))
    return warnings


def cleanup_layers(layers, original_rgba, *, preserve_source_pixels=False, verified_psd_layer_ids=None):
    """Layers have id, rgba, role, draw_order, enabled and effect_mode."""
    verified_psd_layer_ids = set(verified_psd_layer_ids or ())
    result = {}
    metrics = {}
    warnings = inspect_local_layer_warnings(layers, original_rgba)
    opaque_front = np.zeros(original_rgba.shape[:2], dtype=bool)
    order = sorted(range(len(layers)), key=lambda i: layers[i]['draw_order'], reverse=True)
    for index in order:
        layer = layers[index]
        enabled = layer.get('enabled', True) and layer.get('effect_mode', 'keep') != 'omit'
        clean, stats = clean_layer(
            layer['rgba'], original_rgba, effect_mode=layer.get('effect_mode', 'keep'),
            preserve_source_pixels=preserve_source_pixels, occluded=opaque_front if enabled else None,
        )
        if preserve_source_pixels and enabled:
            opaque_front |= clean[..., 3] == 255
            if stats['visible_residue_pixels']:
                warnings.append({'code': 'visible_layer_residue', 'layer': layer['id'],
                                 'pixels': stats['visible_residue_pixels'],
                                 'suggestion': 'review the layer against the source before removing visible fringe'})
        lower=np.zeros(original_rgba.shape[:2],bool)
        for other in layers:
            if other.get('role')!='effect_group' and other['draw_order']<layer['draw_order'] and other.get('enabled',True):
                lower |= other['rgba'][...,3]>=120
        cover=(layer['rgba'][...,3]>=120)&lower
        stats['solid_overlap_ratio']=float(cover.sum()/max(1,(layer['rgba'][...,3]>=120).sum()))
        muddy_overlap = stats['solid_overlap_ratio']>.25 and layer['id'] not in verified_psd_layer_ids
        if layer.get('role')=='effect_group' and (stats['outside_ratio_before']>.10 or muddy_overlap):
            warnings.append({'code':'MUDDY_EFFECT_LAYER_DETECTED','layer':layer['id'],
                             'suggestion':'omit or original_extract'})
        result[index] = {**layer, 'rgba': clean, 'enabled': enabled}
        metrics[layer['id']] = stats
    result = [result[index] for index in range(len(layers))]
    canvas=Image.new('RGBA',(original_rgba.shape[1],original_rgba.shape[0]))
    for layer in sorted(result,key=lambda v:v['draw_order']):
        if layer['enabled']:canvas.alpha_composite(Image.fromarray(layer['rgba']))
    composite=np.asarray(canvas)
    regions=check_missing_original_regions(original_rgba,composite)
    return result,{'layers':metrics,'warnings':warnings,'missing_original_regions':regions},composite


def repair_small_layer_holes(layers, original):
    """Fill visible pinholes with original pixels; record larger holes for localized repair."""
    import cv2

    visible_alpha = np.zeros(original.shape[:2], dtype=bool)
    for layer in layers:
        if layer['enabled']:
            visible_alpha |= layer['rgba'][..., 3] > 0
    source_opaque = original[..., 3] >= 180
    small_area = max(9, round(original.shape[0] * original.shape[1] * 0.00001))
    candidates = {}
    claims = np.zeros(original.shape[:2], dtype=np.uint8)
    for layer in layers:
        if not layer['enabled'] or layer['role'] in ('effect_group', 'ground'):
            continue
        holes = (layer['rgba'][..., 3] < 40).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        outside = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
        local = []
        for index in range(1, count):
            if index in outside:
                continue
            x, y, width, height, area = map(int, stats[index])
            window = np.s_[y:y+height, x:x+width]
            domain = (labels[window] == index) & source_opaque[window] & ~visible_alpha[window]
            if domain.any():
                local.append((window, domain, area, [x, y, x+width, y+height]))
                claims[window] += domain
        candidates[layer['id']] = local
    repairs = []
    for layer in layers:
        for window, domain, area, box in candidates.get(layer['id'], []):
            can_fill = area <= small_area and np.all(claims[window][domain] == 1)
            if can_fill:
                layer['rgba'][window][domain] = original[window][domain]
            repairs.append({'layer': layer['id'], 'bbox': box, 'pixels': int(domain.sum()),
                            'action': 'original_pixels' if can_fill else 'canvas_patch_review'})
    return repairs


def apply_object_masks(layers, masks, *, evidence_root):
    """Apply disjoint object ownership masks supplied by visual analysis."""
    by_id = {layer['id']: layer for layer in layers}
    if not isinstance(masks, dict) or set(masks) - by_id.keys():
        raise ValueError('Unknown object mask layer')
    groups = {}
    digests = {name: hashlib.sha256(layer['rgba']).hexdigest() for name, layer in by_id.items()}
    for name, declaration in masks.items():
        layer = by_id[name]
        height, width = layer['rgba'].shape[:2]
        _, digest, mask_rgba = read_evidence_rgba(declaration['image'], declaration['sha256'],
                                                   (width, height), root=evidence_root)
        mask = mask_rgba[..., 0] >= 128
        raw = layer['rgba']
        if not np.any(mask & (raw[..., 3] > 0)):
            raise ValueError('Object mask has no pixels: ' + name)
        groups.setdefault(digests[name], []).append((layer, mask, digest))
    corrections = []
    for raw_digest, group in groups.items():
        occupied = group[0][0]['rgba'][..., 3] > 0
        combined = np.zeros(occupied.shape, dtype=bool)
        for _, mask, _ in group:
            if np.any(combined & mask & occupied):
                raise ValueError('Object masks overlap on source layer pixels')
            combined |= mask
        if np.any(occupied & ~combined):
            raise ValueError('Object masks leave source layer pixels unassigned')
        duplicate_names = {name for name, digest in digests.items() if digest == raw_digest}
        if duplicate_names != {layer['id'] for layer, _, _ in group}:
            raise ValueError('All copies of a mixed layer require object masks')
        for layer, mask, digest in group:
            layer['rgba'][~mask] = 0
            corrections.append({'layer': layer['id'], 'mask_sha256': digest})
    return corrections


def merge_adjacent_fragments(layers, *, limit):
    """Move small detached pieces only when exactly one other object borders the island."""
    import cv2

    enabled = [layer for layer in layers if layer['enabled']]
    surfaces = [layer for layer in enabled if layer['role'] not in ('effect_group', 'ground')]
    islands = []
    for source in surfaces:
        support = (source['rgba'][..., 3] > 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
        if count <= 2:
            continue
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        for index in range(1, count):
            x, y, width, height, area = map(int, stats[index])
            if index == main or area > limit:
                continue
            ys = slice(max(0, y-1), y+height+1)
            xs = slice(max(0, x-1), x+width+1)
            window = (ys, xs)
            island = labels[window] == index
            border = dilate(island, 1) & ~island
            targets = []
            for target in surfaces:
                coverage = target['rgba'][window][..., 3] > 0
                if target is not source and (coverage & border).sum() >= 2 and not (coverage & island).any():
                    targets.append(target)
            if len(targets) == 1:
                islands.append((source, targets[0], window, island, area))
    merged = []
    for source, target, window, island, area in islands:
        if any((other['rgba'][window][..., 3][island] > 0).any() for other in enabled if other is not source):
            continue
        target['rgba'][window][island] = source['rgba'][window][island]
        source['rgba'][window][island] = 0
        merged.append({'from': source['id'], 'to': target['id'], 'pixels': area})
    return merged


def _body_envelope(mask):
    """Conservative interior envelope; omit exclusions apply only outside it."""
    points=[]
    for y in np.flatnonzero(mask.any(axis=1)):
        xs=np.flatnonzero(mask[y]);points.extend([(int(xs[0]),int(y)),(int(xs[-1]),int(y))])
    points=sorted(set(points))
    if len(points)<3:return mask.copy()
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    lower=[];upper=[]
    for point in points:
        while len(lower)>1 and cross(lower[-2],lower[-1],point)<=0:lower.pop()
        lower.append(point)
    for point in reversed(points):
        while len(upper)>1 and cross(upper[-2],upper[-1],point)<=0:upper.pop()
        upper.append(point)
    canvas=Image.new('L',(mask.shape[1],mask.shape[0]));ImageDraw.Draw(canvas).polygon(lower[:-1]+upper[:-1],fill=255)
    return np.asarray(canvas)>0


def recover_missing_body_from_original(layers, original_rgba, *, ignore_mask=None, min_area=200):
    """Copy missing ORIGINAL material into the best adjacent enabled body layer.

    This restores coverage, not semantic or dynamic approval. Every recovered
    component records its chosen parent layer for the subsequent visual review.
    Omitted effect-only outskirts stay absent; ambiguous interior overlap is
    kept eligible so an opaque effect cannot hide a missing elbow from recovery.
    """
    result=[{**layer,'rgba':np.asarray(layer['rgba']).copy()} for layer in layers]
    shape=original_rgba.shape[:2]
    def composite():
        canvas=Image.new('RGBA',(shape[1],shape[0]))
        for layer in sorted(result,key=lambda item:item['draw_order']):
            if layer.get('enabled',True) and layer.get('effect_mode','keep')!='omit':
                canvas.alpha_composite(Image.fromarray(layer['rgba']))
        return np.asarray(canvas)
    legal=[layer for layer in result if layer.get('enabled',True)
           and layer.get('effect_mode','keep')!='omit'
           and layer.get('role') not in ('effect_group','weapon','prop','pet','background')
           and (layer['rgba'][...,3]>8).any()]
    supports={layer['id']:layer['rgba'][...,3]>8 for layer in legal}
    body=np.zeros(shape,bool)
    for mask in supports.values():body |= mask
    omitted=np.zeros(shape,bool)
    omitted_rgb_samples=[]
    for layer in result:
        if layer.get('role')=='effect_group' and (layer.get('effect_mode')=='omit' or not layer.get('enabled',True)):
            om=layer['rgba'][...,3]>8
            omitted |= om
            omitted_rgb_samples.append((om, layer['rgba'][...,:3]))
    outer_ignored=omitted & ~dilate(_body_envelope(body),2)
    ignored=outer_ignored.copy()
    if ignore_mask is not None:
        supplied=np.asarray(ignore_mask,dtype=bool)
        if supplied.shape!=shape:raise ValueError('ignore_mask must match the original canvas')
        ignored |= supplied
    before=composite();raw_missing=(original_rgba[...,3]>=180)&(before[...,3]<40)
    # Generic omitted-effect chromatic cleanup: learn the omitted effect's hue
    # direction from its outer (non-body) pixels so interior dangling wisps and
    # effect tendrils inside the body's convex hull are cleanly excluded without
    # dropping neutral/body limbs (e.g. a missing elbow under an opaque effect).
    effect_pixel_mask=np.zeros(shape,bool)
    if omitted.any():
        orig_rgb=original_rgba[...,:3].astype(np.float32)
        cmax=orig_rgb.max(axis=2);cmin=orig_rgb.min(axis=2)
        sat=(cmax-cmin)/np.maximum(cmax,1.0)
        sample_mask=outer_ignored & (original_rgba[...,3]>=120) & (sat>0.40)
        if int(sample_mask.sum())<30:
            # Fallback: sample chromatic pixels directly from the omitted layer itself.
            for om, lrgb in omitted_rgb_samples:
                lr=lrgb.astype(np.float32); lm=lr.max(axis=2); ln=lr.min(axis=2)
                ls=(lm-ln)/np.maximum(lm,1.0)
                sample_mask |= om & (ls>0.40)
        if int(sample_mask.sum())>=16:
            pts=orig_rgb[sample_mask] if (outer_ignored & (original_rgba[...,3]>=120) & (sat>0.40)).sum()>=30 else np.concatenate(
                [lrgb.astype(np.float32)[om & ((lrgb.max(axis=2)-lrgb.min(axis=2))/np.maximum(lrgb.max(axis=2),1.0)>0.40)] for om, lrgb in omitted_rgb_samples], axis=0)
            norm_pts=pts/np.maximum(np.linalg.norm(pts,axis=1,keepdims=True),1.0)
            mean_dir=norm_pts.mean(axis=0); nrm=float(np.linalg.norm(mean_dir))
            if nrm>1e-6:
                mean_dir=mean_dir/nrm
                orig_dir=orig_rgb/np.maximum(np.linalg.norm(orig_rgb,axis=2,keepdims=True),1.0)
                cos_sim=np.tensordot(orig_dir,mean_dir,axes=([2],[0]))
                effect_pixel_mask=omitted & (sat>0.42) & (cos_sim>=0.94)
                # Drop whole raw_missing components that are dominated by omitted effect
                # (including their bright hot cores), and trim clinging wisps on mixed limbs.
                pre_missing=raw_missing & ~ignored
                pre_labels=_components(np.pad(pre_missing,1))[1:-1,1:-1]
                pre_counts=np.bincount(pre_labels.ravel())
                for pl in np.flatnonzero(pre_counts>=20):
                    if pl==0:continue
                    comp=pre_labels==pl
                    in_om=float((comp & omitted).sum())/float(pre_counts[pl])
                    eff_r=float((comp & effect_pixel_mask).sum())/float(pre_counts[pl])
                    if in_om>=0.85 and eff_r>=0.50:
                        ignored |= comp
                # Also strip clinging fiery/glowing wisps (plus 1px halo) inside omitted area
                ignored |= dilate(effect_pixel_mask, 1) & omitted
    missing=raw_missing & ~ignored
    labels=_components(np.pad(missing,1))[1:-1,1:-1];counts=np.bincount(labels.ravel())
    recovered=[];unresolved=[]
    centers={name:np.array(np.nonzero(mask)).mean(axis=1) for name,mask in supports.items()}
    priority={'torso':0,'body':0,'upper_arm':1,'forearm':1,'arm':1,'leg':1,'upper_leg':1,'lower_leg':1,'hand':2,'cloth':3}
    for label in np.flatnonzero(counts>=min_area):
        if label==0:continue
        region=labels==label;ys,xs=np.nonzero(region);center=np.array([ys.mean(),xs.mean()])
        record={'area_px':int(counts[label]),'bbox':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]}
        if not legal:
            unresolved.append({**record,'reason':'no_enabled_body_layer'});continue
        boundary=dilate(region,1)&~region
        contacts={layer['id']:int((boundary&supports[layer['id']]).sum()) for layer in legal}
        layer=min(legal,key=lambda item:(-contacts[item['id']],
                  float(np.linalg.norm(centers[item['id']]-center)),priority.get(item.get('role'),4)))
        # Two-pixel feathered ORIGINAL underlap, never paint transparent source
        # holes or intentionally ignored effects. Existing opaque material stays.
        ring1=dilate(region,1)&~region;ring2=dilate(region,2)&~(region|ring1)
        support=(region|ring1|ring2)&(original_rgba[...,3]>8)&~ignored
        patch=np.zeros_like(original_rgba);patch[support]=original_rgba[support]
        patch[...,3][ring1]=np.rint(patch[...,3][ring1]*(2.0/3.0)).astype('uint8')
        patch[...,3][ring2]=np.rint(patch[...,3][ring2]/3).astype('uint8')
        base=Image.fromarray(patch);base.alpha_composite(Image.fromarray(layer['rgba']))
        layer['rgba']=np.asarray(base).copy();layer['rgba'][region]=original_rgba[region]
        recovered.append({**record,'target_layer':layer['id'],'target_role':layer.get('role'),
                          'boundary_contact_pixels':contacts[layer['id']],
                          'selection':'longest_boundary' if contacts[layer['id']] else 'nearest_center',
                          'overlap_feather_px':2,'material_source':'original_rgba'})
    after=composite();body_reference=original_rgba.copy();body_reference[ignored]=0
    report={'recovered_regions':recovered,'recovered_region_count':len(recovered),
            'recovered_pixel_count':sum(r['area_px'] for r in recovered),
            'ignored_omitted_effect_pixels':int((raw_missing&ignored).sum()),
            'unresolved_recovery_regions':unresolved,
            'missing_original_regions':check_missing_original_regions(body_reference,after),
            'missing_original_regions_raw':check_missing_original_regions(original_rgba,after),
            'recovery_review':'pending_semantics_and_full_loop', '_ignore_mask':ignored}
    return result,report,after


def read_canvas_source(parts, root, *, raw=False):
    path = resolve_evidence_path(parts['originalSource'], root=root)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != parts['originalSourceSHA256']:
        raise ValueError('Original source changed after materialization')
    with Image.open(io.BytesIO(data)) as image:
        if image.size != tuple(parts['canvas']):
            raise ValueError('Original source size mismatch')
        original = np.array(image.convert('RGBA'))
    if not raw and 'solidAlphaNormalization' in parts:
        from .solid_alpha import verify_solid_alpha
        return verify_solid_alpha(original, parts['originalSourceSHA256'],
                                  parts['solidAlphaNormalization'], root=root)
    return original


def _read_cleanup_layer(part, size, root):
    entry = part['canvasLayer']
    _, _, rgba = read_evidence_rgba(entry['image'], entry['sha256'], size, root=root)
    return {'id': part['name'], 'rgba': rgba, 'kind': part['kind'], 'provenance': entry['provenance'],
            'draw_order': part['drawOrder'], 'enabled': part.get('enabled', True)}




def assess_canvas_readiness(selection_receipt, read_receipt=None, library_diagnostics=None):
    """Zero-cost pre-flight check verifying Mivo Canvas is BOTH open AND readable before paid calls.

    Distinguishes 5 actionable states so open-but-unreadable panels never waste credits or deadlock:
    - 'panel_unavailable': PANEL_CLOSED / PANEL_NOT_READY / KEY_REQUIRED / MIVO_AUTH_INVALID
    - 'auth_blocked_stop': panel is open, but handshake reports unauthorized / authorizedReadonly=False
    - 'await_mount_continue': read_images returned available, waiting for host read-root mount (1-click continue)
    - 'stale_node_retry_fresh': panel is open AND authorizedReadonly=True, only probed old node is unavailable
    - 'ready': panel is open AND readable (safe to call canvas_split_layers / canvas_edit_image)
    """
    sel = selection_receipt or {}
    if not sel.get('ok', False):
        code = str(sel.get('errorCode') or 'PANEL_UNAVAILABLE')
        return {
            'status': 'panel_unavailable',
            'callable': False,
            'error_code': code,
            'action': '面板未打开或未就绪，勿盲目重试收费任务；按失败码提示用户打开/连接画布。',
        }

    diag = library_diagnostics
    if diag is None and isinstance(read_receipt, dict):
        res = read_receipt.get('result') if isinstance(read_receipt.get('result'), dict) else read_receipt
        if isinstance(res, dict):
            diag = res.get('libraryDiagnostics')

    attempts = ((diag or {}).get('handshake') or {}).get('attempts') or []
    auth_ok = any(a.get('authorizedReadonly') is True for a in attempts if isinstance(a, dict))
    auth_denied = bool(attempts) and not auth_ok and any(
        str(a.get('outcome') or '').lower() == 'unauthorized' or a.get('authorizedReadonly') is False
        for a in attempts if isinstance(a, dict)
    )
    if auth_denied:
        return {
            'status': 'auth_blocked_stop',
            'callable': False,
            'error_code': 'CANVAS_LIBRARY_UNAUTHORIZED',
            'task_correlation': (diag or {}).get('taskCorrelation'),
            'action': (
                '画布面板虽已打开，但当前会话只读作品库未授权（authorizedReadonly=false）。'
                '先零扣费停止：请在本机目标窗口直接发消息确认授权，或由用户明确批准防卡死降级逃生阀。'
            ),
        }

    rr = (read_receipt or {}).get('result') if isinstance(read_receipt, dict) else None
    if rr is None and isinstance(read_receipt, dict):
        rr = read_receipt
    media_states = (rr or {}).get('mediaStates') if isinstance(rr, dict) else None
    if isinstance(media_states, dict) and media_states:
        states = [v.get('state') for v in media_states.values() if isinstance(v, dict)]
        has_avail = any(s == 'available' for s in states)
        all_unavail = bool(states) and all(s in ('unavailable', 'unauth_cache') for s in states)
        if has_avail:
            if (read_receipt or {}).get('host_library_root_mounted') is False:
                return {
                    'status': 'await_mount_continue',
                    'callable': False,
                    'error_code': 'LIBRARY_MOUNT_PENDING',
                    'action': '新会话首轮已返回 available，等待只读目录挂载：保留节点，输出一键「继续」按钮进第 2 轮即可打通。',
                }
            return {
                'status': 'ready',
                'callable': True,
                'error_code': None,
                'action': '画布已打开且原件实读通过，可直接调用 canvas_split_layers / canvas_edit_image。',
            }
        if all_unavail:
            if auth_ok:
                return {
                    'status': 'stale_node_retry_fresh',
                    'callable': True,
                    'error_code': 'STALE_CANVAS_NODE',
                    'action': '画布与只读库已通，仅旧节点资产失效：丢弃旧 nodeId，直接用当前原图重新上板拆补。',
                }
            return {
                'status': 'auth_blocked_stop',
                'callable': False,
                'error_code': 'CANVAS_READ_UNAVAILABLE',
                'action': (
                    '画布面板已开但 read_images 返回 unavailable：零扣费暂停收费拆层，'
                    '先调 libraryDiagnostics 核验 authorizedReadonly，或请在本机窗口完成一次读库授权。'
                ),
            }

    if auth_ok:
        return {
            'status': 'ready',
            'callable': True,
            'error_code': None,
            'action': '画布已打开且只读作品库已授权（authorizedReadonly=true），可直接调用 Canvas。',
        }
    return {
        'status': 'ready',
        'callable': True,
        'error_code': None,
        'action': '画布面板已打开（未提供节点预检样本），首次读回原件时须校验 available 与本地可读性。',
    }


def _is_sha256_hex(value):
    return isinstance(value, str) and bool(re.fullmatch(r'[0-9a-f]{64}', value))


def check_per_character_override_policy(record):
    """Enforce governance: per-character point-to-point overrides require explicit human approval."""
    if not isinstance(record, dict):
        return {'passed': True, 'has_override': False}
    override = record.get('per_character_override')
    if override is None:
        override = record.get('custom_override')
    if not override:
        return {'passed': True, 'has_override': False}
    if isinstance(override, dict):
        approved = override.get('approved_by_user') is True
        note = override.get('approval_note')
        has_note = isinstance(note, str) and len(note.strip()) >= 4
        if approved and has_note:
            return {
                'passed': True,
                'has_override': True,
                'approved_by_user': True,
                'approval_note': note.strip(),
            }
    return {
        'passed': False,
        'has_override': True,
        'approved_by_user': False,
        'code': 'unapproved_per_character_override',
        'suggestion': (
            '严禁未经用户审核同意擅自做单张角色点对点特调：通用流程无法过门时必须先挂起汇报卡点，'
            '仅在用户明确批准并记录 per_character_override.approved_by_user=true 与 approval_note 后方可执行。'
        ),
    }


class InvalidMaterialSourceError(ValueError):
    pass


def read_preview_material(parts_dir, *, evidence_root):
    from .canvas_layer_parts import read_material_crop_mask, validate_material_layout

    try:
        manifest = resolve_evidence_path(Path(parts_dir) / 'parts.json', root=evidence_root)
        parts = json.loads(manifest.read_bytes())
        if (not isinstance(parts, dict) or parts.get('materialMode') != 'canvas_layers'
                or not _is_sha256_hex(parts.get('originalSourceSHA256'))
                or not _is_sha256_hex(parts.get('sourceSHA256'))
                or not isinstance(parts.get('canvas'), list) or len(parts['canvas']) != 2
                or any(type(value) is not int or value < 1 for value in parts['canvas'])
                or parts['canvas'][0] * parts['canvas'][1] > 64_000_000
                or not isinstance(parts.get('parts'), list) or not parts['parts']):
            raise ValueError('invalid material manifest')
        for part in parts['parts']:
            if (not isinstance(part, dict) or not isinstance(part.get('canvasLayer'), dict)
                    or any(not isinstance(part.get(key), str) or not part[key] for key in ('name', 'moduleId', 'kind', 'image'))
                    or 'parent' not in part or type(part.get('enabled', True)) is not bool
                    or not _is_sha256_hex(part.get('imageSHA256'))
                    or not isinstance(part.get('bbox'), list) or len(part['bbox']) != 4
                    or any(type(value) is not int for value in part['bbox'])
                    or not _is_sha256_hex(part['canvasLayer'].get('sha256'))
                    or not isinstance(part['canvasLayer'].get('provenance'), dict)):
                raise ValueError('invalid material part')
        validate_material_layout(((part['name'], part['moduleId'], part.get('drawOrder'), part['kind'],
                                   part['parent'], part.get('pivot')) for part in parts['parts']), parts['canvas'])
        original = read_canvas_source(parts, evidence_root)
        read_evidence_rgba(parts.get('source'), parts['sourceSHA256'], parts['canvas'], root=evidence_root)
        for part in parts['parts']:
            layer = part['canvasLayer']
            _, _, rgba = read_evidence_rgba(layer.get('image'), layer['sha256'], parts['canvas'], root=evidence_root)
            read_material_crop_mask(part, rgba, parts_dir=manifest.parent)
        return parts, original
    except (ValueError, OSError, TypeError, KeyError, Image.DecompressionBombError) as exc:
        raise InvalidMaterialSourceError('分层来源清单无效，或原图、贴图摘要缺失。') from exc


def check_material_source_policy(parts_entries, source_sha256, *, original=None, visible_source=None,
                                 evidence_root=None, normalization=None):
    from .canvas_layer_parts import validate_material_provenance, verify_canvas_intake

    canvas_layers, psd_layers, sibling_transfer_layers, local_layers, invalid = [], [], [], [], []
    verified_psd_native_layers = []
    cache, evidence = {}, {}
    attributed, native = [], []
    for part in parts_entries if isinstance(parts_entries, list) else [None]:
        if not isinstance(part, dict):
            invalid.append('unknown')
            continue
        name = part.get('name') or part.get('id') or 'unknown'
        entry = part.get('canvasLayer') or part
        try:
            if not isinstance(entry, dict):
                raise ValueError('invalid material layer')
            provenance = entry.get('provenance')
            validate_material_provenance(provenance, source_sha256=source_sha256, result_sha256=entry.get('sha256'))
            operation = provenance['operation']
            if operation == 'canvas-source-attribution':
                attributed.append(part)
                continue
            if operation == 'psd-native-layer':
                native.append(part)
                continue
            if operation != 'local-direct-split':
                if original is None or evidence_root is None:
                    raise ValueError('Canvas intake evidence required')
                accepted_digests = verify_canvas_intake(provenance, source_sha256=source_sha256,
                    original=original, root=evidence_root, cache=cache, hashes=evidence)
                if entry.get('sha256') not in accepted_digests:
                    raise ValueError('Canvas layer digest not accepted by intake')
            if original is not None:
                read_evidence_rgba(entry.get('image'), entry.get('sha256'),
                                   (original.shape[1], original.shape[0]), root=evidence_root)
        except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError,
                Image.DecompressionBombError, np.linalg.LinAlgError):
            invalid.append(str(name))
            continue
        if operation != 'local-direct-split':
            canvas_layers.append(name)
            continue
        derivation = provenance['local_derivation']
        method = derivation.get('method')
        parent_sha = derivation.get('parent_aligned_sha256') or derivation.get('source_sha256')
        if method == 'psd_artist_layer_split':
            psd_layers.append(name)
        elif method == 'sibling_variant_transfer':
            donor_sha = derivation.get('donor_source_sha256')
            diff_ratio = derivation.get('diff_ratio')
            if (_is_sha256_hex(donor_sha) and donor_sha != parent_sha
                    and _is_sha256_hex(derivation.get('donor_manifest_sha256'))
                    and type(diff_ratio) in (int, float) and 0 <= diff_ratio <= .15):
                sibling_transfer_layers.append(name)
            else:
                invalid.append(str(name))
        else:
            local_layers.append(name)
    if attributed or native:
        from .canvas_ownership import verify_canvas_ownership

        try:
            pure_native = not attributed and len(native) == len(parts_entries) and len(native) > 0
            if (invalid or (not attributed and not pure_native)
                    or len(attributed) + len(native) != len(parts_entries)
                    or original is None or evidence_root is None):
                raise ValueError('Canvas attribution must verify the complete material')
            verify_canvas_ownership(attributed, source_sha256=source_sha256, original=original,
                                    visible_source=visible_source,
                                    root=evidence_root, cache=cache, hashes=evidence, native_entries=native,
                                    normalization=normalization)
        except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError,
                Image.DecompressionBombError, np.linalg.LinAlgError):
            invalid.extend(part['name'] for part in attributed + native)
        else:
            canvas_layers.extend(part['name'] for part in attributed)
            psd_layers.extend(part['name'] for part in native)
            # Names written only inside the verified else branch: a same-named forged
            # local-direct-split psd_artist_layer_split never proves PSD provenance,
            # and a failed replay strictly fails closed.
            verified_psd_native_layers.extend(part['name'] for part in native)
    return {'passed': not invalid, 'local_layers': local_layers, 'invalid_layers': invalid,
            'canvas_layers': canvas_layers, 'psd_layers': psd_layers, 'sibling_transfer_layers': sibling_transfer_layers,
            'verified_psd_native_layers': verified_psd_native_layers, 'canvas_intake_evidence': evidence}


def _checked_material_source(parts, original, root):
    raw = read_canvas_source(parts, root, raw=True) if 'solidAlphaNormalization' in parts else original
    policy = check_material_source_policy(parts['parts'], parts['originalSourceSHA256'],
                                         original=raw, visible_source=original, evidence_root=root,
                                         normalization=parts.get('solidAlphaNormalization'))
    if not policy['passed']:
        raise InvalidMaterialSourceError('分层来源或原图、贴图摘要不符：' + '、'.join(policy['invalid_layers']))
    return policy


def inspect_canvas_parts_warnings(parts_dir, *, evidence_root, plan=None):
    parts, original = read_preview_material(parts_dir, evidence_root=evidence_root)
    source_policy = _checked_material_source(parts, original, evidence_root)
    roles = {module['id']: module.get('role') for module in (plan or {}).get('modules', [])}
    layers = []
    for part in parts['parts']:
        layer = _read_cleanup_layer(part, parts['canvas'], evidence_root)
        if part.get('moduleId') in roles:
            layer['role'] = roles[part['moduleId']]
        layers.append(layer)
    warnings = inspect_local_layer_warnings(layers, original)
    canvas = Image.new('RGBA', tuple(parts['canvas']))
    for layer in sorted(layers, key=lambda item: item['draw_order']):
        if layer.get('enabled', True) and layer.get('effect_mode', 'keep') != 'omit':
            canvas.alpha_composite(Image.fromarray(layer['rgba']))
    fidelity = check_original_fidelity(original, np.asarray(canvas), layers=layers)
    if fidelity['drifted']:
        warnings.append({'code': 'canvas_original_rgb_drift', **fidelity,
                         'suggestion': '分层合成与原图外观偏差过大，核对原层与像素归属'})
    override_policy = check_per_character_override_policy(parts)
    if not override_policy['passed']:
        warnings.append(override_policy)
    return {
        'layers': {},
        'warnings': warnings,
        'original_fidelity': fidelity,
        'material_source_policy': source_policy,
        'per_character_override_policy': override_policy,
    }


def prepare_canvas_parts(parts_dir, plan, out_dir, *, evidence_root, cleanup=True, tweaks=None, recover_missing=True):
    """Re-materialize source layers; always start from base inputs, never compound edits."""
    from .canvas_layer_parts import materialize_canvas_layer_parts
    parts, original = read_preview_material(parts_dir, evidence_root=evidence_root)
    source_policy = _checked_material_source(parts, original, evidence_root)
    plan=copy.deepcopy(plan)
    tweaks=tweaks or {}; overrides=tweaks.get('layers',{}); scales=tweaks.get('modules',{})
    byid={m['id']:m for m in plan['modules']}
    for mid,changes in scales.items():
        if mid not in byid:raise ValueError('Unknown module '+mid)
        byid[mid]['motion_scale']=changes.get('motion_scale',byid[mid].get('motion_scale',1.))
    layers=[];entries={}
    for part in parts['parts']:
        name=part['name'];opt=overrides.get(name,{})
        layers.append({**_read_cleanup_layer(part,parts['canvas'],evidence_root),
                       'role':byid[part['moduleId']]['role'],'draw_order':opt.get('drawOrder',part['drawOrder']),
                       'enabled':opt.get('enabled',part.get('enabled',True)),
                       'effect_mode':opt.get('effect_mode',byid[part['moduleId']].get('effect_mode','keep'))})
        entries[name]=part
    if set(overrides)-set(entries):raise ValueError('Unknown layer')
    for m in plan['modules']:m.pop('effect_mode',None)
    general = plan.get('general_rig') is True
    masks = plan.pop('object_masks', {}) if general else {}
    if general and (source_policy['local_layers'] or source_policy['sibling_transfer_layers']):
        raise InvalidMaterialSourceError('通用拆绑只接受 PSD 原层或具有真实回执的画布图层。')
    corrections = apply_object_masks(layers, masks, evidence_root=evidence_root) if masks else []
    normalization = parts.get('solidAlphaNormalization')
    if general and normalization is None:
        from .solid_alpha import normalize_solid_interior_alpha
        raw_original = original
        original = normalize_solid_interior_alpha(raw_original)
        changed = original[..., 3] != raw_original[..., 3]
        if changed.any():
            # Promote matching source pixels only. Preserve alpha of overlapping or repainted material.
            active = [layer for layer in layers if layer['enabled'] and layer['effect_mode'] == 'keep']
            pixels = raw_original[changed]
            matches = [np.all(layer['rgba'][changed] == pixels, axis=1) for layer in active]
            if matches:
                unique = np.count_nonzero(matches, axis=0) == 1
                for layer, match in zip(active, matches):
                    alpha = layer['rgba'][..., 3]
                    alpha[changed] = np.where(unique & match, 255, alpha[changed])
    if cleanup:layers,report,composite=cleanup_layers(layers,original,preserve_source_pixels=general,
        verified_psd_layer_ids=set(source_policy.get('verified_psd_native_layers') or []))
    else:
        for layer in layers:layer['enabled'] &= layer['effect_mode']!='omit'
        report={'layers':{},'warnings':inspect_local_layer_warnings(layers,original)}
    recovery_ignore=np.zeros(original.shape[:2],bool)
    if cleanup and general:
        report['object_masks'] = corrections
        report['merged_fragments'] = merge_adjacent_fragments(
            layers, limit=max(4, round(np.count_nonzero(original[..., 3]) * .0001)))
        report['hole_repairs'] = repair_small_layer_holes(layers, original)
    elif cleanup and recover_missing:
        layers,recovery,composite=recover_missing_body_from_original(layers,original)
        recovery_ignore=recovery.pop('_ignore_mask');report.update(recovery)
    out=Path(out_dir).resolve();out.relative_to(Path(evidence_root).resolve());out.mkdir(parents=True,exist_ok=False)
    if general and normalization is None:
        from .solid_alpha import write_normalization
        normalization = write_normalization(raw_original, original, parts['originalSourceSHA256'],
                                            out/'normalized-source.png')
    assets=out/'layers';assets.mkdir();manifest={'version':1,'material_mode':'canvas_layers',
        'source_image':parts['originalSource'],'source_sha256':parts['originalSourceSHA256'],'image_size':parts['canvas'],'pieces':[]}
    if normalization is not None:
        manifest['solidAlphaNormalization'] = normalization
        report['solid_alpha_normalization'] = normalization
    for order,layer in enumerate(sorted(layers,key=lambda v:v['draw_order'])):
        part=entries[layer['id']];image=assets/(layer['id']+'.png');rgba=layer['rgba']
        # A fully removed background layer is disabled; its original support is
        # retained solely for stable bone planning, never drawn in the preview.
        if not rgba[...,3].any():
            layer['enabled']=False;rgba=_read_cleanup_layer(part,parts['canvas'],evidence_root)['rgba']
            report['warnings'].append({'code':'EMPTY_LAYER_DISABLED','layer':layer['id']})
        Image.fromarray(rgba).save(image)
        cleaned_sha=hashlib.sha256(image.read_bytes()).hexdigest()
        prov={**part['canvasLayer']['provenance'],'cleanup_source_image':part['canvasLayer']['image']}
        if prov.get('operation') in ('local-direct-split', 'canvas-source-attribution', 'psd-native-layer'):
            prov['cleanup_pre_result_sha256']=prov.get('result_asset_sha256')
            prov['result_asset_sha256']=cleaned_sha
        manifest['pieces'].append({'id':part['name'],'module_id':part['moduleId'],'kind':part['kind'],
            'label':part.get('label'),
            'parent':part['parent'],'pivot':part['pivot'],'draw_order':order,'enabled':layer['enabled'],
            'effect_mode':layer.get('effect_mode','keep'),
            'image':str(image),'sha256':cleaned_sha,
            'provenance':prov})
    result=materialize_canvas_layer_parts(manifest,out/'parts',evidence_root=evidence_root)
    composite=np.asarray(Image.open(result['source']).convert('RGBA'))
    reference=original.copy();reference[recovery_ignore]=0
    report['missing_original_regions']=check_missing_original_regions(reference,composite)
    fidelity=check_original_fidelity(reference,composite,layers=layers)
    report['original_fidelity']=fidelity
    if fidelity['drifted'] and not any(w.get('code')=='canvas_original_rgb_drift' for w in report.get('warnings',[])):
        report.setdefault('warnings',[]).append({'code':'canvas_original_rgb_drift',**fidelity,
            'suggestion':'分层合成与原图外观偏差过大，核对原层与像素归属'})
    report['material_source_policy'] = source_policy
    marked=Image.fromarray(composite);background=Image.new('RGBA',marked.size,(125,125,125,255));background.alpha_composite(marked)
    draw=ImageDraw.Draw(background)
    for r in report['missing_original_regions']:draw.rectangle(r['bbox'],outline='red',width=4)
    background.convert('RGB').save(out/'missing-original-regions.jpg')
    (out/'cleanup-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    return out/'parts',plan,report
