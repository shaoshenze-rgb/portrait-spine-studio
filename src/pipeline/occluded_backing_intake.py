"""Unified occluded-backing intake contract for both material chains.

A Canvas `canvas_edit_image` inpaint supplies backing paint for regions of a
rear part that are hidden at rest behind opaque front parts. The intake
guarantees, for BOTH the pure artist-PSD chain and the canvas-merge chain:

- visible artwork pixels are never rewritten (byte-exact outside the occluded
  mask, enforced by canvas_edit_patch.compose_canvas_edit_patch);
- backing pixels land only inside the verified occluded mask where the piece
  texture itself is transparent;
- registration is replayed and hashed at produce time through
  canvas_ownership.replay_occluded_backing, so a forged or shifted patch
  fails closed;
- provenance (model, scene, node ids, receipt digests) is recorded in
  candidate-parts.json, ownership.json and the run manifest.

Layout inside the run directory:

    occluded-backing/
      manifest.json            version=1 contract, one entry per piece
      <piece>/backing.png      patch pixels in the full artwork frame
      <piece>/mask.png         binary occluded domain (artwork frame)
      <piece>/receipt.json     hash chain for replay verification
      <piece>-check.jpg        visual before/after comparison
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .canvas_layer_parts import _sha

CONTRACT_VERSION = 1
MANIFEST_NAME = 'manifest.json'


def manifest_path(run_dir):
    return Path(run_dir) / 'occluded-backing' / MANIFEST_NAME


def load_manifest(run_dir):
    path = manifest_path(run_dir)
    if not path.exists():
        return {'version': CONTRACT_VERSION, 'entries': []}
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('version') != CONTRACT_VERSION or not isinstance(data.get('entries'), list):
        raise ValueError('Unsupported occluded-backing manifest')
    return data


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def _read_rgba(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGBA'), dtype=np.uint8).copy()


def _require_identity(value, kind):
    import re
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value or ''):
        raise ValueError('Invalid {} identifier: {!r}'.format(kind, value))
    return value


def backing_record(run_dir, piece):
    """Build the ownership.json occluded_backing record for one piece."""
    run = Path(run_dir).resolve()
    base = run / 'occluded-backing' / piece
    receipt = base / 'receipt.json'
    mask = base / 'mask.png'
    for path in (receipt, mask):
        if not path.is_file():
            raise ValueError('missing occluded-backing evidence: ' + str(path))
    return {
        'receipt': {'file': str(receipt), 'sha256': _sha(receipt)},
        'mask': {'file': str(mask), 'sha256': _sha(mask)},
        'registration': json.loads(receipt.read_text(encoding='utf-8'))['registration'],
    }


def ingest_occluded_backing(run_dir, piece, edit_image, occluded_mask_png, *,
                            crop_bbox, model=None, canvas_scene_id='',
                            input_node_id='', node_id='', task_id='', parents=(),
                            check_out=None, input_generation=None):
    """Verify a Canvas backing inpaint and merge it into the piece's intake texture.

    Fail-closed: any verification error raises before any file is rewritten.
    Returns the intake statistics dict.
    """
    run = Path(run_dir).resolve()
    piece = _require_identity(piece, 'piece')
    rows_path = run / 'candidate-parts.json'
    rows = json.loads(rows_path.read_text(encoding='utf-8'))
    row = next((r for r in rows if r['name'] == piece), None)
    if row is None:
        raise ValueError('unknown candidate piece: ' + piece)

    src_png = run / 'psd-foreground.png'
    original = _read_rgba(src_png)
    layer_ref = row['canvasLayer']['image']
    texture_path = Path(layer_ref) if Path(layer_ref).is_absolute() else (run / layer_ref)
    texture_path = texture_path.resolve()
    if _sha(texture_path) != row['canvasLayer']['sha256']:
        raise ValueError('piece texture digest mismatch before ingest: ' + piece)
    texture = _read_rgba(texture_path)
    if texture.shape != original.shape:
        raise ValueError('piece texture frame differs from the artwork')

    with Image.open(occluded_mask_png) as mask_im:
        mask_arr = np.asarray(mask_im.convert('L'), dtype=np.uint8)
    if mask_arr.shape != original.shape[:2]:
        raise ValueError('occluded mask must cover the full artwork frame')
    if not np.isin(mask_arr, (0, 255)).all():
        raise ValueError('occluded mask must be binary')
    occ = mask_arr == 255
    if not occ.any():
        raise ValueError('occluded mask is empty')

    # Rest-invisibility contract: backing may only live where the artwork is
    # already fully opaque AND another piece covers it with opaque paint. Any
    # other texel is at least partially visible at rest, so paint there would
    # alter the rest composite — the domain is clipped fail-closed instead.
    # Ingest/verify alignment (lead decision, strict contract): the cover must
    # reproduce exactly what canvas_ownership.verify counts as `front` —
    # fully opaque paint only (alpha == 255, never a >=200 approximation),
    # and for canvas-attributed rear pieces only canvas-attributed upper pieces
    # occlude: translucent psd-native fx layers (fx_sparks edges) never
    # participate in the front set of the ownership replay, so counting them
    # here would admit pixels verify then rejects as unoccluded.
    cover_check = np.zeros(original.shape[:2], dtype=bool)
    rear_is_canvas = ((row.get('canvasLayer') or {}).get('provenance') or {}).get(
        'operation') == 'canvas-source-attribution'
    for other in rows:
        if other is row or other['drawOrder'] <= row['drawOrder'] or not other.get('enabled', True):
            continue
        if rear_is_canvas:
            other_op = ((other.get('canvasLayer') or {}).get('provenance') or {}).get('operation')
            if other_op != 'canvas-source-attribution':
                continue
        ref = other['canvasLayer']['image']
        opath = Path(ref) if Path(ref).is_absolute() else (run / ref)
        upper = _read_rgba(opath.resolve())
        cover_check |= upper[..., 3] == 255
    rest_invisible = (original[..., 3] == 255) & cover_check
    occ = occ & rest_invisible
    if not occ.any():
        raise ValueError('no rest-invisible occluded domain for ' + piece)

    bbox = tuple(int(v) for v in crop_bbox)
    if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError('invalid crop bbox')

    # Canonical backing derivation — byte-identical to the ownership replay
    # (canvas_occluded_backing.replay_occluded_backing): register the edit onto
    # the crop, estimate alpha against an empty base inside the occluded domain,
    # keep only fully opaque patch texels. Anything the ingest merges MUST be
    # reproducible byte-for-byte at produce time, or the hash chain is hollow.
    from .canvas_edit_patch import estimate_edit_foreground_alpha, register_edit_to_source

    x, y, w, h = bbox
    roi = np.s_[y:y + h, x:x + w]
    before = original[roi].copy()
    edit_path = Path(str(edit_image))
    if edit_path.is_file():
        with Image.open(edit_path) as im:
            raw_edit = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    elif isinstance(edit_image, np.ndarray):
        arr = edit_image
        raw_edit = arr if arr.shape[2] == 4 else np.concatenate(
            [arr, np.full(arr.shape[:2] + (1,), 255, np.uint8)], axis=2)
    else:
        raise ValueError('edit image must be a readable file or an array')
    aligned, measured = register_edit_to_source(raw_edit, before)
    if aligned.shape[:2] != (h, w):
        raise ValueError('aligned backing frame differs from the crop')
    if measured.get('method') != 'sift_affine':
        raise ValueError('backing registration must resolve through sift_affine, got: '
                         + str(measured.get('method')))
    residual = float(measured.get('median_residual_px', 999.0))
    if abs(float(measured.get('rotation_degrees', 99))) > 3:
        raise ValueError('backing registration rotation exceeds tolerance')
    if not 0 <= residual <= 3.0:
        raise ValueError('backing registration residual {:.3f}px exceeds 3px'.format(residual))
    mask_roi = occ[roi]
    opacity, _alpha_meta = estimate_edit_foreground_alpha(
        aligned, np.zeros_like(before), before, mask_roi,
        source_has_native_alpha=measured.get('source_has_native_alpha', False))
    aligned = aligned.copy()
    aligned[~(mask_roi & (opacity == 255))] = 0
    canonical_patch = np.zeros_like(original)
    canonical_patch[roi] = aligned
    if input_generation is None:
        plan_meta_path = run / 'occluded-backing' / piece / 'plan' / 'meta.json'
        if plan_meta_path.is_file():
            try:
                plan_meta = json.loads(plan_meta_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                plan_meta = None
            if isinstance(plan_meta, dict) and plan_meta.get('input_mode') == 'solid_cutout':
                input_generation = {'mode': 'solid_cutout', 'hole_rgb': [255, 0, 255]}
    hole_rgb = None
    if isinstance(input_generation, dict) and input_generation.get('mode') == 'solid_cutout':
        hole_rgb = input_generation.get('hole_rgb') or [255, 0, 255]
    if hole_rgb is not None:
        hole = np.asarray(hole_rgb, dtype=np.int16)
        hole_hits = (canonical_patch[..., 3] > 0) & (
            np.abs(canonical_patch[..., :3].astype(np.int16) - hole).max(axis=2) <= 8)
        if int(hole_hits.sum()) > 8:
            raise ValueError('solid-cutout backing retains {} px of the chroma hole; '
                             'the edit failed to inpaint the backing domain'.format(int(hole_hits.sum())))
    stats = {'registration': measured, 'backing_diagnosis': 'canonical_replay_patch'}
    registration = measured
    patched = int((canonical_patch[..., 3] > 0).sum())
    if patched <= 0:
        raise ValueError('backing inpaint contributed no pixels inside the occluded mask')
    result = None

    # Hard contract: backing paint may only fill texels the piece texture left
    # fully transparent. Every other texel keeps the original bytes, so the
    # merged texture differs from the intake ONLY at backing pixels.
    fill_domain = occ & (texture[..., 3] == 0)
    merged = texture.copy()
    place = fill_domain & (canonical_patch[..., 3] != 0)
    merged[place] = canonical_patch[place]
    filled = place
    if not filled.any():
        raise ValueError('backing inpaint filled no transparent texels')
    # Rest-pose occlusion contract: every backing texel must be hidden behind
    # rest-opaque cover of pieces drawn ABOVE this one. Uncovered backing would
    # alter the rest composite — that is open-air extension, never occlusion
    # backing, and belongs to a different, unapproved workflow.
    uncovered = filled & ~rest_invisible
    if uncovered.any():
        raise ValueError('backing pixels outside the rest-invisible domain: '
                         '{} px — occluded backing may never change the rest image'
                         .format(int(uncovered.sum())))
    patched = int(filled.sum())

    # The backing patch in the full artwork frame is exactly what the merge added.
    patch = np.zeros_like(texture)
    patch[filled] = canonical_patch[filled]

    out_dir = run / 'occluded-backing' / piece
    out_dir.mkdir(parents=True, exist_ok=True)
    backing_png = out_dir / 'backing.png'
    mask_png = out_dir / 'mask.png'
    crop_copy = out_dir / 'crop.png'
    edit_copy = out_dir / 'edit-input.png'
    Image.fromarray(patch).save(backing_png)
    clipped_mask = np.where(occ, 255, 0).astype(np.uint8)
    Image.fromarray(clipped_mask).save(mask_png)

    # Preserve the exact evidence inputs for the replay chain.
    x, y, w, h = bbox
    crop_img = Image.fromarray(original[y:y + h, x:x + w])
    crop_img.save(crop_copy)
    edit_src = Path(edit_image)
    if edit_src.is_file():
        import shutil
        shutil.copyfile(edit_src, edit_copy)
    else:
        arr = np.asarray(edit_image)
        Image.fromarray(arr.astype(np.uint8)).save(edit_copy)

    receipt = {
        'version': 1,
        'operation': 'occluded-backing',
        'purpose': piece,
        'input_generation': input_generation,
        'canvas_scene': str(canvas_scene_id or 'occluded-backing'),
        'task_id': str(task_id or 'occluded-backing-intake'),
        'input_node_id': str(input_node_id or piece + '-crop'),
        'node_id': str(node_id or piece + '-backing'),
        'parents': [list(p) for p in parents],
        'crop_bbox': [x, y, w, h],
        'input': {'file': str(crop_copy), 'sha256': _sha(crop_copy)},
        'output': {'file': str(edit_copy), 'sha256': _sha(edit_copy)},
        'registration': {
            'method': 'sift_affine',
            'residual_px': round(residual, 3),
        },
    }
    if model:
        receipt['model'] = str(model)
    receipt_path = out_dir / 'receipt.json'
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')

    # Rewrite the intake texture with the merged backing, then update the
    # candidate row digests so bind/publish see the merged material.
    Image.fromarray(merged).save(texture_path)
    merged_sha = _sha(texture_path)
    row['canvasLayer']['sha256'] = merged_sha
    provenance = row['canvasLayer'].setdefault('provenance', {})
    if provenance.get('operation') in ('psd-native-layer', 'canvas-source-attribution',
                                       'local-direct-split'):
        provenance['result_asset_sha256'] = merged_sha
    provenance['occluded_backing'] = {
        'piece': piece,
        'model': model,
        'patched_px': patched,
        'registration_residual_px': round(residual, 3),
        'receipt_sha256': _sha(receipt_path),
        'backing_sha256': _sha(backing_png),
        'mask_sha256': _sha(mask_png),
    }
    _write_json(rows_path, rows)

    # Register the replay record into the canvas ownership recipe when present,
    # and rebind every candidate row digest that references the recipe.
    ownership_updated = False
    ownership_file = run / 'ownership.json'
    if not ownership_file.is_file():
        ownership_file = run / 'canvas-intake' / 'ownership.json'
    if ownership_file.is_file():
        recipe = json.loads(ownership_file.read_text(encoding='utf-8'))
        recipe.setdefault('occluded_backing', {})[piece] = backing_record(run, piece)
        _write_json(ownership_file, recipe)
        new_sha = _sha(ownership_file)
        for candidate in rows:
            owner = candidate['canvasLayer'].get('provenance', {}).get('ownership')
            if owner and owner.get('sha256') and Path(owner.get('file', '')).name == 'ownership.json':
                owner['sha256'] = new_sha
                ownership_updated = True
        if ownership_updated:
            _write_json(rows_path, rows)

    check_file = None
    if check_out:
        check_path = Path(check_out)
        check_path.parent.mkdir(parents=True, exist_ok=True)
        zoom = np.s_[max(0, y - 64):min(original.shape[0], y + h + 64),
                     max(0, x - 64):min(original.shape[1], x + w + 64)]
        before_rgb = np.where(texture[zoom][..., 3:4] > 0, texture[zoom][..., :3], 255)
        after_rgb = np.where(merged[zoom][..., 3:4] > 0, merged[zoom][..., :3], 255)
        panel = np.concatenate([before_rgb.astype(np.uint8), after_rgb.astype(np.uint8)], axis=1)
        Image.fromarray(panel).convert('RGB').save(check_path, quality=92)
        check_file = str(check_path)

    # Update the run manifest contract.
    manifest = load_manifest(run)
    entries = [entry for entry in manifest['entries'] if entry['piece'] != piece]
    entries.append({
        'piece': piece,
        'model': model,
        'canvas_scene_id': receipt['canvas_scene'],
        'input_node_id': receipt['input_node_id'],
        'node_id': receipt['node_id'],
        'task_id': receipt['task_id'],
        'crop_bbox': [x, y, w, h],
        'registration_residual_px': round(residual, 3),
        'patched_px': patched,
        'backing': {'file': str(backing_png), 'sha256': _sha(backing_png)},
        'mask': {'file': str(mask_png), 'sha256': _sha(mask_png)},
        'receipt': {'file': str(receipt_path), 'sha256': _sha(receipt_path)},
        'check_image': check_file,
        'ownership_registered': ownership_updated,
    })
    manifest['entries'] = entries
    _write_json(manifest_path(run), manifest)

    return {
        'piece': piece,
        'patched_px': patched,
        'registration': registration,
        'backing_diagnosis': 'canonical_replay_patch',
        'merged_texture_sha256': merged_sha,
        'check_image': check_file,
        'ownership_registered': ownership_updated,
    }


def compute_occluded_mask(run_dir, piece, width_px=64):
    """Mask = rest-opaque cover of every upper piece, dilated rear support reach.

    Only pixels hidden at rest can accept backing without changing the rest
    composite, so the domain is the intersection of the upper-layer opaque
    cover with the zone the rear part can slide into.
    """
    run = Path(run_dir).resolve()
    piece = _require_identity(piece, 'piece')
    rows = json.loads((run / 'candidate-parts.json').read_text(encoding='utf-8'))
    rear_row = next((r for r in rows if r['name'] == piece), None)
    if rear_row is None:
        raise ValueError('unknown candidate piece: ' + piece)
    src = _read_rgba(run / 'psd-foreground.png')
    frame = src.shape[:2]

    def texture(row):
        ref = row['canvasLayer']['image']
        path = Path(ref) if Path(ref).is_absolute() else (run / ref)
        return _read_rgba(path.resolve())

    rear_tex = texture(rear_row)
    rear_support = rear_tex[..., 3] > 0
    order = rear_row['drawOrder']
    cover = np.zeros(frame, dtype=bool)
    rear_is_canvas = ((rear_row.get('canvasLayer') or {}).get('provenance') or {}).get(
        'operation') == 'canvas-source-attribution'
    for row in rows:
        if row['drawOrder'] > order and row.get('enabled', True):
            if rear_is_canvas:
                # Verify-aligned cover: translucent psd-native fx never counts
                # as front occlusion for a canvas-attributed rear piece.
                op = ((row.get('canvasLayer') or {}).get('provenance') or {}).get('operation')
                if op != 'canvas-source-attribution':
                    continue
            tex = texture(row)
            cover |= tex[..., 3] == 255
    if not cover.any():
        raise ValueError('no upper opaque cover over ' + piece)
    width = max(8, int(width_px))
    reach = _dilate(rear_support, width)
    mask = cover & reach
    # Painter-blank clip: backing may only ever fill texels the painter's own
    # leaf left blank (alpha <= 15 dust threshold, same gauge ownership replay
    # enforces). Pixels the painter painted — even ones anatomical splitting
    # attributes to a sibling member — are never legitimate backing domain.
    painter = painter_blank(run, rear_row, frame)
    if painter is not None:
        mask = mask & painter
    mask = mask.astype(np.uint8) * 255
    if not mask.any():
        raise ValueError('occluded reach is empty for ' + piece)
    return mask, cover, rear_support


def painter_blank(run_dir, row, frame):
    """Boolean map of texels the painter left blank inside the piece's leaf
    (raw leaf alpha <= 15). Returns None when the leaf cannot be rasterized —
    the ownership replay then enforces the same gauge at verify time, so the
    contract never silently weakens."""
    provenance = (row.get('canvasLayer') or {}).get('provenance') or {}
    indices = provenance.get('psd_indices')
    if not indices:
        return None
    report_path = Path(run_dir) / 'native' / 'split-report.json'
    if not report_path.is_file():
        return None
    try:
        report = json.loads(report_path.read_text(encoding='utf-8'))
        psd_path = Path(report['psd'])
        if not psd_path.is_file():
            return None
        from psd_tools import PSDImage
        from .psd_layer_split import _is_adjustment_kind, _is_overlay_blend, _rasterize_psd_layer
        with psd_path.open('rb') as stream:
            psd = PSDImage.open(stream)
        layers = list(psd.descendants())
        size = (frame[1], frame[0])
        alpha = np.zeros(frame, np.uint8)
        found = False
        for index in indices:
            if not (0 <= index < len(layers)):
                continue
            raw_leaf = layers[index]
            blend = str(getattr(raw_leaf, 'blend_mode', '') or '')
            kind = str(getattr(raw_leaf, 'kind', '') or '')
            if _is_overlay_blend(blend) or _is_adjustment_kind(kind):
                continue
            leaf = _rasterize_psd_layer(raw_leaf, psd.size, size)
            if leaf is None:
                continue
            x, y, tile = leaf
            region = alpha[y:y + tile.shape[0], x:x + tile.shape[1]]
            if region.shape != tile.shape[:2]:
                continue
            np.maximum(region, tile[..., 3], out=region)
            found = True
        if not found:
            return None
        return alpha <= 15
    except (OSError, ValueError, KeyError, ImportError):
        return None


def _dilate(mask, radius):
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _write_solid_cutout_crop(original, mask, bbox, crop_path, *, hole_rgb=(255, 0, 255)):
    """Write the AI input crop with the backing domain replaced by one solid
    chroma hole. The surrounding artwork stays byte-identical for registration
    and style context; the occluding object's shape inside the fill domain is
    removed so the model cannot copy it into hidden backing."""
    x0, y0, width, height = [int(v) for v in bbox]
    crop = original[y0:y0 + height, x0:x0 + width].copy()
    hole = mask[y0:y0 + height, x0:x0 + width] > 0
    if not hole.any():
        raise ValueError('solid cutout crop has no backing-domain pixels')
    crop[..., :3] = np.where(hole[..., None], np.asarray(hole_rgb, dtype=np.uint8), crop[..., :3])
    crop[..., 3] = 255
    Image.fromarray(crop).save(crop_path)


def plan_occluded_backing(run_dir, piece, *, width_px=64, pad_px=96, min_edge=512,
                          input_mode='solid_cutout', hole_rgb=(255, 0, 255)):
    """Export the crop, mask and prompt needed for one Canvas canvas_edit_image call."""
    run = Path(run_dir).resolve()
    mask, cover, _ = compute_occluded_mask(run, piece, width_px)
    original = _read_rgba(run / 'psd-foreground.png')
    ys, xs = np.nonzero(mask)
    x0 = max(0, int(xs.min()) - pad_px)
    y0 = max(0, int(ys.min()) - pad_px)
    x1 = min(original.shape[1], int(xs.max()) + 1 + pad_px)
    y1 = min(original.shape[0], int(ys.max()) + 1 + pad_px)
    if x1 - x0 < min_edge:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_edge // 2)
        x1 = min(original.shape[1], x0 + min_edge)
    if y1 - y0 < min_edge:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_edge // 2)
        y1 = min(original.shape[0], y0 + min_edge)
    bbox = [x0, y0, x1 - x0, y1 - y0]

    out_dir = run / 'occluded-backing' / piece / 'plan'
    out_dir.mkdir(parents=True, exist_ok=True)
    crop_path = out_dir / 'crop.png'
    mask_path = out_dir / 'mask.png'
    if input_mode == 'solid_cutout':
        _write_solid_cutout_crop(original, mask, bbox, crop_path, hole_rgb=hole_rgb)
    elif input_mode == 'visible_context':
        Image.fromarray(original[y0:y1, x0:x1]).save(crop_path)
    else:
        raise ValueError('unknown occluded-backing input mode: ' + str(input_mode))
    Image.fromarray(mask).save(mask_path)
    if input_mode == 'solid_cutout':
        prompt = (
            '补全这张角色立绘裁图中纯色孔洞区域的底层内容：纯色区域是待补画孔洞，不是可见前景，'
            '请只在这些纯色孔洞内自然地补画被挡住的身体/布料/头发/装甲的延续部分。'
            '保持原画风、线条、笔触和配色完全一致，与孔洞周围结构连续。'
            '不要复制或重绘孔洞外的任何前景物体，不要改变任何非纯色区域，'
            '不要添加新的装饰、轮廓线或阴影，不要重绘整张图。')
    else:
        prompt = (
            '补全这张角色立绘裁图中被遮挡区域的底层内容：保持原画风、线条和配色完全一致，'
            '只在被上层部件遮住的区域自然地补画被挡住的身体/布料/头发的延续部分。'
            '不要改变任何已可见的内容，不要添加新的装饰、轮廓线或阴影，不要重绘整张图。')
    meta = {
        'piece': piece,
        'input_mode': input_mode,
        'crop_bbox': bbox,
        'crop_bbox_arg': ','.join(str(v) for v in bbox),
        'crop_path': str(crop_path),
        'occluded_mask_path': str(mask_path),
        'width_px': int(width_px),
        'prompt': prompt,
    }
    meta_path = out_dir / 'meta.json'
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return meta
