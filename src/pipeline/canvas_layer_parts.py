"""Materialize independent Canvas layers as standard parts, without segmentation.

This upstream adapter does not authorize Studio intake, visual approval or export.
The existing full-module review path must still be integrated for this mode.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.review_binding import read_evidence_rgba, resolve_evidence_path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,47}', value):
        raise ValueError('Layer/module identifiers must be safe lowercase identifiers')
    return value


def validate_material_layout(placements, size):
    names, orders, module_shapes = set(), set(), {}
    for name, module_id, order, kind, parent, pivot in placements:
        _identifier(name)
        _identifier(module_id)
        if parent is not None:
            _identifier(parent)
        if type(order) is not int or order in orders or name in names:
            raise ValueError('Duplicate/invalid piece or draw order')
        names.add(name)
        orders.add(order)
        if kind not in ('rigid', 'soft'):
            raise ValueError('Expected rigid or soft material')
        if (not isinstance(pivot, list) or len(pivot) != 2
                or any(type(value) not in (int, float) for value in pivot)
                or not all(0 <= value < bound for value, bound in zip(pivot, size))):
            raise ValueError('Explicit finite canvas-space pivot required')
        shape = (kind, parent, tuple(pivot))
        if module_id in module_shapes and module_shapes[module_id] != shape:
            raise ValueError('Pieces of one module must share motion kind, parent and pivot')
        module_shapes[module_id] = shape
    for module_id, (_, parent, _) in module_shapes.items():
        seen = {module_id}
        while parent is not None:
            if parent not in module_shapes or parent in seen:
                raise ValueError('Missing/cyclic layer module parent')
            seen.add(parent)
            parent = module_shapes[parent][1]


def read_material_crop_mask(part, rgba, *, parts_dir):
    bbox = part.get('bbox')
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(type(value) is not int for value in bbox)):
        raise ValueError('Invalid part bbox')
    left, top, width, height = bbox
    canvas_height, canvas_width = rgba.shape[:2]
    if (min(left, top) < 0 or min(width, height) <= 0
            or left + width > canvas_width or top + height > canvas_height):
        raise ValueError('Invalid part bbox')
    _, _, crop = read_evidence_rgba(part.get('image'), part.get('imageSHA256'), (width, height), root=parts_dir)
    region = np.s_[top:top+height, left:left+width]
    if not np.array_equal(crop, rgba[region]):
        raise ValueError('Material crop differs from registered Canvas layer')
    mask = rgba[..., 3] > 0
    if not mask[region].any() or np.count_nonzero(mask) != np.count_nonzero(mask[region]):
        raise ValueError('Empty or incomplete material crop')
    return mask


def validate_material_provenance(provenance, *, source_sha256, result_sha256):
    if not isinstance(provenance, dict):
        raise ValueError('Canvas provenance required')
    op = provenance.get('operation')
    if op == 'local-direct-split':
        derivation = provenance.get('local_derivation')
        if not isinstance(derivation, dict) or not isinstance(derivation.get('method'), str) or not derivation['method'].strip():
            raise ValueError('Local direct split requires local_derivation.method')
        parent_sha = derivation.get('parent_aligned_sha256') or derivation.get('source_sha256')
        if parent_sha != source_sha256:
            raise ValueError('Local direct split parent SHA mismatch')
    elif op in ('canvas-source-attribution', 'psd-native-layer'):
        if provenance.get('source_asset_sha256') != source_sha256:
            raise ValueError('Canvas ownership source SHA mismatch')
        if provenance.get('result_asset_sha256') != result_sha256:
            raise ValueError('Canvas ownership result SHA mismatch')
        return
    elif op in ('split-layers', 'edit-image', 'remove-background'):
        for key in ('scene_id', 'node_id', 'task_id'):
            if not isinstance(provenance.get(key), str) or not provenance[key].strip():
                raise ValueError('Canvas identity missing: ' + key)
    else:
        raise ValueError('Unsupported Canvas operation')
    for key in ('source_asset_sha256', 'result_asset_sha256'):
        if not isinstance(provenance.get(key), str) or not re.fullmatch(r'[0-9a-f]{64}', provenance[key]):
            raise ValueError('Canvas asset SHA missing: ' + key)
    if op == 'local-direct-split':
        if provenance['source_asset_sha256'] != source_sha256:
            raise ValueError('Local direct split source SHA mismatch')
        if provenance['result_asset_sha256'] != result_sha256:
            raise ValueError('Local direct split result SHA mismatch')
    _registration_matrix(provenance.get('transform'))


def replay_psd_layer(layers, psd_size, size, record):
    """Recreate the full-canvas PNG pixels of an identified artist leaf."""
    from .psd_layer_split import _is_effectively_visible, _layer_path, _rasterize_psd_layer

    index = record['index']
    if type(index) is not int or not 0 <= index < len(layers):
        raise ValueError('Invalid artist PSD layer index')
    layer = layers[index]
    if layer.is_group() or not _is_effectively_visible(layer) or record['path'] != _layer_path(layer):
        raise ValueError('Artist PSD leaf path or visibility does not match')
    raster = _rasterize_psd_layer(layer, psd_size, size)
    if raster is None:
        raise ValueError('Artist PSD layer has no pixels')
    x, y, tile = raster
    result = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    result[y:y+tile.shape[0], x:x+tile.shape[1]] = tile
    return result


def _registration_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError('Invalid registered transform')
    linear = matrix[:, :2]; singular = np.linalg.svd(linear, compute_uv=False)
    if (np.linalg.det(linear) <= 0 or not .03 < singular[0] < 20
            or not np.allclose(singular, singular[0], rtol=1e-6)):
        raise ValueError('Layer registration must be a bounded similarity transform')
    return matrix


def load_canvas_intake(path, digest, *, source_sha256, original, root, cache, hashes, parent_ref=None,
                       visible_mask=None):
    from scripts.canvas_handoff import _downsample_rgba, assess_canvas_split_quality, warp_rgba
    from .canvas_layer_cleanup import clean_layer

    def verified_bytes(value, digest, directory, limit):
        path = resolve_evidence_path(value, root=directory)
        with path.open('rb') as stream:
            data = stream.read(limit + 1)
        if not isinstance(digest, str) or len(data) > limit or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Canvas intake evidence digest mismatch')
        hashes[str(path)] = digest
        return data

    def read_raw(value, digest, directory):
        import io
        data = verified_bytes(value, digest, directory, 24 * 1024 * 1024)
        with Image.open(io.BytesIO(data)) as image:
            if image.format != 'PNG' or image.width * image.height > 64_000_000:
                raise ValueError('Expected original Canvas PNG')
            return np.array(image), image.mode

    path = resolve_evidence_path(path, root=root)
    directory = path.parent
    visibility_digest = None if visible_mask is None else hashlib.sha256(visible_mask.tobytes()).digest()
    key = (path, digest, source_sha256, original.shape, visibility_digest)
    if parent_ref is not None and not isinstance(parent_ref, dict):
        raise ValueError('Invalid Canvas parent reference')
    if key in cache and cache[key][3] != parent_ref:
        raise ValueError('Canvas intake used with inconsistent ancestry')
    size = [original.shape[1], original.shape[0]]
    if key not in cache:
        if path.name != 'import-report.json' or any((directory / marker).exists() for marker in
                                                   ('CANVAS_IMPORT_PENDING', 'CANVAS_IMPORT_FAILED')):
            raise ValueError('Canvas intake has not completed')
        report = json.loads(verified_bytes(path, key[1], directory, 2 * 1024 * 1024))
        receipt = json.loads(verified_bytes(directory / 'canvas-receipt.json', report['receipt_sha256'],
                                           directory, 2 * 1024 * 1024))
        operation = receipt['operation']
        if (report['version'] != 1 or receipt['version'] != 1 or report['status'] != 'needs_layer_review'
                or operation not in ('split-layers', 'edit-image')
                or report['operation'] != operation or report['input_sha256'] != source_sha256
                or report['image_size'] != size or report['source_asset_sha256'] != receipt['source_sha256']
                or report['canvas_scene_id'] != receipt['scene_id'] or report['source_node_id'] != receipt['source_node_id']
                or any(not isinstance(receipt[key], str) or not receipt[key].strip()
                       for key in ('scene_id', 'source_node_id', 'task_id'))):
            raise ValueError('Canvas receipt does not belong to this intake or working image')
        read_raw(directory / 'canvas-input.png', receipt['source_sha256'], directory)
        lineage = report.get('lineage')
        if lineage is not None:
            if parent_ref is None or operation != 'split-layers':
                raise ValueError('Canvas subsplit requires its parent receipt')
            parent_path, parent_digest = parent_ref['report'], parent_ref['sha256']
            parent_report, parent_entries, parent_receipt, _ = load_canvas_intake(
                parent_path, parent_digest, source_sha256=source_sha256, original=original,
                root=root, cache=cache, hashes=hashes, parent_ref=parent_ref.get('parent'),
                visible_mask=visible_mask)
            parent = parent_entries.get(receipt['source_node_id'])
            if (lineage != {'parent_report_sha256': parent_digest, 'source_node_id': receipt['source_node_id'],
                            'root_source_asset_sha256': parent_report.get('root_source_asset_sha256', parent_receipt['source_sha256'])}
                    or report.get('root_source_asset_sha256') != lineage['root_source_asset_sha256']
                    or parent_report['operation'] != 'split-layers'
                    or parent_report['canvas_scene_id'] != report['canvas_scene_id']
                    or parent_receipt['task_id'] == receipt['task_id']
                    or parent is None or parent['status'] != 'aligned_pending_review'
                    or parent['raw_sha256'] != receipt['source_sha256']):
                raise ValueError('Canvas subsplit does not match the verified parent layer')
        elif parent_ref is not None:
            raise ValueError('Canvas root input does not match the working source')
        nodes = receipt['nodes']
        base = receipt.get('base_node_id')
        count_ok = 2 <= len(nodes) <= 100 if operation == 'split-layers' else len(nodes) == 1
        ids = {node['node_id'] for node in nodes}
        if not count_ok or len(ids) != len(nodes) or (base not in ids if operation == 'split-layers' else base is not None):
            raise ValueError('Invalid Canvas receipt nodes')
        entries = {layer['node_id']: layer for layer in report['layers']}
        if set(entries) != ids - {base} or len(entries) != len(report['layers']):
            raise ValueError('Canvas intake does not account for all receipt nodes')
        aligned_for_gate = []
        for node in nodes:
            ident = node['node_id']
            if (not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', ident)
                    or node.get('task_id', receipt['task_id']) != receipt['task_id']):
                raise ValueError('Invalid Canvas node or task identity')
            raw, mode = read_raw(directory / 'canvas-originals' / (ident + '.png'), node['asset_sha256'], directory)
            if ident == base:
                continue
            layer = entries[ident]
            if mode != 'RGBA' or layer['raw_sha256'] != node['asset_sha256'] or layer['task_id'] != receipt['task_id']:
                raise ValueError('Canvas result does not match the receipt')
            recipe_probe = layer.get('registration') or {}
            cropped_lane = (layer['status'] == 'needs_canvas_registration'
                            and recipe_probe.get('method') == 'cropped-features'
                            and isinstance(recipe_probe.get('transform'), list)
                            and isinstance(recipe_probe.get('raw_crop'), list) and len(recipe_probe['raw_crop']) == 4
                            and isinstance(recipe_probe.get('target_crop'), list) and len(recipe_probe['target_crop']) == 4
                            and type(recipe_probe.get('residual_px')) in (int, float)
                            and isinstance(layer.get('transform'), list)
                            and isinstance(layer.get('image'), str)
                            and isinstance((layer.get('cleanup') or {}).get('image'), str))
            if layer['status'] == 'needs_canvas_registration' and not cropped_lane:
                continue
            if (not cropped_lane or not layer.get('image')) and layer['status'] != 'aligned_pending_review':
                raise ValueError('Canvas layer was not accepted for review')
            # Cropped-features rows carry the same verified aligned/cleaned
            # evidence as aligned rows; their crop-pair replay happens in the
            # ownership verifier. The generic lane replays row['transform'].
            matrix = _registration_matrix(layer['transform'])
            aligned = warp_rgba(raw, matrix, size)
            cleaned, _ = clean_layer(aligned, original)
            for record, expected in ((layer, aligned), (layer['cleanup'], cleaned)):
                pixels, mode = read_raw(record['image'], record['sha256'], directory)
                if mode != 'RGBA' or not np.array_equal(pixels, expected):
                    raise ValueError('Canvas layer does not match its registered original')
            aligned_for_gate.append((ident, _downsample_rgba(cleaned)))
        if operation == 'split-layers':
            # A generic crop report has no PSD visibility context. Recompute its verdict
            # from the verified assets when the calling PSD validator provides that context.
            rgb_visibility = visible_mask if lineage is None else None
            # Complete cropped-features rows are verified aligned evidence (the
            # loader replays their aligned/cleaned bytes above); report them to
            # the quality gate with the aligned status they honestly carry.
            quality_rows = [dict(row, status='aligned_pending_review')
                            if (row.get('status') == 'needs_canvas_registration'
                                and (row.get('registration') or {}).get('method') == 'cropped-features'
                                and isinstance((row.get('registration') or {}).get('transform'), list))
                            else row
                            for row in report['layers']]
            quality = assess_canvas_split_quality(quality_rows, aligned_for_gate, original,
                                                  is_subsplit=lineage is not None, visible_mask=rgb_visibility)
            stored = report['quality_gate']
            if (not quality['passed'] or (rgb_visibility is None
                    and (stored['passed'] is not True or stored['verdict'] != 'pass'))):
                raise ValueError('Canvas split failed intake quality checks: ' + ', '.join(quality['reasons']))
        cache[key] = (report, entries, receipt, parent_ref)
    return cache[key]


def verify_canvas_intake(provenance, *, source_sha256, original, root, cache, hashes):
    report, entries, _, _ = load_canvas_intake(
        provenance.get('import_report'), provenance.get('import_report_sha256'),
        source_sha256=source_sha256, original=original, root=root, cache=cache, hashes=hashes,
    )
    layer = entries.get(provenance['node_id'])
    if (report['operation'] != provenance['operation'] or report['canvas_scene_id'] != provenance['scene_id']
            or report['source_asset_sha256'] != provenance['source_asset_sha256'] or layer is None
            or layer['status'] != 'aligned_pending_review' or layer['task_id'] != provenance['task_id']
            or layer['raw_sha256'] != provenance['result_asset_sha256'] or layer['transform'] != provenance['transform']):
        raise ValueError('Canvas provenance does not match the accepted intake layer')
    return (layer['sha256'], layer['cleanup']['sha256'])


def reassign_line_art(layers, assignments, original, *, root):
    """Move registered line pixels, never invent a backing or alter the rest image."""
    def composite():
        canvas = Image.new('RGBA', (original.shape[1], original.shape[0]))
        for _, layer in sorted(layers.values(), key=lambda value: value[0]):
            canvas.alpha_composite(Image.fromarray(layer))
        return np.asarray(canvas)

    if not isinstance(assignments, list) or len(assignments) > 128:
        raise ValueError('Expected a bounded contour assignment list')
    taken = np.zeros(original.shape[:2], dtype=bool)
    if not np.array_equal(composite(), original):
        raise ValueError('Contour reassignment needs an exact original rest baseline')
    for item in assignments:
        source = _identifier(item['from_piece'])
        target = _identifier(item['to_piece'])
        if source == target or source not in layers or target not in layers:
            raise ValueError('Contour assignment must name distinct existing parts')
        mask_path = resolve_evidence_path(item['mask'], root=root)
        if _sha(mask_path) != item['mask_sha256']:
            raise ValueError('Contour evidence changed')
        with Image.open(mask_path) as mask_file:
            if mask_file.mode != 'L' or mask_file.size != (original.shape[1], original.shape[0]):
                raise ValueError('Contour mask must be registered to the original canvas')
            mask = np.array(mask_file) > 127
        from_pixels, to_pixels = layers[source][1], layers[target][1]
        if not mask.any() or (mask & (taken | (from_pixels[..., 3] == 0) | (to_pixels[..., 3] != 0))).any():
            raise ValueError('No exclusive visible contour ownership; separate pixels before moving')
        to_pixels[mask] = from_pixels[mask]
        from_pixels[mask] = 0
        taken |= mask
    if not np.array_equal(composite(), original):
        raise ValueError('Contour reassignment changes original rest artwork')
    return int(taken.sum())


def materialize_canvas_layer_parts(manifest, out_dir, *, evidence_root):
    """Validate all inputs, then publish a NEW parts directory (manifest last).

    Each piece is an already aligned full-canvas PNG with an explicit canvas-space
    pivot. Overlap and amodal pixels are expected. No owner map is inferred here.
    """
    if type(manifest.get('version')) is not int or manifest['version'] != 1 or manifest.get('material_mode') != 'canvas_layers':
        raise ValueError('Expected explicit version=1 material_mode=canvas_layers')
    size = manifest.get('image_size')
    if (not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)
            or size[0] * size[1] > 64_000_000):
        raise ValueError('Invalid layer canvas size')
    root = Path(evidence_root).resolve()
    source = resolve_evidence_path(manifest.get('source_image'), root=root)
    if _sha(source) != manifest.get('source_sha256'):
        raise ValueError('Original source SHA mismatch')
    with Image.open(source) as image:
        if image.size != tuple(size):
            raise ValueError('Original source size mismatch')
        original = np.asarray(image.convert('RGBA')).copy()
    normalization = manifest.get('solidAlphaNormalization')
    if 'solidAlphaNormalization' in manifest:
        from .solid_alpha import verify_solid_alpha
        original = verify_solid_alpha(original, manifest['source_sha256'], normalization, root=root)
    pieces = manifest.get('pieces')
    if not isinstance(pieces, list) or not 2 <= len(pieces) <= 128:
        raise ValueError('Expected multiple declared layer pieces')
    if len(pieces) * size[0] * size[1] > 1_024_000_000:
        raise ValueError('Layer canvas batch exceeds materialization budget')
    out = Path(out_dir).absolute()
    try:
        out.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError('Output must stay within the task evidence root') from exc
    if out.exists() or out.is_symlink():
        raise ValueError('Use a new output directory; existing results are never overwritten')
    validate_material_layout(((piece.get('id'), piece.get('module_id'), piece.get('draw_order'),
                               piece.get('kind'), piece.get('parent'), piece.get('pivot')) for piece in pieces), size)
    records = []
    assignments = manifest.get('line_art', [])
    if assignments:
        pieces = [dict(piece) for piece in pieces]
        enabled = {piece['id']: (piece['draw_order'], read_evidence_rgba(piece['image'], piece['sha256'], size, root=root)[2].copy())
                   for piece in pieces if piece.get('enabled', True)}
        moved = reassign_line_art(enabled, assignments, original, root=root)
        affected = {item[key] for item in assignments for key in ('from_piece', 'to_piece')}
        derived = out.with_name(out.name + '-contours')
        derived.mkdir(parents=True, exist_ok=False)
        for piece in pieces:
            if piece['id'] not in affected:
                continue
            target = derived / (_identifier(piece['id']) + '.png')
            Image.fromarray(enabled[piece['id']][1]).save(target)
            digest = _sha(target)
            prior = piece['provenance']
            provenance = dict(prior, local_derivation={**prior.get('local_derivation', {}),
                'line_art': assignments, 'moved_pixels_total': moved, 'pre_reassignment_sha256': piece['sha256']})
            if prior.get('operation') == 'local-direct-split':
                provenance['result_asset_sha256'] = digest
            piece.update(image=str(target), sha256=digest, provenance=provenance)
    for piece in pieces:
        name = _identifier(piece.get('id'))
        mid = _identifier(piece.get('module_id'))
        parent, order, kind, pivot = piece.get('parent'), piece['draw_order'], piece['kind'], piece['pivot']
        provenance = piece.get('provenance')
        validate_material_provenance(provenance, source_sha256=manifest['source_sha256'], result_sha256=piece.get('sha256'))
        path, digest, rgba = read_evidence_rgba(piece.get('image'), piece.get('sha256'), size, root=root)
        ys, xs = np.nonzero(rgba[..., 3] > 0)
        if not len(xs):
            raise ValueError('Empty Canvas layer')
        x, y = int(xs.min()), int(ys.min())
        w, h = int(xs.max()) + 1 - x, int(ys.max()) + 1 - y
        records.append((order, rgba[y:y+h, x:x+w].copy(), {
            'name': name, 'moduleId': mid, 'pieceId': name, 'drawOrder': order,
            'kind': kind, 'parent': parent, 'pivot': list(pivot), 'enabled': piece.get('enabled', True),
            'effect_mode': piece.get('effect_mode', 'keep'),
            'bbox': [x, y, w, h], 'image': 'parts/' + name + '.png',
            'label': piece.get('label'),
            'joints': {}, 'notes': 'Independent Canvas RGBA material; not source ownership',
            'canvasLayer': {'image': str(path), 'sha256': digest, 'provenance': provenance},
            'completionVisualReview': 'pending',
        }))
    # No output is created before all evidence and structural inputs are valid.
    (out / 'parts').mkdir(parents=True, exist_ok=False)
    composite = Image.new('RGBA', tuple(size))
    metadata = []
    for _, crop, entry in sorted(records, key=lambda item: item[0]):
        cropped = Image.fromarray(crop)
        cropped.save(out / entry['image'])
        entry['imageSHA256'] = _sha(out / entry['image'])
        x, y, _, _ = entry['bbox']
        if entry["enabled"]: composite.alpha_composite(cropped, (x, y))
        metadata.append(entry)
    reference = out / 'setup_composite.png'
    composite.save(reference)
    # Original art comparison is a separate, UNSIGNED visual review requirement.
    from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba
    difference = compare_premultiplied_rgba(premultiply_rgba(composite), premultiply_rgba(original))
    comparison = {'status': 'pending', 'requiresVisualReview': True,
                  'originalSource': str(source), 'originalSourceSHA256': _sha(source),
                  **difference}
    (out / 'source_comparison.json').write_text(json.dumps(comparison, indent=2))
    result = {'version': '1.0', 'materialMode': 'canvas_layers', 'canvas': size,
              'source': str(reference), 'sourceSHA256': _sha(reference),
              'referenceKind': 'ordered_canvas_setup_not_original_artwork_approval',
              'originalSource': str(source), 'originalSourceSHA256': _sha(source),
              'parts': metadata, 'opaqueThreshold': 256, 'preserveSourceRGBA': False,
              'layerReview': 'pending', 'productionIntakeReady': False, 'exportAllowed': False}
    if normalization is not None:
        result['solidAlphaNormalization'] = normalization
    if manifest.get('per_character_override') is not None:
        result['per_character_override'] = manifest['per_character_override']
    (out / 'parts.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result
