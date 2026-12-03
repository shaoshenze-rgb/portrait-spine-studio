"""Replay source-pixel ownership from registered Canvas masks."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from src.gates.review_binding import read_evidence_rgba, resolve_evidence_path
from .canvas_layer_parts import _registration_matrix, _sha, load_canvas_intake, replay_psd_layer

MAX_REGISTRATION_RESIDUAL_PX = 3.0


def _bounds(value, size):
    if (not isinstance(value, list) or len(value) != 4
            or any(type(number) is not int for number in value)):
        raise ValueError('Canvas registration requires bounded integer crop coordinates')
    x0, y0, x1, y1 = value
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise ValueError('Canvas registration crop is outside the image')
    return np.s_[y0:y1, x0:x1]


def _read_png(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGBA'))


def _registered_mask(node, layer, report_path, target, original, parent_matrix, *, intake_offset):
    """Validate a measured transform, including the recipe for local refinements."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    from scripts.canvas_handoff import register_layer, warp_rgba

    raw = _read_png(report_path.parent / 'canvas-originals' / (node['node_id'] + '.png'))
    recipe = node['registration']
    method = recipe['method']
    root_size = original.shape[1::-1]
    parent_scale = float(np.linalg.norm(parent_matrix[:2, 0]))
    if method == 'features':
        matrix, measured = register_layer(raw, target)
    elif method == 'cropped-features':
        raw_crop = _bounds(recipe['raw_crop'], raw.shape[1::-1])
        target_crop = _bounds(recipe['target_crop'], target.shape[1::-1])
        matrix, measured = register_layer(raw[raw_crop], target[target_crop])
        if matrix is not None:
            matrix[:, 2] += np.array(recipe['target_crop'][:2]) - matrix[:, :2] @ recipe['raw_crop'][:2]
    elif method == 'alpha-template':
        if parent_scale != 1.0 or target is not original or layer['status'] != 'needs_canvas_registration':
            raise ValueError('Alpha-template registration is limited to unmatched root layers')
        search = _bounds(recipe['search'], root_size)
        scale = recipe['scale']
        if type(scale) not in (int, float) or not .03 < scale < 2.0:
            raise ValueError('Invalid Canvas alpha-template scale')
        resized = cv2.resize(raw[..., 3], None, fx=scale, fy=scale)
        ys, xs = np.where(resized > 64)
        if not len(xs):
            raise ValueError('Empty Canvas alpha template')
        x, y = xs.min(), ys.min()
        template = np.uint8(resized[y:ys.max()+1, x:xs.max()+1] > 64)
        observed = np.uint8(original[search][..., 3] > 0)
        if (template.shape[0] > observed.shape[0] or template.shape[1] > observed.shape[1]
                or any(a-b > 160 for a, b in zip(observed.shape, template.shape))):
            raise ValueError('Invalid Canvas alpha search domain')
        corr = cv2.matchTemplate(observed, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(corr)
        if score < .35 or not math.isfinite(score):
            raise ValueError('Canvas alpha-template registration score too low')
        guess = observed[dy:dy+template.shape[0], dx:dx+template.shape[1]]
        residual = float(np.median(distance_transform_edt(guess == 0)[template > 0]))
        measured = {'median_residual_px': residual}
        matrix = np.array([[scale, 0., recipe['search'][0]+dx-x],
                           [0., scale, recipe['search'][1]+dy-y]])
    else:
        raise ValueError('Unknown Canvas registration method')
    if matrix is None:
        raise ValueError('Canvas registration could not be reproduced')
    # All intake reports store transforms in the root intake's working frame.
    intake_matrix = (parent_matrix @ np.vstack((matrix, [0, 0, 1])))[:2]
    actual = intake_matrix.copy()
    actual[:, 2] += intake_offset
    declared = _registration_matrix(recipe['transform'])
    residual = recipe['residual_px']
    actual_residual = measured['median_residual_px'] * parent_scale
    if (type(residual) not in (int, float) or not 0 <= residual <= MAX_REGISTRATION_RESIDUAL_PX
            or not math.isclose(residual, actual_residual, abs_tol=.05)
            or not np.allclose(actual, declared, rtol=0, atol=.05)
            or abs(math.degrees(math.atan2(actual[1, 0], actual[0, 0]))) > 3):
        raise ValueError('Canvas registration transform or residual exceeds tolerance')
    if method == 'features':
        accepted = layer.get('transform')
        if (layer.get('status') != 'aligned_pending_review'
                or not np.allclose(intake_matrix, accepted, rtol=0, atol=.05)):
            raise ValueError('Canvas feature transform differs from the accepted import')
    return warp_rgba(raw, actual, root_size)


def _check_foreground_order(domain, nodes, aligned, original):
    """Reject decisive inversions using only nearly opaque, unobscured samples."""
    visible = domain & (original[..., 3] >= 240)
    alphas = [aligned[node['node_id']][..., 3] for node in nodes]
    for above in range(len(nodes) - 1, 0, -1):
        higher = nodes[above]
        higher_id = higher['node_id']
        exposed = visible & (alphas[above] >= 240)
        # Even faint coverage invalidates RGB evidence for every lower pair.
        visible &= alphas[above] == 0
        if np.count_nonzero(exposed) < 200:
            continue
        for index in range(above):
            lower = nodes[index]
            if higher.get('piece') and higher['piece'] == lower.get('piece'):
                continue
            overlap = exposed & (alphas[index] >= 240)
            if np.count_nonzero(overlap) < 200:
                continue
            lower_id = lower['node_id']
            rgb = original[..., :3][overlap].astype(np.int16)
            lower_error = np.abs(aligned[lower_id][..., :3][overlap] - rgb).mean(axis=1)
            higher_error = np.abs(aligned[higher_id][..., :3][overlap] - rgb).mean(axis=1)
            difference = higher_error - lower_error
            lower_wins = np.count_nonzero(difference > 15)
            higher_wins = np.count_nonzero(difference < -15)
            if (lower_wins >= 200 and lower_wins > 3 * higher_wins
                    and lower_error.mean() + 15 < higher_error.mean()):
                raise ValueError(
                    f'Canvas foreground order is inverted: {lower_id} matches visible art '
                    f'better than {higher_id} ({lower_wins} vs {higher_wins} pixels)'
                )


def _expand_ownership(owner, missing):
    """Fill seeded components by four-neighbor distance, favoring higher labels at ties."""
    padded = np.pad(owner, 1)
    labels = padded.ravel()
    pending = np.pad(missing, 1).ravel()
    stride = padded.shape[1]
    offsets = np.array([-stride, stride, -1, 1])
    unowned = np.flatnonzero(pending)
    adjacent = np.max(labels[unowned[:, None] + offsets], axis=1)
    frontier = unowned[adjacent > 0]
    labels[frontier] = adjacent[adjacent > 0]
    while frontier.size:
        pending[frontier] = False
        neighbors = (frontier[:, None] + offsets).ravel()
        available = pending[neighbors]
        targets = neighbors[available]
        # Resolve all claims in the current wave before advancing it.
        np.maximum.at(labels, targets, np.repeat(labels[frontier], len(offsets))[available])
        frontier = np.unique(targets)
    return padded[1:-1, 1:-1].copy()


def _psd_structural_gaps(outside, domain, source_alpha, distance, limit):
    """Keep distant PSD residue attributable without treating it as missing structure."""
    from scipy.ndimage import find_objects, label

    effective = domain & (source_alpha > 15)
    gaps = outside & effective
    count = np.count_nonzero(gaps)
    if not count or count > 512 or count * 2000 > np.count_nonzero(effective):
        return gaps
    connectivity = np.ones((3, 3), dtype=np.int8)
    components, _ = label(gaps, structure=connectivity)
    solid_components = []
    for component, box in enumerate(find_objects(components), 1):
        if any(axis.stop - axis.start > 64 for axis in box):
            return gaps
        solid = (components[box] == component) & (source_alpha[box] >= 180)
        if np.count_nonzero(solid) > 32:
            solid_components.append((box, solid))
    if solid_components:
        full_components, _ = label(effective, structure=connectivity)
        supported = set(np.unique(full_components[effective & (distance <= limit)]))
        for box, solid in solid_components:
            if not supported.issuperset(np.unique(full_components[box][solid])):
                return gaps
    return np.zeros_like(gaps)


def _assign(domain, nodes, alpha, threshold, *, neighboring_pieces=None, source_alpha=None,
            allow_psd_micro_speck=False):
    from scipy.ndimage import binary_dilation, distance_transform_edt

    owner = np.zeros(domain.shape, dtype=np.uint8)
    for label, node in enumerate(nodes, 1):
        owner[domain & (alpha[node['node_id']][..., 3] > threshold)] = label
    missing = domain & (owner == 0)
    if not np.any(missing):
        return owner
    if not np.any(owner):
        raise ValueError('Canvas attribution has no registered support')
    expanded = _expand_ownership(owner, missing)
    missing &= expanded == 0
    if not missing.any():
        return expanded
    # Only unseeded islands use the original registration supports and distance limit.
    distance, indices = distance_transform_edt(owner == 0, return_indices=True)
    # Limit extrapolation to a small fraction of the source edge, even for 4K.
    limit = max(8., max(domain.shape) / 32.)
    outside = missing & (distance > limit)
    if outside.any() and neighboring_pieces:
        # An over-limit child pixel can return to an already attributed piece
        # only at its immediate boundary and under that piece's Canvas mask.
        candidates = []
        for piece, (mask, support) in neighboring_pieces.items():
            eligible = outside & support & binary_dilation(mask)
            if eligible.any():
                candidates.append((piece, eligible))
        if candidates:
            unique = np.sum([eligible for _, eligible in candidates], axis=0) == 1
            for piece, eligible in candidates:
                take = unique & eligible
                neighboring_pieces[piece][0][take] = True
                outside[take] = missing[take] = False
    if allow_psd_micro_speck and outside.any():
        outside = _psd_structural_gaps(outside, domain, source_alpha, distance, limit)
    if outside.any():
        raise ValueError('Canvas attribution leaves a gap beyond the supported neighborhood '
                         f'({int(np.count_nonzero(outside))} px; '
                         f'maximum distance {distance[missing].max():.1f} px)')
    expanded[missing] = owner[indices[0][missing], indices[1][missing]]
    return expanded


def replay_canvas_ownership(evidence, *, original, source_sha256, root, cache, hashes,
                            ownership_domain=None, parent_owned=None):
    """Return piece masks and registered attachments from an archived recipe."""
    if (evidence['version'] != 1 or evidence['source_sha256'] != source_sha256):
        raise ValueError('Canvas attribution does not match the working source')
    root_ref = evidence['root']
    groups = [(root_ref, evidence['root_order'])]
    if 'psd_parent' not in evidence or 'subsplit' in evidence:
        groups.append((evidence['subsplit'], evidence['child_order']))
    descendant = evidence.get('descendant')
    if descendant is not None:
        groups.append((descendant['intake'], descendant['order']))
    alpha, masks, supports = {}, {}, {}
    pending = original[..., 3] > 0 if ownership_domain is None else ownership_domain
    crop = evidence.get('psd_parent', {}).get('input_crop')
    allow_psd_micro_speck = (parent_owned is not None
                            and evidence.get('psd_parent', {}).get('mode') == 'partition')
    crop_slice = None
    intake_source, intake_sha = original, source_sha256
    intake_offset = (0, 0)
    if 'psd_parent' in evidence:
        root_report = resolve_evidence_path(root_ref['report'], root=root)
        input_path = resolve_evidence_path(root_report.parent / 'canvas-input.png', root=root_report.parent)
        if crop is not None:
            crop_slice = _bounds(crop, original.shape[1::-1])
            if np.count_nonzero(pending[crop_slice]) != np.count_nonzero(pending):
                raise ValueError('Canvas PSD crop excludes parent ownership pixels')
            intake_source = original[crop_slice]
            intake_sha = _sha(input_path)
            intake_offset = crop[:2]
            if parent_owned is not None:
                parent_owned = parent_owned[crop_slice]
        if not np.array_equal(_read_png(input_path), intake_source):
            raise ValueError('Canvas root input differs from the verified PSD layer')
    common = dict(source_sha256=intake_sha, original=intake_source, root=root, cache=cache,
                  hashes=hashes, visible_mask=parent_owned)
    parent_ref = None
    for depth, (ref, nodes) in enumerate(groups):
        path = resolve_evidence_path(ref['report'], root=root)
        report, layers, receipt, _ = load_canvas_intake(path, ref['sha256'], parent_ref=parent_ref, **common)
        if report['operation'] != 'split-layers' or bool(report.get('lineage')) != bool(depth):
            raise ValueError('Canvas attribution requires a verified parent and subsplit')
        ids = [node['node_id'] for node in nodes]
        if len(ids) != len(layers) or set(ids) != layers.keys():
            raise ValueError('Canvas attribution must account for each receipt layer exactly once')
        target, transform = intake_source, np.eye(3)
        if depth:
            parent_id = receipt['source_node_id']
            if previous.get(parent_id, {}).get('registration', {}).get('method') != 'features':
                raise ValueError('Canvas subsplit requires the accepted parent registration')
            target = _read_png(path.parent / 'canvas-input.png')
            transform = np.vstack((_registration_matrix(previous_layers[parent_id]['transform']), [0., 0., 1.]))
        for node in nodes:
            node_id = node['node_id']
            if node_id in alpha:
                raise ValueError('Canvas ancestry reuses a node identity')
            aligned = _registered_mask(node, layers[node_id], path, target, original, transform,
                                       intake_offset=intake_offset)
            if crop_slice is not None:
                y, x = crop_slice
                aligned[:y.start] = aligned[y.stop:] = 0
                aligned[:, :x.start] = aligned[:, x.stop:] = 0
            alpha[node_id] = aligned
        threshold = 64 if depth else 16
        _check_foreground_order(pending, nodes, alpha, original)
        owners = _assign(pending, nodes, alpha, threshold,
                         neighboring_pieces={name: (mask, supports[name]) for name, mask in masks.items()}
                         if depth == 2 else None, source_alpha=original[..., 3],
                         allow_psd_micro_speck=allow_psd_micro_speck)
        unresolved = [i for i, node in enumerate(nodes, 1) if node.get('piece') is None]
        if len(unresolved) != int(depth < len(groups) - 1):
            raise ValueError('Canvas parent cannot also own subsplit pixels')
        for label, node in enumerate(nodes, 1):
            name = node.get('piece')
            if label in unresolved:
                pending = owners == label
                continue
            if not isinstance(name, str) or not name:
                raise ValueError('Canvas layer has no destination piece')
            if name not in masks:
                masks[name] = np.zeros(owners.shape, bool)
                supports[name] = np.zeros(owners.shape, bool)
            masks[name] |= owners == label
            supports[name] |= alpha[node['node_id']][..., 3] > 16
        previous = {node['node_id']: node for node in nodes}
        # Bind the next receipt to the exact layer whose ownership it replaces.
        if unresolved:
            previous = {nodes[unresolved[0]-1]['node_id']: nodes[unresolved[0]-1]}
        previous_layers = layers
        parent_ref = {**ref, **({'parent': parent_ref} if parent_ref else {})}
    return masks, alpha, path.parent


def _require_psd_rest(composite, visible):
    from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass

    difference = compare_premultiplied_rgba(premultiply_rgba(composite), premultiply_rgba(visible))
    if not rest_difference_pass(difference):
        raise ValueError('Mixed PSD and Canvas static composite differs from the working source')


def _replay_psd_partition(record, native, canvas, layers, psd_size, psd_path, visible):
    from .psd_layer_split import PsdPartSpec, _is_effectively_visible, _layer_path, split_from_psd

    parent_id = 'canvas_parent'
    parent_order = min(row['drawOrder'] for row in canvas)
    specs = [PsdPartSpec(id=parent_id, psd_indices=(record['layer']['index'],), draw_order=parent_order)]
    used = {record['layer']['index']}
    for row in native:
        prov = row['canvasLayer']['provenance']
        indices, paths = prov['psd_indices'], prov['psd_paths']
        if (row['name'] == parent_id or not isinstance(indices, list) or not isinstance(paths, list)
                or not indices or len(indices) != len(paths)
                or any(type(i) is not int or not 0 <= i < len(layers) for i in indices)
                or indices != sorted(set(indices)) or used.intersection(indices)):
            raise ValueError('PSD partition requires disjoint, ordered leaf indices')
        for index, path in zip(indices, paths):
            layer = layers[index]
            if layer.is_group() or not _is_effectively_visible(layer) or _layer_path(layer) != path:
                raise ValueError('PSD partition leaf path or visibility does not match')
        used.update(indices)
        specs.append(PsdPartSpec(id=row['name'], psd_indices=tuple(indices), draw_order=row['drawOrder']))
    specs.sort(key=lambda spec: spec.draw_order)
    indices = [i for spec in specs for i in spec.psd_indices]
    if indices != sorted(indices):
        raise ValueError('PSD partition pieces must retain the artist layer order')

    result = split_from_psd(visible, psd_path, specs, auto_exclude_overlays=True, defringe=False,
                            psd_layers_override=layers, psd_size_override=psd_size)
    composite = Image.new('RGBA', visible.shape[1::-1])
    front_opaque = np.zeros(visible.shape[:2], bool)
    for spec in specs:
        composite.alpha_composite(Image.fromarray(result.rgba[spec.id]))
        if spec.draw_order > parent_order:
            front_opaque |= result.ownership[spec.id] & (visible[..., 3] == 255)
    _require_psd_rest(composite, visible)
    return result.rgba, result.ownership[parent_id], front_opaque


def _verify_psd_parent(record, native, canvas, binding, original, visible, root, hashes):
    from psd_tools import PSDImage
    from .psd_layer_split import _rasterize_psd_layer

    if not native or original.shape != visible.shape or any(
            not row.get('enabled', True) for row in [*native, *canvas]):
        raise ValueError('Mixed intake requires the complete enabled PSD and Canvas stack')
    psd_ref = record['psd']
    psd_path = resolve_evidence_path(psd_ref['file'], root=root)
    with psd_path.open('rb') as stream:
        digest_state = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest_state.update(chunk)
        digest = digest_state.hexdigest()
        if digest != psd_ref['sha256']:
            raise ValueError('Artist PSD digest mismatch')
        stream.seek(0)
        psd = PSDImage.open(stream)
    hashes[str(psd_path)] = digest
    layers = list(psd.descendants())
    size = original.shape[1::-1]
    parent_ref = record['image']
    path, parent_digest, parent = read_evidence_rgba(parent_ref['file'], parent_ref['sha256'], size, root=root)
    if not np.array_equal(parent, replay_psd_layer(layers, psd.size, size, record['layer'])):
        raise ValueError('Canvas parent PNG differs from the artist PSD leaf')
    hashes[str(path)] = parent_digest
    all_rows = sorted([*native, *canvas], key=lambda row: row['drawOrder'])
    if (len({row['drawOrder'] for row in all_rows}) != len(all_rows)
            or any(type(row['drawOrder']) is not int for row in all_rows)):
        raise ValueError('PSD and Canvas stack requires unique integer draw order')
    positions = [i for i, row in enumerate(all_rows)
                 if row['canvasLayer']['provenance']['operation'] == 'canvas-source-attribution']
    if positions[-1] - positions[0] + 1 != len(canvas):
        raise ValueError('PSD leaves require one contiguous Canvas replacement')
    partition = record.get('mode', 'raw-leaves')
    if partition == 'partition':
        expected, parent_owned, front_opaque = _replay_psd_partition(
            record, native, canvas, layers, psd.size, psd_path, visible)
    elif partition == 'raw-leaves':
        expected = None
        parent_owned = front_opaque = None
    else:
        raise ValueError('Unsupported PSD ownership replay mode')
    stack = [(row['drawOrder'], record['layer']['index']) for row in canvas]
    composite = Image.new('RGBA', size)
    native_pixels = {}
    native_authored_alpha = {}
    for row in all_rows:
        entry = row['canvasLayer']
        provenance = entry['provenance']
        path, sha, rgba = read_evidence_rgba(entry['image'], entry['sha256'], size, root=root)
        if provenance['operation'] == 'psd-native-layer':
            authored = np.zeros((size[1], size[0]), bool)
            if expected is None:
                layer = provenance['psd_layer']
                native_rgba = replay_psd_layer(layers, psd.size, size, layer)
                stack.append((row['drawOrder'], layer['index']))
                authored = native_rgba[..., 3] != 0
            else:
                native_rgba = expected[row['name']]
                # Reviewed air must follow the painter's raw leaf alpha: split
                # output clears occluded strokes at or below alpha 30.
                for index in provenance['psd_indices']:
                    leaf = _rasterize_psd_layer(layers[index], psd.size, size)
                    if leaf is not None:
                        x, y, tile = leaf
                        authored[y:y+tile.shape[0], x:x+tile.shape[1]] |= tile[..., 3] != 0
            if (provenance['ownership'] != binding or
                    not np.array_equal(rgba, native_rgba)):
                raise ValueError('Native PNG differs from its identified artist PSD leaf')
            native_pixels[row['name']] = rgba
            native_authored_alpha[row['name']] = authored
            hashes[str(path)] = sha
        composite.alpha_composite(Image.fromarray(rgba))
    order = [index for _, index in sorted(stack)]
    unique = list(dict.fromkeys(order))
    if expected is None and (order != sorted(order) or len(unique) != len(native) + 1):
        raise ValueError('PSD leaves must retain source order with one contiguous Canvas replacement')
    _require_psd_rest(composite, visible)
    return parent, parent_digest, parent_owned, front_opaque, native_pixels, native_authored_alpha


def verify_canvas_ownership(entries, *, source_sha256, original, visible_source=None, root, cache, hashes,
                            native_entries=(), normalization=None, prepared_layers=None):
    """Require byte-identical visible source pixels and verified, opaque underlap."""
    visible = original if visible_source is None else visible_source
    raw_artwork = original
    artwork_sha256 = source_sha256
    first = entries[0]['canvasLayer']['provenance']
    binding = first['ownership']
    path = resolve_evidence_path(binding['file'], root=root)
    if path.stat().st_size > 2 * 1024 * 1024 or _sha(path) != binding['sha256']:
        raise ValueError('Canvas ownership recipe digest mismatch')
    evidence = json.loads(path.read_text(encoding='utf-8'))
    full_source = original
    parent_owned = psd_front_opaque = ownership_domain = None
    native_pixels = {}
    native_authored_alpha = {}
    if 'psd_parent' in evidence:
        (original, source_sha256, parent_owned, psd_front_opaque,
         native_pixels, native_authored_alpha) = _verify_psd_parent(
            evidence['psd_parent'], native_entries, entries,
            binding, original, visible, root, hashes)
        if parent_owned is None:
            visible = original
        else:
            ownership_domain = (original[..., 3] > 0) | parent_owned
    elif native_entries:
        raise ValueError('Native PSD leaves require a verified Canvas parent recipe')
    masks, aligned, directory = replay_canvas_ownership(evidence, original=original,
        source_sha256=source_sha256, root=root, cache=cache, hashes=hashes,
        ownership_domain=ownership_domain, parent_owned=parent_owned)
    if path.parent != directory or set(masks) != {entry['name'] for entry in entries}:
        raise ValueError('Canvas ownership pieces or evidence directory mismatch')
    owner_path = resolve_evidence_path(evidence['owner_map']['file'], root=directory)
    owner_digest = evidence['owner_map']['sha256']
    if owner_path.stat().st_size > 24 * 1024 * 1024 or _sha(owner_path) != owner_digest:
        raise ValueError('Canvas ownership image digest mismatch')
    from .canvas_occluded_backing import replay_occluded_backing
    orders = [evidence['root_order']]
    if 'child_order' in evidence:
        orders.append(evidence['child_order'])
    if evidence.get('descendant') is not None:
        orders.append(evidence['descendant']['order'])
    registered_nodes = {node['node_id']: node['piece'] for group in orders for node in group}
    bundles = {}
    for report, layers, receipt, _ in cache.values():
        for ident, row in layers.items():
            if ident in registered_nodes:
                bundles[ident] = (ident, row['raw_sha256'], receipt['task_id'], receipt['scene_id'])
    backing = evidence.get('occluded_backing', {})
    if not isinstance(backing, dict) or not backing.keys() <= masks.keys():
        raise ValueError('Canvas backing must name verified pieces')
    order = sorted(entries, key=lambda entry: entry['drawOrder'])
    replay = np.zeros(original.shape[:2], np.uint8)
    front = np.zeros(original.shape[:2], bool)
    reviewed_backing = {}
    textures = {}
    boosted = {}

    if normalization is not None:
        # The contour backing gate reads normalized textures whose edge pixels
        # at alpha 240-254 may already be lifted to opaque by the deterministic
        # interior normalization. Ownership must evaluate solidity under the
        # same gauge: reproduce that boost without trusting edited textures.
        from .solid_alpha import verify_solid_alpha
        # `original` is rebound to the parent leaf during PSD verification;
        # normalization is always recorded against the full raw artwork that
        # entered this verification.
        raw_source = raw_artwork
        normalized_source = verify_solid_alpha(raw_source, artwork_sha256, normalization, root=root)
        changed = normalized_source[..., 3] != raw_source[..., 3]
        if changed.any():
            pixels = raw_source[changed]

            def boostable(row):
                # Eligibility mirrors cleanup exactly: enabled keep layers only.
                # When the caller supplies the verified prepared rows, the
                # prepared effect_mode is authoritative (intake rows predate
                # cleanup and cannot know their final effect_mode), and the
                # boost is additionally constrained to pixels whose prepared
                # texture is opaque — no forged or missing field can widen it.
                if not row.get('enabled', True):
                    return False
                if prepared_layers is not None:
                    prepared = prepared_layers.get(row['name'])
                    if prepared is None:
                        return False
                    return prepared.get('effect_mode', 'keep') == 'keep'
                return row.get('effect_mode', 'keep') == 'keep'

            candidates = []
            for row in sorted([*native_entries, *entries], key=lambda row: row['drawOrder']):
                # Match canvas_layer_cleanup exactly: only enabled keep layers
                # are promoted; missing effect_mode defaults to 'keep'.
                if not boostable(row):
                    continue
                layer = row['canvasLayer']
                try:
                    _, _, texture = read_evidence_rgba(layer['image'], layer['sha256'],
                                                       original.shape[1::-1], root=root)
                except (ValueError, OSError):
                    continue
                candidates.append((row['name'], np.all(texture[changed] == pixels, axis=1)))
            if candidates:
                unique = np.count_nonzero([match for _, match in candidates], axis=0) == 1
                boost_rows = []
                for row_name, match in candidates:
                    boost_rows.append((row_name, unique & match))
                for row in [*native_entries, *entries]:
                    if not boostable(row):
                        continue
                    match = next((boost for row_name, boost in boost_rows if row_name == row['name']), None)
                    if match is None:
                        continue
                    boost = np.zeros(changed.shape, bool)
                    boost[changed] = match
                    if prepared_layers is not None:
                        prepared = prepared_layers.get(row['name'])
                        if prepared is not None:
                            boost &= prepared['rgba'][..., 3] == 255
                    boosted[row['name']] = boost

    def merge_air(name, air):
        if not air.any():
            return
        previous = reviewed_backing.get(name)
        reviewed_backing[name] = air if previous is None else previous | air

    for label, entry in reversed(list(enumerate(order, 1))):
        part = entry['canvasLayer']
        prov = part['provenance']
        if prov.get('operation') != 'canvas-source-attribution' or prov.get('ownership') != binding or not entry.get('enabled', True):
            raise ValueError('Canvas ownership requires one complete enabled group')
        name = entry['name']
        mask = masks[name]
        texture_path, texture_sha, rgba = read_evidence_rgba(
            part['image'], part['sha256'], original.shape[1::-1], root=root)
        textures[name] = rgba
        owned = mask if parent_owned is None else mask & parent_owned
        if not mask.any() or (replay[mask] != 0).any() or not np.array_equal(rgba[owned], visible[owned]):
            raise ValueError('Canvas ownership overlaps or changes visible source pixels')
        refs = [node['node_id'] for nodes in orders for node in nodes if node.get('piece') == name]
        empty = rgba[..., 3] == 0
        for ref in refs:
            empty &= aligned[ref][..., 3] == 0
        if parent_owned is not None:
            # A front PSD leaf occludes this artist parent's authored transparency;
            # the painter, not a Canvas sibling, guarantees the blank background.
            merge_air(name, psd_front_opaque & (original[..., 3] == 0) & (rgba[..., 3] == 0))
        for other in order:
            if other['drawOrder'] <= entry['drawOrder'] or not other.get('enabled', True):
                continue
            front_name = other['name']
            front_rgba = textures.get(front_name)
            if front_rgba is None:
                continue
            front_solid = front_rgba[..., 3] == 255
            if front_name in boosted:
                front_solid |= boosted[front_name]
            front_mask = masks[front_name] & front_solid
            if not front_mask.any():
                continue
            seam = binary_dilation(mask, iterations=4) & front_mask
            if not seam.any():
                continue
            solid = rgba[..., 3] >= 200
            coverage = np.count_nonzero(seam & solid) / np.count_nonzero(seam)
            if coverage < 0.90:
                continue
            if np.count_nonzero(front_mask & solid) < 3 * np.count_nonzero(seam):
                continue
            merge_air(name, front_mask & empty)
        if parent_owned is not None:
            hidden = mask & ~parent_owned & (rgba[..., 3] != 0)
            if (hidden & ~psd_front_opaque).any() or not np.array_equal(rgba[hidden], original[hidden]):
                raise ValueError('Canvas pixels under a PSD front layer differ from the artist parent')
        extra = (rgba[..., 3] != 0) & ~mask
        patch = None
        if name in backing:
            patch, domain = replay_occluded_backing(backing[name], name,
                {bundles[ref] for ref, destination in registered_nodes.items() if destination == name and ref in bundles},
                full_source, root=root, hashes=hashes, return_domain=True)
            merge_air(name, domain & front & (patch[..., 3] == 0))
        if np.any(extra):
            supported = np.zeros(extra.shape, bool)
            for ref in refs:
                supported[extra] |= np.all(rgba[extra] == aligned[ref][extra], axis=1)
            if patch is not None:
                supported[extra] |= (patch[..., 3][extra] > 0) & np.all(rgba[extra] == patch[extra], axis=1)
            if (extra & ~(front & supported)).any():
                raise ValueError('Canvas pixels are not verified stationary underlap')
        replay[mask] = label
        own_solid = rgba[..., 3] == 255
        if name in boosted:
            own_solid |= boosted[name]
        front |= mask & own_solid
        hashes[str(texture_path)] = texture_sha
    if native_pixels:
        rows = sorted([*native_entries, *entries], key=lambda row: row['drawOrder'])
        solid = np.zeros(original.shape[:2], bool)
        for row in reversed(rows):
            layer = row['canvasLayer']
            if layer['provenance'].get('operation') == 'psd-native-layer':
                rgba = native_pixels[row['name']]
                if row.get('enabled', True):
                    merge_air(row['name'],
                              solid & ~native_authored_alpha[row['name']] & (rgba[..., 3] == 0))
            else:
                rgba = textures[row['name']]
            row_solid = rgba[..., 3] == 255
            if row['name'] in boosted:
                row_solid |= boosted[row['name']]
            solid |= row_solid
    with Image.open(owner_path) as im:
        if im.mode != 'L' or not np.array_equal(np.array(im), replay):
            raise ValueError('Canvas ownership map differs from registered masks')
    domain = original[..., 3] > 0 if ownership_domain is None else ownership_domain
    if not np.array_equal(replay > 0, domain):
        raise ValueError('Canvas ownership leaves uncovered source pixels')
    hashes[str(path)] = binding['sha256']
    hashes[str(owner_path)] = owner_digest
    return reviewed_backing
