"""Mixed PSD+Canvas intake merge for zero-canvas preparation.

A fused artist PSD leaf is cropped out of the working frame, split with the
Canvas AI (offline step), and the verified import is merged back as piece rows
whose visible pixels are byte-exact copies of the normalized artwork while
strictly occluded backing pixels are byte-exact copies of the verified Canvas
layers. The pipeline here only writes data the downstream verifier
(canvas_ownership.verify_canvas_ownership) replays independently: no polygon
rasterization, no color-based ownership, no invented receipts.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .canvas_layer_parts import replay_psd_layer


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def leaf_raster_full(psd, layers, size, index):
    """Full-frame RGBA raster of one PSD leaf at the working size."""
    layer = layers[index]
    if layer.is_group():
        raise ValueError(f'canvas leaf {index} is a group')
    from .psd_layer_split import _is_effectively_visible, _rasterize_psd_layer
    if not _is_effectively_visible(layer):
        raise ValueError(f'canvas leaf {index} is not effectively visible')
    raster = _rasterize_psd_layer(layer, (int(psd.width), int(psd.height)), size)
    if raster is None:
        return None
    x, y, tile = raster
    out = np.zeros((size[1], size[0], 4), np.uint8)
    out[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    return out


def compute_leaf_crop(leaf_rgba, size, pad=48):
    """Even-sized crop [x0, y0, x1, y1] covering the leaf alpha plus padding."""
    ys, xs = np.nonzero(leaf_rgba[..., 3] > 0)
    if not len(xs):
        raise ValueError('canvas leaf has no pixels')
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(size[0], int(xs.max()) + pad + 1)
    y1 = min(size[1], int(ys.max()) + pad + 1)
    if (x1 - x0) % 2:
        x1 = min(size[0], x1 + 1)
        if (x1 - x0) % 2:
            x0 = max(0, x0 - 1)
    if (y1 - y0) % 2:
        y1 = min(size[1], y1 + 1)
        if (y1 - y0) % 2:
            y0 = max(0, y0 - 1)
    return [int(x0), int(y0), int(x1), int(y1)]


def alpha_over_premultiplied(top, bottom):
    """Delegates to the single canonical implementation in pipeline.partition —
    intake and verification replay the identical alpha-over math."""
    from .partition import alpha_over_rgba
    return alpha_over_rgba(top, bottom)


def leaf_raster_composite(psd, layers, size, indices):
    """Deterministic full-frame composite of several PSD leaves at working size.

    Document order in psd.descendants() is back-to-front: leaves paint in
    ascending index order with exact premultiplied compositing, matching the
    over_rgba_acc accumulation the piece-texture solve replays. A single
    index degenerates to leaf_raster_full byte-exactly only when that leaf is
    opaque everywhere it has coverage — for multi-leaf inputs this composite
    IS the verified baseline the canvas input is compared against.
    """
    if not indices:
        raise ValueError('canvas composite requires at least one psd leaf index')
    acc = None
    for index in indices:
        raster = leaf_raster_full(psd, layers, size, index)
        if raster is None:
            raise ValueError(f'canvas composite leaf {index} rasterizes empty at the working size')
        acc = raster if acc is None else alpha_over_premultiplied(raster, acc)
    return acc


def write_intake_crop(leaf_raster, crop, out_dir):
    """Slice the PSD leaf raster crop as the Canvas intake input image.

    The intake input is the painter's complete fused leaf — including fully
    painted backing behind occluders — so the Canvas AI splits existing
    paint instead of inpainting it, and the ownership verifier can replay
    the byte comparison against the verified parent leaf.
    """
    x0, y0, x1, y1 = crop
    crop_arr = leaf_raster[y0:y1, x0:x1].copy()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'input-crop.png'
    Image.fromarray(crop_arr).save(path)
    return path, crop_arr


def estimate_parent_owned(leaf_rgba, subject, pad=16):
    """Ownership estimate for the fused leaf: its visible artwork coverage.

    split_from_psd ownership extends a few pixels beyond solid leaf alpha for
    AA fringes; padding the (alpha>0)-clipped artwork domain approximates it.
    """
    from scipy.ndimage import binary_dilation
    leaf_visible = subject & (leaf_rgba[..., 3] > 0)
    return binary_dilation(leaf_visible, iterations=pad)


def verify_and_merge_intake(*, import_dir, leaf_index, leaf_path, crop, piece_map,
                            normalized, psd, layers, size, out_dir, native_dir,
                            leaf_png_path, recipe_path, parent_owned=None, piece_order=None,
                            rest_piece=None, drop_nodes=None,
                            contour_support=None, native_stacks=None, fused_owned=None,
                            leaf_indices=None, leaf_paths=None, hidden_leaves=None,
                            effective_alpha_v2=False, partition_digest=None):
    """Verify a Canvas split import against this preparation and emit piece rows.

    Returns dict(rows=[{name, drawOrder_offset_fill_later, image, sha256,
    mask, texture}], report=...). Writes ownership.json (with owner_map) and
    the leaf proof PNG into the evidence root. Raises on ANY verification
    failure — the intake then must not be consumed at all.
    """
    from .canvas_ownership import replay_canvas_ownership

    out_dir = Path(out_dir).resolve()
    native_dir = Path(native_dir).resolve()
    directory = Path(import_dir).resolve()
    report_path_src = directory / 'import-report.json'
    if not report_path_src.is_file():
        raise ValueError(f'canvas import directory lacks import-report.json: {directory}')
    if (directory / 'CANVAS_IMPORT_PENDING').exists() or (directory / 'CANVAS_IMPORT_FAILED').exists():
        raise ValueError('canvas import has not completed (PENDING/FAILED marker present)')
    report = json.loads(report_path_src.read_text(encoding='utf-8'))
    receipt = json.loads((directory / 'canvas-receipt.json').read_text(encoding='utf-8'))
    if report.get('operation') != 'split-layers' or receipt.get('operation') != 'split-layers':
        raise ValueError('canvas intake must be a split-layers import')

    dropped = set(drop_nodes or [])

    # Copy the verified intake into the evidence root. The ownership recipe
    # lives inside the intake directory itself: the downstream verifier
    # proves that the recipe file, the import report and the layer assets
    # share one evidence directory, so a detached recipe can never vouch
    # for an intake it was not archived with.
    local_intake = out_dir / 'canvas-intake'
    if local_intake.resolve() != directory:
        if local_intake.exists():
            shutil.rmtree(local_intake)
        shutil.copytree(directory, local_intake)
    directory = local_intake
    report_path = directory / 'import-report.json'
    if Path(recipe_path).resolve().parent != directory:
        recipe_path = directory / 'ownership.json'
    # Dropped nodes stay in the archived evidence (the receipt and layer
    # assets are byte-exact canvas output and must not be rewritten): the
    # recipe's drop_nodes declaration — replayed verbatim downstream — is the
    # single authoritative record that those layers participate in nothing.
    # Leaf proof PNG (full-frame raster of the PSD leaf at working size):
    # the Canvas intake input is the crop of THIS raster — the painter's
    # complete fused leaf with everything they painted behind occluders —
    # never the matted composite, whose visible bytes stop at occlusion
    # borders. The downstream verifier replays exactly the same comparison
    # inside replay_canvas_ownership against the verified parent leaf.
    # Multi-PSD-leaf composites (engine extension 1.A, approved 2026-12-11):
    # when the painter's fused body spans several PSD leaves, the canvas
    # input is the deterministic premultiplied composite of the declared leaf
    # set — never a hand-matted figure. Every declared index and leaf path is
    # recorded in the provenance recipe; a missing or extra leaf declaration
    # mismatches the input crop byte comparison and fails closed.
    if leaf_indices is not None:
        composite_indices = [int(i) for i in leaf_indices]
        if leaf_index not in composite_indices:
            raise ValueError('canvas composite indices must include the primary leaf_index')
    else:
        composite_indices = [int(leaf_index)]
    if len(composite_indices) > 1:
        leaf_full = leaf_raster_composite(psd, layers, size, composite_indices)
    else:
        leaf_full = leaf_raster_full(psd, layers, size, leaf_index)
    if leaf_full is None:
        raise ValueError('canvas leaf rasterizes empty')
    x0, y0, x1, y1 = crop
    input_png = directory / 'canvas-input.png'
    if not input_png.is_file():
        raise ValueError('canvas intake lacks canvas-input.png')
    with Image.open(input_png) as im:
        input_arr = np.array(im.convert('RGBA'))
    slice_arr = leaf_full[y0:y1, x0:x1]
    if input_arr.shape != slice_arr.shape or not np.array_equal(input_arr, slice_arr):
        raise ValueError(
            'canvas input crop differs from the verified PSD leaf slice — the canvas '
            'must receive exactly this preparation\'s input-crop.png')

    receipt_nodes = receipt.get('nodes') or []
    base_id = receipt.get('base_node_id')
    receipt_ids = {n['node_id'] for n in receipt_nodes} - {base_id}
    if dropped - receipt_ids:
        raise ValueError(
            f'canvas drop_nodes {sorted(dropped - receipt_ids)} are not receipt nodes')
    if set(piece_map) != receipt_ids - dropped:
        raise ValueError(
            f'piece_map keys {sorted(piece_map)} do not match the receipt nodes minus the '
            f'declared drop_nodes {sorted(receipt_ids - dropped)} — every returned canvas '
            'layer needs either exactly one piece or an explicit drop declaration')
    # Dropped nodes are filtered out AFTER the evidence copy below, so the
    # original import directory stays byte-exact while the archived intake in
    # the evidence root carries only the layers that participate in ownership.
    pieces = []
    for row in report['layers']:
        if row['node_id'] in dropped:
            continue
        # Cropped-features rows are replayed through the recipe lane below:
        # their crop pair, transform and residual are re-measured verbatim by
        # the ownership verifier, so the merge must not treat them as ordinary
        # aligned rows (the global SIFT transform they would carry never
        # converged — that is exactly why the crop pair exists).
        recipe_probe = row.get('registration') or {}
        cropped_lane = (isinstance(recipe_probe.get('raw_crop'), list)
                        and len(recipe_probe['raw_crop']) == 4
                        and isinstance(recipe_probe.get('target_crop'), list)
                        and len(recipe_probe['target_crop']) == 4
                        and type(recipe_probe.get('residual_px')) in (int, float)
                        and isinstance(recipe_probe.get('transform'), list))
        if cropped_lane and row.get('status') == 'aligned_pending_review':
            # The import wrote a trial global-match status before the crop pair
            # was re-measured; the honest intake status is the unmatched one.
            row = dict(row, status='needs_canvas_registration')
            row['registration'] = dict(recipe_probe, method='cropped-features')
        elif cropped_lane and row.get('status') == 'needs_canvas_registration':
            row = dict(row)
            row['registration'] = dict(recipe_probe, method='cropped-features')
        if row.get('status') != 'aligned_pending_review':
            # Alpha-template registration exists exactly for featureless layers
            # that SIFT cannot anchor: they keep their unmatched intake status
            # and their ownership replay derives from the template recipe. They
            # may merge only when the recipe is present and complete; everything
            # else must return to the canvas.
            recipe = row.get('registration') or {}
            if not (row.get('status') == 'needs_canvas_registration'
                    and recipe.get('method') in ('alpha-template', 'cropped-features')
                    and (recipe.get('method') != 'alpha-template'
                         or (isinstance(recipe.get('search'), list)
                             and type(recipe.get('scale')) in (int, float)
                             and type(recipe.get('residual_px')) in (int, float)))
                    and (recipe.get('method') != 'cropped-features'
                         or (isinstance(recipe.get('raw_crop'), list) and len(recipe['raw_crop']) == 4
                             and isinstance(recipe.get('target_crop'), list) and len(recipe['target_crop']) == 4
                             and type(recipe.get('residual_px')) in (int, float)
                             and isinstance(recipe.get('transform'), list)))):
                raise ValueError(
                    f"canvas layer {row['node_id']} is not accepted for review: {row.get('status')}")
        report['layers'][report['layers'].index(next(r for r in report['layers'] if r['node_id'] == row['node_id']))] = row
    # Rewrite evidence paths into the copied intake: the import report stores
    # absolute paths of the original import directory, but verification must
    # replay the evidence copy inside this preparation's root.
    original_parent = report_path_src.parent
    def rewrite_paths(obj):
        if isinstance(obj, dict):
            return {k: rewrite_paths(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rewrite_paths(v) for v in obj]
        if isinstance(obj, str) and str(original_parent) in obj and (obj.endswith('.png') or obj.endswith('.json')):
            return obj.replace(str(original_parent), str(directory))
        return obj
    report = rewrite_paths(report)
    (directory / 'import-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))

    nodes = []
    for row in report['layers']:
        if row['node_id'] in dropped:
            continue
        recipe = row.get('registration') or {}
        if row.get('status') == 'needs_canvas_registration' and recipe.get('method') == 'alpha-template':
            # The recipe already stores its transform in the intake frame; the
            # downstream verifier replays it verbatim and re-measures the
            # template match, so only the crop offset shifts into the leaf frame.
            transform = [list(r) for r in recipe['transform']]
            transform[0][2] += x0
            transform[1][2] += y0
            nodes.append(dict(node_id=row['node_id'], piece=piece_map[row['node_id']],
                              registration=dict(method='alpha-template',
                                                transform=transform,
                                                residual_px=recipe['residual_px'],
                                                search=list(recipe['search']),
                                                scale=float(recipe['scale']))))
            continue
        if row.get('status') == 'needs_canvas_registration' and recipe.get('method') == 'cropped-features':
            # A constrained feature registration whose global SIFT pass
            # mismatched (repeated armor/skin texture): the verifier replays
            # the measurement inside the declared crop pair, so the archived
            # recipe is evidence, not trust.
            if not (isinstance(recipe.get('raw_crop'), list) and len(recipe['raw_crop']) == 4
                    and isinstance(recipe.get('target_crop'), list) and len(recipe['target_crop']) == 4
                    and type(recipe.get('residual_px')) in (int, float)
                    and isinstance(recipe.get('transform'), list)):
                raise ValueError(
                    f"canvas layer {row['node_id']} cropped-features recipe is incomplete")
            transform = [list(r) for r in recipe['transform']]
            transform[0][2] += x0
            transform[1][2] += y0
            nodes.append(dict(node_id=row['node_id'], piece=piece_map[row['node_id']],
                              registration=dict(method='cropped-features',
                                                transform=transform,
                                                residual_px=recipe['residual_px'],
                                                raw_crop=list(recipe['raw_crop']),
                                                target_crop=list(recipe['target_crop']))))
            continue
        transform = [list(r) for r in row['transform']]
        transform[0][2] += x0
        transform[1][2] += y0
        nodes.append(dict(node_id=row['node_id'], piece=piece_map[row['node_id']],
                          registration=dict(method='features', transform=transform,
                                            residual_px=row['registration']['median_residual_px'])))
    # Ownership is evaluated back-to-front in the artwork's draw order, not in
    # the canvas import's incidental node order: a hidden backing (a coat's
    # completed reverse side) would otherwise sit "above" the limbs that
    # visibly occlude it and steal their ownership. piece_order maps piece
    # name -> draw order (lowest paints first); missing pieces keep receipt
    # order at the back.
    if piece_order:
        fallback = min(piece_order.values()) - len(nodes) - 1
        nodes.sort(key=lambda n: (piece_order.get(n['piece'], fallback),))
    piece_names = sorted({n['piece'] for n in nodes}, key=lambda n: piece_order.get(n, 0) if piece_order else n)
    if len(piece_names) < len(nodes):
        pass  # several canvas nodes may contribute to one piece; allowed.

    Image.fromarray(leaf_full).save(leaf_png_path)

    if rest_piece is not None:
        if not isinstance(rest_piece, str) or rest_piece not in piece_map.values():
            raise ValueError(
                f'canvas rest_piece {rest_piece!r} must name one of the mapped pieces '
                f'{sorted(set(piece_map.values()))} — the remainder host must be a real piece')
    recipe = dict(version=1, source_sha256=sha256_file(leaf_png_path),
                  # Canvas-ownership semantics version: intakes written now
                  # already assign pieces with the stage-1 rules (alpha>=128
                  # ownership threshold, three-tier z-order hard rejection),
                  # so the recipe declares them; recipes without the key are
                  # historical intakes and replay with the legacy thresholds.
                  ownership_recipe_version=2,
                  root=dict(report=str(report_path), sha256=sha256_file(report_path)),
                  root_order=nodes,
                  remainder_piece=rest_piece,
                  drop_nodes=sorted(dropped),
                  psd_parent=dict(
                      mode='partition',
                      **({'partition_digest': partition_digest} if partition_digest else {}),
                      psd=dict(file=str((out_dir / 'artist-source.psd').resolve()),
                               sha256=sha256_file(out_dir / 'artist-source.psd')),
                      layer=dict(index=int(leaf_index), path=leaf_path,
                                 indices=composite_indices,
                                 paths=list(leaf_paths) if leaf_paths is not None else [leaf_path]),
                      image=dict(file=str(leaf_png_path), sha256=sha256_file(leaf_png_path)),
                      input_crop=[int(x0), int(y0), int(x1), int(y1)],
                      # Hidden-leaf evidence of the artwork's foreground
                      # composite (detection rules + approved user_removed
                      # removals) — required for any stack without native PSD
                      # rows, recorded fail-closed for every mixed stack.
                      **({'hidden': [dict(h) for h in hidden_leaves]} if hidden_leaves else {}),
                      # Effective-alpha recipe v3: ownership replay applies
                      # Photoshop clipping/group-mask effective alpha plus
                      # leaf/ancestor opacity instead of raw leaf alpha.
                      # effective_alpha=2 replays the historical masks-only v2
                      # multiplier; v1 recipes replay byte-exactly without it.
                      **({'effective_alpha': 3} if effective_alpha_v2 else {})))
    recipe_path = Path(recipe_path)

    def replay(parent_owned):
        # Replay exactly the way the downstream verifier does: after
        # _verify_psd_parent swaps the frame to the verified parent leaf
        # raster, ownership is judged inside the parent's own domain
        # (leaf alpha union the PSD ownership margin), never against the
        # composite artwork.
        evidence = dict(recipe)
        domain = (leaf_full[..., 3] > 0) | parent_owned
        if contour_support is not None:
            # Matches the downstream verifier: pixels the approved contour
            # clip discards never require ownership attribution.
            domain &= contour_support
        result = replay_canvas_ownership(
            evidence, original=leaf_full, source_sha256=recipe['source_sha256'],
            root=out_dir, cache={}, hashes={},
            ownership_domain=domain,
            parent_owned=parent_owned,
            remainder_fallback_out=fallback_box)
        replay.last_evidence = evidence
        return result

    # Collect the unclaimed remainder-fallback pixels so the silent-swallow
    # guard can tell them apart from explicitly claimed torso support.
    fallback_box = {}
    # Parent ownership: the exact split_from_psd ownership the downstream
    # verifier recomputes (same PSD, same artwork, same leaf membership). When
    # the caller did not provide it (tests), estimate by dilation.
    subject = normalized[..., 3] > 0
    if parent_owned is None:
        parent_owned = estimate_parent_owned(leaf_full, subject)
    masks, aligned, _ = replay(parent_owned)
    remainder_piece = recipe.get('remainder_piece')
    if remainder_piece in ('torso', 'body') and fallback_box.get('mask') is not None:
        from .canvas_ownership import raise_if_limb_swallowed
        raise_if_limb_swallowed(fallback_box['mask'], masks, normalized)
    leaf_visible = subject & (leaf_full[..., 3] > 0)
    # Every visible artwork pixel of the leaf must land in some canvas piece
    # mask, otherwise the rest composite can never reproduce it.
    leaf_uncovered = leaf_visible & ~np.logical_or.reduce(
        [masks[n] for n in piece_names]) if piece_names else leaf_visible
    missing_visible = leaf_visible.copy()
    if piece_names:
        covered = np.zeros(subject.shape, bool)
        for name in piece_names:
            covered |= masks[name]
        missing_visible = leaf_visible & ~covered
    missing_px = int(np.count_nonzero(missing_visible & (normalized[..., 3] >= 16)))
    if missing_px > 0:
        raise ValueError(
            f'canvas pieces fail to cover {missing_px} visible leaf pixels — the '
            'split is incomplete; with a declared canvas_leaf.rest_piece every '
            'unclaimed visible pixel must already be attributed to it')

    # C1: the replay works on a copy of the recipe; z-order evidence recorded
    # inside it must be copied back before the recipe is written to disk, or
    # the preview-time contract can never see undecided or inverted rows.
    if getattr(replay, 'last_evidence', None) is not None and replay.last_evidence.get('foreground_order'):
        recipe['foreground_order'] = replay.last_evidence['foreground_order']

    # Owner map consistent with downstream replay labels.
    owner = np.zeros(normalized.shape[:2], np.uint8)
    label_of_piece = {}
    for label, node in enumerate(nodes, 1):
        label_of_piece.setdefault(node['piece'], label)
    for piece in piece_names:
        owner[masks[piece]] = label_of_piece[piece]
    owner_path = recipe_path.parent / 'owner-map.png'
    Image.fromarray(owner).save(owner_path)
    recipe['owner_map'] = dict(file=str(owner_path), sha256=sha256_file(owner_path))
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + '\n')

    # Piece textures: visible owned pixels carry exact artwork bytes; occluded
    # backing inside the ownership mask carries exact verified canvas bytes.
    # Backing may only exist where the rest composite hides it: pixels covered
    # by the verified opaque front coverage of pieces drawn above (the same
    # mask & alpha==255 gauge the ownership verifier replays). Anything more
    # would paint visible content over empty artwork, breaking the rest gate.
    # Native PSD leaves drawn above the canvas block contribute coverage too,
    # through the composited normalized artwork at pixels no canvas piece owns.
    rows = []
    ordered_pieces = sorted(piece_names,
                            key=lambda name: (piece_order or {}).get(name, 0))
    textures = {}
    # Alpha compositing is not separable: copying the composite byte into one
    # piece's texture re-composites it over the same unchanged leaves below
    # and double-counts their contribution. The correct texture at owned
    # visible pixels is the leaf's independent contribution, solved from the
    # alpha-over equation against the cumulative composite of everything
    # below the leaf. Under-composites are approximated by sweeping the
    # artwork alpha in z-order (exact at empty or opaque pixels, off by the
    # translucent rounding only inside doubly-translucent overlaps).
    unowned = np.ones(normalized.shape[:2], bool)
    for name in piece_names:
        unowned &= ~masks[name]
    leaf_alpha_full = leaf_full[..., 3].astype(np.float64) / 255.0
    art_alpha = normalized[..., 3].astype(np.float64) / 255.0
    # Alpha compositing is not separable: copying the composite byte into one
    # piece's texture re-composites it over the same unchanged leaves below
    # and double-counts their contribution. Piece textures therefore carry the
    # leaf's independent contribution, solved from the alpha-over equation
    # against the cumulative composite of everything below. The below/above
    # composites are built from the NATIVE leaf rasters (exact painter bytes,
    # not the artwork which already contains the leaf's own contribution);
    # native_stacks maps draw order to a composited raster per native part.
    # PIL's alpha_composite assumes opaque inputs, so all alpha accumulation
    # is the manual a_over + a_under*(1-a_over) form, exact at every layer.
    def over(a_over, a_under):
        return a_over + a_under * (1.0 - a_over)

    def alpha_over_rgba(top, bottom):
        """Correct alpha-over composite for partial-alpha inputs.

        PIL's alpha_composite requires opaque sources; transparent art stacks
        need true premultiplied compositing where both color and coverage
        accumulate.
        """
        t = top.astype(np.float64)
        b = bottom.astype(np.float64)
        ta = t[..., 3:4] / 255.0
        ba = b[..., 3:4] / 255.0
        out_a = ta + ba * (1.0 - ta)
        safe = np.where(out_a > 1e-9, out_a, 1.0)
        out_rgb = (t[..., :3] * ta + b[..., :3] * ba * (1.0 - ta)) / safe
        out = np.zeros_like(t)
        out[..., :3] = out_rgb
        out[..., 3:4] = out_a * 255.0
        return np.rint(out).astype(np.uint8)

    block_low = min((piece_order or {}).get(name, 0) for name in ordered_pieces)
    block_high = max((piece_order or {}).get(name, 0) for name in ordered_pieces)
    def over_rgba_acc(top, acc_rgb, acc_a):
        """Composite straight-alpha top over accumulated (rgb, alpha), returning new accumulators."""
        ta = top[..., 3:4].astype(np.float64) / 255.0
        out_a = ta + acc_a * (1.0 - ta)
        safe = np.where(out_a > 1e-9, out_a, 1.0)
        out_rgb = (top[..., :3].astype(np.float64) * ta + acc_rgb * acc_a * (1.0 - ta)) / safe
        return out_rgb, out_a

    zero_rgb = np.zeros((*normalized.shape[:2], 3), np.float64)
    zero_a = np.zeros((*normalized.shape[:2], 1), np.float64)
    native_below_alpha = np.zeros(normalized.shape[:2], np.float64)
    native_above_alpha = np.zeros(normalized.shape[:2], np.float64)
    below_rgb_acc, below_a_acc = zero_rgb.copy(), zero_a.copy()
    above_rgb_acc, above_a_acc = zero_rgb.copy(), zero_a.copy()
    native_below_rgb = native_above_rgb = None
    below_opaque_rgb = np.zeros((*normalized.shape[:2], 3), np.float64)
    for order, raster in sorted((native_stacks or {}).items()):
        layer_alpha = raster[..., 3].astype(np.float64) / 255.0
        if order < block_low:
            native_below_alpha = over(layer_alpha, native_below_alpha)
            below_rgb_acc, below_a_acc = over_rgba_acc(raster, below_rgb_acc, below_a_acc)
            opaque = raster[..., 3] >= 250
            below_opaque_rgb[opaque] = raster[..., :3][opaque]
        elif order > block_high:
            native_above_alpha = over(native_above_alpha, layer_alpha)
            # above accumulates top-down: reverse order composition
            above_rgb_acc, above_a_acc = over_rgba_acc(raster, above_rgb_acc, above_a_acc)

    # Below-sweep bottom-up, above-sweep top-down; a piece's own contribution
    # inside the sweeps is approximated by the leaf alpha (exact wherever the
    # leaf is empty or opaque, off only inside doubly-translucent borders).
    def sweep_bottom_up(seed):
        acc = seed.copy()
        result = {}
        for piece in ordered_pieces:
            result[piece] = acc.copy()
            piece_alpha = np.zeros(acc.shape)
            own = masks[piece]
            piece_alpha[own] = leaf_alpha_full[own]
            acc = over(piece_alpha, acc)
        return result

    def sweep_top_down(seed):
        acc = seed.copy()
        result = {}
        for piece in reversed(ordered_pieces):
            result[piece] = acc.copy()
            piece_alpha = np.zeros(acc.shape)
            own = masks[piece]
            piece_alpha[own] = leaf_alpha_full[own]
            acc = over(piece_alpha, acc)
        return result

    cover_above = sweep_top_down(native_above_alpha)
    # Inverse-composite texture reconstruction, bottom-up: the artwork byte at
    # a visibly owned pixel is the premultiplied blend of everything painted
    # below this piece with the piece's own contribution. Copying that byte
    # into the texture and compositing it again over the same backing double-
    # counts the backing coverage (the sealed-fringe double-darkening), so the
    # texture carries the inverse-composited paint instead:
    #   premult(art) = t·T + (1-t)·premult(below)
    # solved against the running bottom-up composite. Alpha solves against the
    # coverage equation exactly as before; where coverage saturates (below
    # opaque) the color shift is the only evidence and the painter's true leaf
    # alpha is the ceiling, so the projection-derived rate applies. After each
    # piece is solved, its own texture composites into the running frame so
    # higher pieces solve against what is truly below them — matching exactly
    # what the rest composite later replays.
    art_pm = normalized[..., :3].astype(np.float64) * art_alpha[..., None]
    # Seed the running composite with the native-below stack. below_rgb_acc is
    # accumulated as straight (un-premultiplied) color by over_rgba_acc; the
    # inverse solve needs premultiplied color, so convert here.
    run_a = below_a_acc.copy() if below_a_acc is not None else zero_a.copy()
    run_rgb = (below_rgb_acc * run_a) if below_rgb_acc is not None else zero_rgb.copy()
    textures = {}
    for piece in ordered_pieces:
        mask = masks[piece]
        texture = np.zeros_like(normalized)
        own = mask & subject
        if own.any():
            below_a = run_a[..., 0]
            above = cover_above[piece]
            denom = (1.0 - below_a) * (1.0 - above)
            denom_safe = np.maximum(denom, 1e-6)
            residual = np.clip(art_alpha - above, 0.0, 1.0)
            solved_algebra = np.clip((residual - below_a * (1.0 - above)) / denom_safe, 0.0, 1.0)
            degenerate = denom <= 0.02
            # The coverage equation degenerates for two different reasons and
            # they must not share one fallback (lead-approved rule 2026-12-10):
            # - backing degeneracy: the below composite is itself opaque, so
            #   any piece alpha compositing into it is invisible and the
            #   equation carries no information. The painter leaf coverage is
            #   then the only honest estimate.
            # - front saturation: coverage saturates only because a
            #   translucent overlay ABOVE (fx/glow) covers the pixel while the
            #   backing is open air. There the piece coverage is exactly
            #   observable through the residual: premultiplied contribution
            #   (and thus visible color) still depends on the piece alpha, so
            #   the algebra must win even when `denom` is tiny — falling back
            #   to the painter leaf would invent coverage the artwork does
            #   not have (user_removed backing exposes this directly).
            backing_opaque = below_a >= (1.0 - 0.02 ** 0.5)
            backing_degenerate = degenerate & backing_opaque
            # Coverage saturated below tells nothing about the piece alpha;
            # the artist's own leaf coverage is the only honest estimate.
            solved = np.where(backing_degenerate, leaf_alpha_full, solved_algebra)
            # Fully covered pixels make the alpha equation degenerate, but RGB
            # still carries decisive evidence: when the opaque below-composite
            # already equals the artwork byte, any nonzero contribution from
            # this piece would necessarily change the visible color. In that
            # case the honest contribution is zero. This is the static-fidelity
            # half of the mixed-intake contract — visible pixels come from the
            # original artwork, never from a duplicated painter leaf.
            # Zeroing is only legitimate where the painter's own leaf has NO
            # content: a canvas attribution shape is geometric evidence, not
            # painter content, and even redundant painter paint must survive —
            # ownership says the piece owns that pixel, so when the piece
            # animates the painter's authored coverage must move with it
            # rather than silently borrowing the static backing (the hair-over-
            # hair_back red-mass case, where the backing happens to match the
            # artwork byte but is not the leaf's own contribution).
            below_opaque = below_a >= 254.5 / 255.0
            # run_rgb is premultiplied color; where coverage is opaque the
            # premultiplied byte is the visible surface byte.
            below_matches_art = (below_opaque
                                 & (np.max(np.abs(run_rgb - normalized[..., :3].astype(np.float64)), axis=2) <= 1.5))
            leaf_empty = leaf_alpha_full <= (15.0 / 255.0)
            solved = np.where(degenerate & below_matches_art & leaf_empty, 0.0, solved)
            solved = np.minimum(solved, art_alpha)
            # Inverse-composite the paint: premult(art) = t·T + (1-t)·premult(below).
            # Where the solved alpha is negligible the paint is irrelevant
            # (invisible); everywhere else the solved texture reproduces the
            # artwork byte exactly when recomposited over the same backing.
            t_safe = np.maximum(solved, 1e-3)
            below_pm = run_rgb * (1.0 - solved)[..., None]
            paint = np.clip((art_pm - below_pm) / t_safe[..., None], 0.0, 255.0)
            # Topmost-opaque rule (lead decision 2026-12-09): wherever the
            # piece is fully opaque at a pixel, nothing below can show through
            # and the texture IS the visible surface — it must carry the exact
            # artwork byte, not the inverse-solved paint. Inverse solving is
            # correct only where the topmost coverage is translucent, because
            # only there does backing light leak into the composite color.
            opaque_top = solved >= 254.5 / 255.0
            paint[opaque_top] = normalized[..., :3][opaque_top]
            texture[own, :3] = np.rint(paint[own]).astype(np.uint8)
            texture[own, 3] = np.rint(solved[own] * 255.0).astype(np.uint8)
            # Artwork-opaque rule (lead decision 2026-12-09, generalizing the
            # topmost-opaque rule): wherever the ARTWORK itself is fully opaque,
            # the visible byte IS the surface color there — the piece texture
            # must be the exact artwork byte at full opacity, regardless of how
            # much backing the coverage algebra attributes to lower pieces.
            # Coverage saturation below made the piece alpha unobservable (any
            # translucency compositing into an opaque frame is invisible), so
            # the degenerate solve could only guess; the inverse-solved paint
            # then deviated from the artwork byte at owned pixels that are
            # plainly visible in the source. Inverse solving remains correct
            # only at artwork-TRANSLUCENT pixels (character edges), where the
            # byte genuinely encodes a backing blend. What shows when the piece
            # animates away is the in-painted backing, which is exactly the
            # occluded content this method supplies.
            # The direct artwork-byte shortcut is valid only where the PSD split
            # attributes the visible surface to this fused leaf itself. Pixels
            # the split attributes to a lower native part are already explained
            # by that part's final texture; forcing alpha=255 here would paint
            # the fused leaf over it a second time. Those pixels must remain in
            # the inverse solve, which correctly measures zero contribution.
            already_explained = degenerate & below_matches_art
            artwork_opaque = own & (normalized[..., 3] == 255) & parent_owned & ~already_explained
            if artwork_opaque.any():
                texture[artwork_opaque, :3] = normalized[..., :3][artwork_opaque]
                texture[artwork_opaque, 3] = 255
            # Hidden painter content: owned pixels whose visible artwork byte
            # belongs to a NATIVE front part (not to this leaf) must carry the
            # painter's own leaf bytes, not the inverse solve — when the piece
            # animates out, what shows is what the artist painted, not a
            # solution tuned to the occluding front. These pixels are exactly
            # those outside parent_owned (the artwork ownership of the fused
            # leaf region): the inverse solve above is correct only where the
            # artwork visibly IS the leaf's contribution.
            # A native part BELOW the canvas block can also own these pixels in
            # the PSD split (its final texture already reproduces the visible
            # artwork there). That is not front occlusion: copying the painter
            # leaf bytes would composite the fused leaf a second time over an
            # already correct backing and corrupt the rest frame (14 号红白披发
            # semi-transparent strands over leaf-4 backing). Preserve painter
            # bytes only when a native layer ABOVE the canvas block actually
            # hides them; lower-native ownership must continue through the
            # inverse solve so visible pixels remain byte-exact artwork.
            native_front = native_above_alpha >= (16.0 / 255.0)
            hidden_paint = own & (leaf_full[..., 3] != 0) & ~parent_owned & native_front
            if hidden_paint.any():
                texture[hidden_paint] = leaf_full[hidden_paint]
                # Static fidelity gates painter preservation entirely
                # (lead-approved rule 2026-12-10): verbatim painter bytes are
                # honest only where the rest composite — below and above, NOT
                # counting this piece — already saturates, because only there
                # is the paint invisible no matter its alpha or color. The
                # measure depends on the occluding coverage alone (coverage of
                # below+above), never on the artwork byte: artwork coverage is
                # itself the sum the painter contributes to, so using it would
                # circularly justify the paint. Over unsaturated ground (open
                # air behind translucent fx, exposed once a user_removed
                # backing is gone) copying the verbatim painter bytes ADDS
                # coverage and color the artwork does not have — the inverse
                # solve, which already wrote those pixels, is the only honest
                # value. The 14 号 red-mass case stays correct: there the
                # painter contribution is part of the visible blend, the
                # inverse solve measures it exactly, and the solve's bytes are
                # the artwork bytes.
                coverage_without_piece = 1.0 - (1.0 - below_a) * (1.0 - above)
                saturated = hidden_paint & (coverage_without_piece >= (254.5 / 255.0))
                unsat = hidden_paint & ~saturated
                if unsat.any():
                    texture[unsat] = 0
                    t_safe2 = np.maximum(solved, 1e-3)
                    below_pm2 = run_rgb * (1.0 - solved)[..., None]
                    paint2 = np.clip((art_pm - below_pm2) / t_safe2[..., None], 0.0, 255.0)
                    opaque_top2 = solved >= 254.5 / 255.0
                    paint2[opaque_top2] = normalized[..., :3][opaque_top2]
                    texture[unsat, :3] = np.rint(paint2[unsat]).astype(np.uint8)
                    texture[unsat, 3] = np.rint(solved[unsat] * 255.0).astype(np.uint8)
        backing_zone = mask & ~subject & (leaf_full[..., 3] == 0)
        if backing_zone.any():
            backing_zone &= cover_above[piece] >= 254.999 / 255.0
        if backing_zone.any():
            backing = np.zeros_like(normalized)
            for node in nodes:
                if node['piece'] != piece:
                    continue
                arr = aligned[node['node_id']]
                better = backing_zone & (arr[..., 3] > backing[..., 3])
                backing[better] = arr[better]
            texture[backing_zone] = backing[backing_zone]
        textures[piece] = texture
        # Advance the running bottom-up composite with this piece's texture:
        # higher pieces inverse-solve against exactly what the rest composite
        # replays below them.
        tex_rgb = texture[..., :3].astype(np.float64)
        tex_a = texture[..., 3].astype(np.float64) / 255.0
        out_a = tex_a + run_a[..., 0] * (1.0 - tex_a)
        # Premultiplied accumulation: run_rgb stays the below composite's
        # premultiplied color, matching how the inverse solve consumes it.
        run_rgb = tex_rgb * tex_a[..., None] + run_rgb * (1.0 - tex_a)[..., None]
        run_a = out_a[..., None]
        img_path = native_dir / (piece + '.png')
        Image.fromarray(texture).save(img_path)
        rows.append(dict(name=piece, image=str(img_path), sha256=sha256_file(img_path),
                         texture=texture, mask=mask,
                         alpha_px=int(np.count_nonzero(texture[..., 3]))))
    return dict(rows=rows, recipe=recipe, recipe_path=recipe_path, nodes=nodes, masks=masks, aligned=aligned)
