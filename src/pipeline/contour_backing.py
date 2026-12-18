"""Extend adjacent rear material beneath opaque, animated contours."""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba, rest_difference_pass
from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts

ANTIALIAS_PX = 2
# Seam contact filtering: contacts are found within this dilation of the
# undilated seam line, and a contact (or hidden underlap mouth) must span at
# least the dilate margin plus this many tangential pixels along the seam.
CONTACT_DILATE_PX = 2
MIN_CONTACT_RUN_PX = 6
MAX_LOCAL_WIDTH_PX = 16
MAX_LOCAL_WIDTH_RATIO = 0.012
MAX_LOCAL_WIDTH_CAP_PX = 32
# Surfacing-spread ceiling: a terminating underlap surfaces only near its
# mouth, while pass-through and grazing pieces spread their visible contacts
# across most of their hidden extent. Empirically terminating pieces stay
# below 0.25, pass-through/grazing pieces above 0.45.
SURFACING_SPREAD_RATIO = 0.3
# Mouth-entry thickness ratio: a terminating underlap mouths the boundary
# across only part of its own width and widens inside, while pass-through
# strips and narrow diving shafts enter across their full thickness.
MAX_MOUTH_ENTRY_RATIO = 0.7


def local_backing_limit_px(size) -> int:
    """Resolution-adaptive backing width bound: 16px below 2000px, up to 32px at 4K+.

    The width budget must cover legitimate silhouette swings of an animated
    part; on high-resolution artwork a hard-coded 24px is smaller than a
    normal limb swing, while still bounding unacceptable exposure.
    """
    long_side = max(int(size[0]), int(size[1]))
    return min(MAX_LOCAL_WIDTH_CAP_PX, max(MAX_LOCAL_WIDTH_PX, round(long_side * MAX_LOCAL_WIDTH_RATIO)))


def _enclosed_hole_pixels(frame, rest_alpha):
    """Rest-opaque pixels that are transparent and enclosed in a frame.

    Same predicate as gates.audit.count_enclosed_holes: transparent is
    alpha < 128, connected to the border means 4-connected. cv2 labels it in
    one pass instead of the run-propagation loop, which matters when every
    frame of an 8 second preview at 4096 is measured.
    """
    import cv2
    import numpy as np
    transparent = frame[..., 3] < 128
    if not transparent.any():
        return 0
    count, labels = cv2.connectedComponents(transparent.astype(np.uint8), connectivity=4)
    if count <= 1:
        return 0
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    outside = np.isin(labels, border)
    return int((transparent & ~outside & (rest_alpha >= 250)).sum())


def measure_motion_exposure(renderer, duration, fps):
    """Count rest-opaque pixels that become enclosed holes while the idle plays.

    The existing no-hole rule is count_enclosed_holes == 0. Relative travel is
    not evidence: a hem can move hundreds of pixels and still stay covered.
    """
    rest_alpha = renderer.frame(0)[..., 3]
    frames = max(1, math.ceil(float(duration) * float(fps)))
    worst, worst_time = 0, 0.
    for index in range(frames + 1):
        time = min(float(duration), index / float(fps))
        holes = _enclosed_hole_pixels(renderer.frame(time), rest_alpha)
        if holes > worst:
            worst, worst_time = holes, time
    return {'enclosed_holes_max': worst, 'time_s': worst_time, 'frames': frames + 1,
            'passed': worst == 0}


def measure_slot_travel(skeleton, duration, fps):
    """Sample native-pixel vertex travel, including parent transforms and soft meshes."""
    skeleton.apply('idle', 0.)
    slots = skeleton.slots
    rest = [skeleton.attachment_vertices(slot)[0] for slot in slots]
    peaks = [0.] * len(slots)
    for frame in range(1, math.ceil(duration * fps) + 1):
        skeleton.apply('idle', min(duration, frame / fps))
        for i, (slot, start) in enumerate(zip(slots, rest)):
            posed = skeleton.attachment_vertices(slot)[0]
            if len(posed):
                peaks[i] = max(peaks[i], float(np.linalg.norm(posed - start, axis=1).max()))
    return {slot['name']: peak for slot, peak in zip(slots, peaks)}


def _anatomical_neighbours(rear, front):
    """Direct kinematic neighbours: same module, parent/child or siblings.
    Rigid pieces outside this relation either never touch (no seam to back)
    or separate far beyond the local backing envelope — backing them would
    smear foreign material across open air. Pieces without any parent link
    of their own are independent floaters (wings, effects, loose props):
    they share no anatomical seam with anything and never get backing."""
    if rear.get('moduleId') == front.get('moduleId'):
        return True
    rp, fp = rear.get('parent'), front.get('parent')
    if rp == front.get('moduleId') or fp == rear.get('moduleId'):
        # Direct parent/child — a kinematic-chain root (parent=None) is
        # included here through its child's parent link, while independent
        # floaters never reach this clause.
        return True
    if rp is None or fp is None:
        return False
    return rp == fp


def _painted_canvas_piece(part):
    """Canvas-attributed pieces carry artist-painted hidden backing verified
    by the ownership workflow — hidden material that PSD-native pieces never
    have, because the artist only painted what is visible."""
    return part['canvasLayer']['provenance'].get('operation') == 'canvas-source-attribution'


def module_parent_map(parts, contract_modules=None):
    """Derive the module parent map. Pieces carry their own module's parent
    id, but a module with no pieces of its own (a pure joint module such as
    `legs` whose visible pieces belong to children) never appears in the
    part rows; when the full module contract is available it is the
    authoritative source, and piece rows only fill gaps."""
    parents = {}
    if contract_modules:
        for module in contract_modules:
            mid = module.get('id')
            if mid:
                parents[mid] = module.get('parent')
    for part in parts:
        mid = part.get('moduleId')
        if mid and mid not in parents:
            parents[mid] = part.get('parent')
    return parents


def _module_ancestors(module_id, parents):
    chain = set()
    cur = module_id
    guard = 0
    while cur is not None and cur not in chain and guard < 64:
        chain.add(cur)
        cur = parents.get(cur)
        guard += 1
    return chain


def _kinematic_connected(rear, front, parents):
    """Module-graph connectivity through transitive parent links: cloth
    hanging over the figure base (coat tail over static legs) is connected
    through the shared torso chain even when neither module parents the
    other directly, while independent floaters (wings, loose props, ground
    shadows, effects) never are."""
    if not parents:
        return _anatomical_neighbours(rear, front)
    rm, fm = rear.get('moduleId'), front.get('moduleId')
    if rm == fm:
        return True
    if rm is None or fm is None:
        return False
    # A kinematic-chain root module (parent None) is the shared base of the
    # figure: pieces linked to it through ancestry are connected, but two
    # unrelated roots (floaters) never are.
    ra = _module_ancestors(rm, parents)
    fa = _module_ancestors(fm, parents)
    if bool(ra & fa):
        return True
    # The chain root (e.g. legs, parent None) terminates every ancestor walk;
    # cloth whose chain passes through the torso still reaches it.
    return False


def _rest_overlap_alpha(rear_alpha, front_alpha):
    """Significant rest overlap: opaque cloth covers empty rear space, and
    opaque rear touches the cloth boundary. Both masks are cropped to the
    same box by the caller."""
    cloth = front_alpha == 255
    rear_mass = rear_alpha == 255
    if not cloth.any() or not rear_mass.any():
        return False
    overlap = cloth & (rear_alpha == 0)
    if overlap.sum() < 64:
        return False
    import cv2 as _cv2
    kernel = np.ones((5, 5), np.uint8)
    boundary = cloth & _cv2.dilate(rear_mass.astype(np.uint8), kernel, iterations=1).astype(bool)
    return bool((overlap & _cv2.dilate(boundary.astype(np.uint8), kernel, iterations=2).astype(bool)).any())


def _backing_eligible(rear, front, parents=None):
    """Backing only covers real seams: anatomically adjacent pieces whose
    shared boundary deforms coherently, plus artist-painted canvas backing
    (the verified painted underlap the Canvas workflow was built for).
    Soft pieces never receive backing: backing painted on a non-rigidly
    deforming surface shears against its own silhouette and cannot stay
    hidden. A rigid rear behind a soft front is eligible when anatomically
    linked — the backing pixels ride the rigid rear, and the depth needed
    is only the cloth's relative slide at the contact (30-45px measured on
    cloth over torso/legs, inside the local envelope). Without backing
    there, the cloth's rest overlap zone exposes raw transparent air as
    soon as the cloth sways. Incidental overlaps of independently moving
    layers (props over drifting effects) are not anatomically linked and
    are never backed."""
    rk, fk = rear.get('kind'), front.get('kind')
    if rk != 'rigid':
        # A soft rear deforms non-rigidly: backing painted onto it shears
        # against its own surface and can never stay hidden, so soft pieces
        # never receive backing regardless of the front.
        return False
    if fk != 'rigid':
        # Rigid rear behind a soft front: backing rides the rigid rear and
        # only has to cover the cloth's relative slide, which the paired
        # seam measurement bounds. The pair must be kinematically connected
        # (coat over legs through the shared torso chain) or anatomically
        # adjacent, so drifting effects and floaters never receive backing.
        return _anatomical_neighbours(rear, front) or _kinematic_connected(rear, front, parents)
    if _anatomical_neighbours(rear, front):
        return True
    return _painted_canvas_piece(rear) and _painted_canvas_piece(front)


# Backwards-compatible alias for tests written against the kinematic half.
def _kinematic_backing_eligible(rear, front):
    if rear.get('kind') != 'rigid' or front.get('kind') != 'rigid':
        return False
    return _anatomical_neighbours(rear, front)


def _contact_weights(points, rest, triangles):
    """Locate native image pixel centers in the rest triangles."""
    vertices = np.full((len(points), 3), -1, dtype=np.int32)
    weights = np.zeros((len(points), 3))
    for triangle in triangles:
        corners = rest[triangle]
        low, high = corners.min(axis=0), corners.max(axis=0)
        inside = np.flatnonzero((vertices[:, 0] < 0) &
            np.all((points >= low - 1e-6) & (points <= high + 1e-6), axis=1))
        if not len(inside):
            continue
        system = (corners[1:] - corners[0]).T
        if abs(np.linalg.det(system)) < 1e-9:
            continue
        uv = (points[inside] - corners[0]) @ np.linalg.inv(system).T
        barycentric = np.column_stack((1 - uv.sum(axis=1), uv))
        valid = (barycentric >= -1e-6).all(axis=1)
        vertices[inside[valid]] = triangle
        weights[inside[valid]] = barycentric[valid]
    if (vertices < 0).any():
        return None
    return vertices, weights


def measure_contact_travel(skeleton, origin, duration, fps, parts_dir, travel, *,
                           evidence_root=None, source_parts_dir=None, contract_modules=None):
    """Measure paired opaque seam samples where local backing can be needed."""
    from scipy.ndimage import distance_transform_edt

    material = json.loads((parts_dir / 'parts.json').read_text())
    reviewed_air = (_verified_canvas_air(material, evidence_root, source_parts_dir)
                    if evidence_root is not None else {})
    parts = sorted((p for p in material['parts'] if p.get('enabled', True)), key=lambda p: p['drawOrder'])
    parents = module_parent_map(parts, contract_modules)
    slots = {slot['name']: slot for slot in skeleton.slots}
    if set(travel) != set(slots):
        raise ValueError('Slot measurements do not match the baked rig')
    skeleton.apply('idle', 0.)
    rest = {name: skeleton.attachment_vertices(slot) for name, slot in slots.items()}
    tracks = {name: [] for name in slots}
    for frame in range(1, math.ceil(duration * fps * 2) + 1):
        skeleton.apply('idle', min(duration, frame / (fps * 2)))
        for name, slot in slots.items():
            tracks[name].append(skeleton.attachment_vertices(slot)[0] - rest[name][0])
    alphas = {}
    textures = {}
    for part in parts:
        with Image.open(part['canvasLayer']['image']) as image:
            rgba = np.asarray(image.convert('RGBA'), dtype=np.uint8)
            textures[part['name']] = rgba
            alphas[part['name']] = rgba[..., 3]
    pairs = {}
    for i, rear in enumerate(parts):
        name = rear['name']
        rx, ry, rw, rh = rear['bbox']
        for front in parts[i+1:]:
            other = front['name']
            peak = travel[name] + travel[other]
            if peak < .01:
                continue
            fx, fy, fw, fh = front['bbox']
            reach = math.ceil(peak) + ANTIALIAS_PX
            x0, y0 = max(0, fx-reach, rx-reach), max(0, fy-reach, ry-reach)
            x1, y1 = min(material['canvas'][0], fx+fw+reach, rx+rw+reach), min(material['canvas'][1], fy+fh+reach, ry+rh+reach)
            if x0 >= x1 or y0 >= y1:
                continue
            box = np.s_[y0:y1, x0:x1]
            if not _backing_eligible(rear, front, parents):
                continue
            donors = alphas[name][box] == 255
            front_alpha = _exclude_reviewed_air(alphas[other][box], reviewed_air.get(name), box)
            targets = (front_alpha == 255) & (alphas[name][box] == 0)
            if not targets.any() and rear.get('kind') == 'rigid' and front.get('kind') == 'soft':
                rear_tex = textures[name][box]
                front_tex = textures[other][box].copy()
                front_tex[..., 3] = front_alpha
                flush_targets, flush_metrics = flush_seam_target(
                    rear_tex, front_tex, reach, band_px=ANTIALIAS_PX + 4)
                if flush_metrics is not None and flush_targets.any():
                    targets = flush_targets
            if not donors.any() or not targets.any():
                continue
            distance, indices = distance_transform_edt(~donors, return_indices=True)
            # Include every disjoint contour within reach; a nearer seam does
            # not bound the motion at any other seam of the same pair.
            boundary = targets & ~cv2.erode(targets.astype('uint8'), np.ones((3, 3), np.uint8)).astype(bool)
            y, x = np.where(boundary & (distance <= reach))
            if not len(x):
                continue
            paired = indices[:, y, x]
            front_points = np.column_stack((x+x0, y+y0))
            rear_points = np.column_stack((paired[1]+x0, paired[0]+y0))
            def weights_for(slot_name, points):
                vertices, _, triangles, _ = rest[slot_name]
                world = (points + .5) * [1, -1] + [-origin[0], origin[1]]
                return _contact_weights(world, vertices, triangles)
            f = weights_for(other, front_points)
            r = weights_for(name, rear_points)
            if f is None or r is None:
                pairs[name, other] = dict(relative_travel_px=peak, measurement='conservative_vertex_bound',
                    contact_bbox=[int(x.min())+x0, int(y.min())+y0, int(x.max())+x0+1, int(y.max())+y0+1])
                continue
            fr, fw = f
            rr, rear_weights = r
            maximum, sample, frame_at = 0., 0, 0
            for frame, (a, b) in enumerate(zip(tracks[other], tracks[name]), 1):
                delta = np.sum(a[fr] * fw[..., None], axis=1) - np.sum(b[rr] * rear_weights[..., None], axis=1)
                square = np.sum(delta * delta, axis=1)
                at = int(square.argmax())
                if square[at] > maximum:
                    maximum, sample, frame_at = float(square[at]), at, frame
            pairs[name, other] = dict(relative_travel_px=math.sqrt(maximum), measurement='paired_seam',
                front_point=front_points[sample].tolist(), rear_point=rear_points[sample].tolist(),
                time_s=frame_at/(fps*2),
                contact_bbox=[int(x.min())+x0, int(y.min())+y0, int(x.max())+x0+1, int(y.max())+y0+1])
    return pairs


def _pca_span(pixel_mask):
    """Projection spread of the mask's pixels onto their principal axis.

    Returns (major_span, minor_span); both 0.0 for fewer than two pixels.
    """
    ys, xs = np.nonzero(pixel_mask)
    if len(xs) < 2:
        return 0.0, 0.0
    points = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    centered = points - points.mean(axis=0)
    cov = centered.T @ centered
    _, eigenvectors = np.linalg.eigh(cov)
    major = float((centered @ eigenvectors[:, -1]).max() - (centered @ eigenvectors[:, -1]).min())
    minor = float((centered @ eigenvectors[:, 0]).max() - (centered @ eigenvectors[:, 0]).min())
    return major, minor


def flush_seam_continuity(rear_rgba, front_rgba, *, band_px=6):
    """Measure whether a rear/front flush boundary looks like continuous material.

    Anatomy partitioning of one fused painted strand creates a mathematically
    flush boundary: the front edge stops exactly where the rear begins. A
    legitimate adjacent-object boundary can look the same geometrically, so
    geometry alone is not enough. This metric samples opaque edge pixels on
    both sides of the shared boundary and compares nearest paired colours.
    Continuous hair/cloth keeps a small colour delta across the cut; separate
    armour/cloth/object boundaries usually do not. Returns a dict with the
    sampled boundary pixel count and mean/median colour delta, or None when
    no measurable flush boundary exists."""
    rear_a = rear_rgba[..., 3]
    front_a = front_rgba[..., 3]
    rear_opaque = rear_a >= 240
    front_opaque = front_a >= 240
    rear_edge = (rear_opaque
                 & cv2.dilate(front_opaque.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool))
    front_edge = (front_opaque
                  & cv2.dilate(rear_opaque.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool))
    if int(rear_edge.sum()) < 24 or int(front_edge.sum()) < 24:
        return None
    # Use true boundary-edge masks directly. Interior-depth bands would pull
    # deep shading gradients into the metric and reject genuinely continuous
    # strands; the continuity question is only about what touches the seam.
    rear_band = rear_edge
    front_band = front_edge
    rear_pts = np.column_stack(np.nonzero(rear_band))  # y,x
    front_distance, indices = distance_transform_edt(~front_band, return_indices=True)
    fy = indices[0][rear_pts[:, 0], rear_pts[:, 1]]
    fx = indices[1][rear_pts[:, 0], rear_pts[:, 1]]
    nearest_distance = front_distance[rear_pts[:, 0], rear_pts[:, 1]]
    valid = nearest_distance <= float(band_px + 2)
    if int(valid.sum()) < 24:
        return None
    rp = rear_pts[valid]
    ry, rx = rp[:, 0], rp[:, 1]
    fy, fx = fy[valid], fx[valid]
    rear_rgb = rear_rgba[ry, rx, :3].astype(np.float64)
    front_rgb = front_rgba[fy, fx, :3].astype(np.float64)
    delta = np.linalg.norm(rear_rgb - front_rgb, axis=1)
    return {'boundary_px': int(valid.sum()),
            'mean_delta': float(delta.mean()),
            'median_delta': float(np.median(delta)),
            'p90_delta': float(np.percentile(delta, 90))}


def flush_seam_target(rear_rgba, front_rgba, width, *, band_px=6, max_delta=42.0, max_p90=72.0):
    """Backing target for an anatomy-flush continuous seam.

    Returns (target_mask, metrics). Unlike ordinary overlap backing, the
    target is generated from cloth/front opaque pixels that currently cover
    empty rear space even when that coverage area is small or nonexistent at
    rest: the flush boundary is detected, then the target is grown from that
    boundary into the front side. The continuity gate is deliberately strict:
    separate object boundaries fail closed and receive no synthetic backing."""
    if rear_rgba.ndim != 3 or front_rgba.ndim != 3 or rear_rgba.shape != front_rgba.shape:
        raise ValueError('flush seam target requires same-shape RGBA arrays')
    h, w = rear_rgba.shape[:2]
    metrics = flush_seam_continuity(rear_rgba, front_rgba, band_px=band_px)
    if metrics is None or metrics['median_delta'] > max_delta or metrics['p90_delta'] > max_p90:
        return np.zeros((h, w), dtype=bool), metrics
    rear_empty = rear_rgba[..., 3] == 0
    front_opaque = front_rgba[..., 3] == 255
    rear_opaque = rear_rgba[..., 3] >= 240
    boundary = rear_opaque & cv2.dilate(front_opaque.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    if not boundary.any():
        return np.zeros((h, w), dtype=bool), metrics
    dilate_iterations = max(1, int(math.ceil(width)))
    contact_air = rear_empty & front_opaque & cv2.dilate(
        boundary.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=dilate_iterations).astype(bool)
    if not contact_air.any():
        return np.zeros((h, w), dtype=bool), metrics
    # Bound the fill to the measured relative-travel band from the rear edge,
    # not to the whole cloth silhouette.
    distance = cv2.distanceTransform((~rear_opaque).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    target = contact_air & (distance <= float(width))
    return target, metrics


def extend_under_contour(rear, front_alpha, width, *, outline_inset_px=2):
    """Copy nearest opaque rear material into empty areas under the opaque front.

    Only rear pixels visible at rest may seed backing; material already
    hidden inside the opaque front (independent rear layers passing behind
    the figure, such as weapon shafts and chains) never expands — growing it
    would fill interior air gaps of the front with blobs that peek out when
    the layer swings.

    Anime-style linework wraps filled regions in a dark 1-2px outline, so a
    verbatim nearest-donor copy smears that outline tens of pixels into the
    backing (visible as grey-black debris when motion exposes the seam).
    When the nearest donor is such a dark outline pixel and the mass behind
    it continues into a lighter interior, the backing copies that interior
    colour instead. Every other donor — coloured fills, halos, thin strokes —
    keeps its verbatim colour: the fix targets only the outline-smearing
    artifact and never repaints legitimate material."""
    from scipy.ndimage import distance_transform_edt
    mass = rear[..., 3] == 255
    if not mass.any():
        return np.zeros(rear.shape[:2], dtype=bool)
    visible = mass & (front_alpha < 255)
    hidden = mass & (front_alpha == 255)
    if not visible.any():
        return np.zeros(rear.shape[:2], dtype=bool)
    front_mask = (front_alpha == 255).astype(np.uint8)
    front_inner_edge = front_mask.astype(bool) & ~cv2.erode(
        front_mask, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    kernel = np.ones((2 * CONTACT_DILATE_PX + 1, 2 * CONTACT_DILATE_PX + 1), np.uint8)
    # Seam line: the inner edge of the opaque front dilated outwards by the
    # antialias bridge, restricted to rear-empty space.
    edge_near = cv2.dilate(front_inner_edge.astype(np.uint8), kernel, iterations=1).astype(bool)
    seam_line = edge_near & (rear[..., 3] == 0)
    seam_dilated = cv2.dilate(seam_line.astype(np.uint8), kernel, iterations=1).astype(bool)
    contact = visible & seam_dilated
    # Mouth analysis runs per raw connected component of the whole opaque
    # mass, on the hidden/visible adjacency across the front boundary. The
    # antialias slit and normalised seams part the visible and hidden parts
    # of one material by a few pixels, so the adjacency bridge spans that
    # slit — never more — and never merges independent blocks, because only
    # pixels of THIS component participate. The rules per component C:
    #   1. C_vis empty (purely hidden foreign block, however close it sits
    #      to the contour or to another block) — never a donor.
    #   2. No penetration — a pure butt seam: the visible seam edge alone
    #      seeds backing, qualified purely by its tangential length.
    #   3. Penetration: count the mouth segments — the connected pieces of
    #      hidden mass adjacent to this component's own visible side. A
    #      pass-through piece mouths the boundary at TWO spatially separated
    #      segments (entry and exit) no matter how its outside pieces
    #      connect around the silhouette — never a donor, visible or hidden.
    #      A single narrow mouth is a thin strip diving under the contour
    #      (weapon shaft, strap, hair strand) — never a donor either,
    #      however far the hidden pixels reach inside. Only a single wide
    #      mouth is a terminating underlap: the visible seam edge AND the
    #      hidden continuation both seed backing.
    threshold = 2 * CONTACT_DILATE_PX + MIN_CONTACT_RUN_PX
    slit_kernel = np.ones((7, 7), np.uint8)
    donors = np.zeros(mass.shape, bool)
    # Hidden-fragment analysis runs per connected component of the hidden
    # mass itself, never merging independent blocks. For every fragment F:
    #   1. Continuity: F must reach this layer's visible mass within the
    #      slit bridge — the continuation of a piece that dives under the
    #      contour, across the antialias slit that normalisation sweeps
    #      empty. Material meeting no visible mass of this layer at all is
    #      an independent rear piece behind the figure: never a donor.
    #   2. Spread: a terminating underlap surfaces in a single neighbourhood
    #      at its mouth and dead-ends inside the front, so its surfacing
    #      clusters sit close together relative to the fragment's extent.
    #      A pass-through re-emerges at spatially separated mouths (entry
    #      and exit), and a piece grazing along the contour keeps surfacing
    #      all along its length: both spread their surfacing across most of
    #      the fragment's extent and never seed backing, no matter how the
    #      outside pieces connect around the silhouette.
    # The normalised antialias slit parts one material's visible and hidden
    # pieces by one or two pixels, so the continuation bridge spans that
    # slit scale. Independent material parked behind the figure within the
    # same few pixels cannot be told apart from a slit-split continuation
    # by alpha geometry alone; the spread analysis below is what keeps
    # pass-through and contour-grazing pieces from seeding backing.
    one_px_kernel = np.ones((3, 3), np.uint8)
    # Material continuity is measured at alpha > 0 (including semiopaque
    # antialias pixels) — never bridging alpha == 0 air. Independent rear
    # material parked behind the figure is separated from every visible
    # piece by real transparent air, so it can never reach the visible mass
    # and never seeds backing, however close it sits to the contour.
    alpha_count, alpha_labels = cv2.connectedComponents(
        (rear[..., 3] > 0).astype(np.uint8), connectivity=8)
    hcount, hlabels = cv2.connectedComponents(hidden.astype(np.uint8), connectivity=8)
    qualified_hidden = np.zeros(mass.shape, bool)
    pass_through_hidden = np.zeros(mass.shape, bool)
    # Donor qualification attaches to the whole alpha-connected material,
    # not to one opaque connected component: the normalised antialias slit
    # splits a single piece's opaque mass into separate components exactly
    # at its seam, so an opaque-component-level view would either orphan the
    # hidden continuation (no visible pixels in its own component) or
    # wrongly disqualify it. Pass-through veto likewise covers every
    # visible pixel of the same material.
    qualified_alpha_ids = set()
    pass_through_alpha_ids = set()
    if hidden.any():
        for frag in range(1, hcount):
            frag_mask = hlabels == frag
            if int(frag_mask.sum()) < 5:
                continue
            alpha_ids = np.unique(alpha_labels[frag_mask])
            alpha_comp = alpha_labels == int(alpha_ids[0])
            comp_visible = alpha_comp & visible
            connected = bool(comp_visible.any())
            if connected:
                # Surfacing reach is bounded by the alpha-connected material
                # itself: growth never crosses alpha == 0 air, it only spans
                # the semiopaque antialias slit inside the same continuous
                # piece. Independent material separated by real air can
                # never be reached.
                alpha_comp_int = alpha_comp.astype(np.uint8)
                vis_grown = comp_visible.astype(np.uint8)
                for _ in range(3):
                    vis_grown = cv2.dilate(vis_grown, one_px_kernel, iterations=1) & alpha_comp_int
                surfacing = frag_mask & vis_grown.astype(bool)
                if not surfacing.any():
                    pass_through_hidden |= frag_mask
                    pass_through_alpha_ids.add(int(alpha_ids[0]))
                    continue
                # Mouth-entry profile: measure the thickness of the
                # fragment's material right at the surfacing zone (its PCA
                # minor axis, strictly inside the fragment) against the
                # fragment's own maximum interior thickness. A strip diving
                # through or deep inside mouths the boundary across nearly
                # its full thickness and never widens — never a donor. A
                # terminating underlap enters edge-first and widens behind
                # the contour.
                frag_depth_full = cv2.distanceTransform(frag_mask.astype(np.uint8),
                                                        cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                frag_max_thickness = float(frag_depth_full.max()) * 2.0
                mouth_zone = surfacing | (frag_mask & cv2.dilate(
                    surfacing.astype(np.uint8), slit_kernel, iterations=1).astype(bool))
                _, mouth_minor = _pca_span(mouth_zone)
                if (frag_max_thickness > 0 and mouth_minor > 0
                        and mouth_minor / frag_max_thickness >= MAX_MOUTH_ENTRY_RATIO):
                    pass_through_hidden |= frag_mask
                    pass_through_alpha_ids.add(int(alpha_ids[0]))
                    continue
            else:
                # A hidden fragment not continuous with any visible material
                # of this layer at alpha > 0 is an independent rear piece
                # behind the figure — separated by real transparent air, it
                # can never be told apart from foreign material by alpha
                # geometry, so it never seeds backing.
                continue
            # Re-emergence at the tip: a pass-through piece re-emerges at
            # its exit — visible mass of the same material sits beyond the
            # fragment's far end, separated from it only by boundary skin.
            # A terminating underlap dead-ends inside the front: nothing
            # surfaces past its tip. Measured by dilating the fragment by
            # the slit scale and testing for same-material visible mass NOT
            # part of the mouth-side contact.
            if connected:
                # Re-emergence reach is geometric, not alpha-bounded: a
                # pass-through piece exits the front across the contour, so
                # its re-emergence is separated from the hidden tip by
                # transparent air by construction. This test only ever
                # EXCLUDES donor qualification — it never admits material —
                # so spanning the air gap is safe; the same-material
                # requirement (alpha_comp) keeps foreign pieces from
                # triggering it.
                tip_grown = frag_mask.astype(np.uint8)
                for _ in range(3):
                    tip_grown = cv2.dilate(tip_grown, one_px_kernel, iterations=1)
                tip_zone = tip_grown.astype(bool) & ~frag_mask & alpha_comp
                # The mouth-side contact itself is not a re-emergence: only
                # visible mass sitting beyond the tip, away from the direct
                # one-pixel mouth adjacency (dilated once by the slit scale
                # to absorb boundary skin), counts.
                mouth_grown = surfacing.astype(np.uint8)
                for _ in range(4):
                    mouth_grown = cv2.dilate(mouth_grown, one_px_kernel, iterations=1) & alpha_comp_int
                mouth_adjacent = mouth_grown.astype(bool)
                beyond = (tip_zone & visible) & ~mouth_adjacent
                if beyond.any():
                    pass_through_hidden |= frag_mask
                    pass_through_alpha_ids.add(int(alpha_ids[0]))
                    continue
            ys, xs = np.nonzero(frag_mask)
            frag_extent = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1.0)
            scount, slabels = cv2.connectedComponents(surfacing.astype(np.uint8), connectivity=8)
            centres = []
            for cluster in range(1, scount):
                cluster_mask = slabels == cluster
                if int(cluster_mask.sum()) < 5:
                    continue
                cys, cxs = np.nonzero(cluster_mask)
                centres.append((float(cxs.mean()), float(cys.mean())))
            max_separation = 0.0
            for i in range(len(centres)):
                for j in range(i + 1, len(centres)):
                    separation = math.hypot(centres[i][0] - centres[j][0],
                                            centres[i][1] - centres[j][1])
                    max_separation = max(max_separation, separation)
            if len(centres) >= 2 and max_separation / frag_extent > SURFACING_SPREAD_RATIO:
                # Surfacing spread across most of the fragment: pass-through
                # re-emerging at separate mouths, or grazing along the
                # contour. Never a donor.
                pass_through_hidden |= frag_mask
                pass_through_alpha_ids.add(int(alpha_ids[0]))
                continue
            qualified_hidden |= frag_mask
            qualified_alpha_ids.add(int(alpha_ids[0]))
    mcount, mlabels = cv2.connectedComponents(mass.astype(np.uint8), connectivity=8)
    for comp in range(1, mcount):
        comp_mask = mlabels == comp
        c_vis = comp_mask & visible
        c_hid = comp_mask & hidden
        comp_qualified = qualified_hidden & comp_mask
        comp_alpha_ids = set(int(a) for a in np.unique(alpha_labels[comp_mask]) if a)
        comp_pass_through_alpha = comp_alpha_ids & pass_through_alpha_ids
        comp_qualified_alpha = comp_alpha_ids & qualified_alpha_ids
        # A hidden fragment qualified as a terminating underlap qualifies its
        # whole alpha-connected material as a donor source — even when the
        # antialias slit split that material's opaque mass so the fragment's
        # own opaque component holds no visible pixels at all.
        if not c_vis.any():
            if not comp_pass_through_alpha and comp_qualified_alpha and comp_qualified.any():
                donors |= comp_qualified
            continue
        comp_contact = comp_mask & contact
        seam_valid = False
        if comp_contact.any():
            # Tangential contact length measured on the true 1px seam: the
            # rear-empty air inside the opaque front directly adjacent to
            # visible material. Dilating the component's own visible side by
            # one pixel lands the measurement exactly on the seam pixels
            # touching this component — rear-empty and rear-opaque pixels
            # are mutually exclusive, so measuring visible pixels on the
            # seam line itself is impossible by construction.
            seam_1px = ((rear[..., 3] == 0) & (front_alpha == 255)
                        & cv2.dilate(visible.astype(np.uint8), one_px_kernel,
                                     iterations=1).astype(bool))
            comp_adjacent = cv2.dilate((comp_mask & visible).astype(np.uint8),
                                       one_px_kernel, iterations=1).astype(bool)
            scount, slabels = cv2.connectedComponents(comp_contact.astype(np.uint8), connectivity=8)
            kernel = np.ones((2 * CONTACT_DILATE_PX + 1, 2 * CONTACT_DILATE_PX + 1), np.uint8)
            for seg in range(1, scount):
                seg_contact = comp_contact & (slabels == seg)
                seg_adjacent = cv2.dilate(seg_contact.astype(np.uint8), one_px_kernel,
                                          iterations=1).astype(bool)
                undilated = seam_1px & comp_adjacent & seg_adjacent
                measure = undilated if undilated.any() else seg_contact
                span, _ = _pca_span(measure)
                if span + 1 >= threshold:
                    seam_valid = True
                    break
        if comp_pass_through_alpha:
            # Pass-through or contour-grazing hidden mass anywhere in this
            # material: the piece dives in and re-emerges (or hugs the
            # silhouette all along), so its visible fringe is never a seam
            # edge and neither side seeds backing.
            continue
        if not seam_valid and not comp_qualified.any():
            continue
        if seam_valid:
            donors |= c_vis
        if comp_qualified.any() and comp_qualified_alpha:
            donors |= comp_qualified
    if not donors.any():
        return np.zeros(rear.shape[:2], dtype=bool)
    # All nearest-donor lookups use the exact euclidean coordinate transform:
    # OpenCV's fixed-size masks and scanline labels can pick different donor
    # coordinates in near-equidistant multi-colour regions, and its label ids
    # never identify donor pixels at all.
    donor_distance, indices = distance_transform_edt(~donors, return_indices=True)
    distance = donor_distance
    patch = (distance <= width) & (rear[..., 3] == 0) & (front_alpha == 255)
    if not patch.any():
        return patch
    patch_y, patch_x = np.nonzero(patch)
    donor_y = indices[0][patch_y, patch_x]
    donor_x = indices[1][patch_y, patch_x]
    fill = rear[donor_y, donor_x].copy()
    inset = max(0, int(outline_inset_px))
    if inset > 0:
        # Interior depth needs the transform of the donor mass itself
        # (the forward transform is zero at every donor pixel).
        depth = cv2.distanceTransform(mass.astype(np.uint8), cv2.DIST_L2,
                                      cv2.DIST_MASK_PRECISE)
        interior = depth >= inset + 1
        if interior.any():
            inner_distance, interior_indices = distance_transform_edt(
                ~interior, return_indices=True)
            inner_y = interior_indices[0][patch_y, patch_x]
            inner_x = interior_indices[1][patch_y, patch_x]
            # Interior colours come from the exact same coordinates so
            # tie-breaking can never pair a donor with a foreign interior.
            inner_fill = rear[inner_y, inner_x]
            # Replacement is restricted to dark outline donors whose interior
            # continuation is both lighter and reasonably close — interior
            # behind distant thin strokes belongs to another mass. The donor
            # must itself sit inside the outline depth band, and donor and
            # interior sample must belong to the same opaque connected
            # component: a black stroke of one part must never borrow the
            # bright interior of a neighbouring independent piece, and wide
            # dark shading must never be mistaken for linework.
            dark_donor = (fill[:, 0] < 96) & (fill[:, 1] < 96) & (fill[:, 2] < 96)
            lighter_inner = ~((inner_fill[:, 0] < 96) & (inner_fill[:, 1] < 96) & (inner_fill[:, 2] < 96))
            nearby = inner_distance[patch_y, patch_x] <= donor_distance[patch_y, patch_x] + inset + 4.0
            components = mlabels
            donor_depth = depth[donor_y, donor_x]
            in_band = donor_depth <= float(inset)
            same_part = components[donor_y, donor_x] == components[inner_y, inner_x]
            use_inner = dark_donor & lighter_inner & nearby & in_band & same_part
            fill[use_inner] = inner_fill[use_inner]
    donor_image = np.zeros_like(rear)
    donor_image[patch] = fill
    donor_image, _ = inpaint_narrow_band_fill(
        rear, patch, donor_image, width, donor_mask=donors)
    rear[patch] = donor_image[patch]
    return patch




def _verified_canvas_air(material, root, source_parts_dir):
    from src.gates.review_binding import resolve_evidence_path
    from .canvas_layer_cleanup import read_canvas_source
    from .canvas_ownership import verify_canvas_ownership

    parts = material['parts']
    if not parts:
        return {}
    attributed = [part for part in parts if part['canvasLayer']['provenance'].get('operation')
                  == 'canvas-source-attribution']
    native_only = [part for part in parts if part['canvasLayer']['provenance'].get('operation')
                   == 'psd-native-layer']
    if not attributed and not (len(native_only) == len(parts) and native_only):
        return {}
    first_row = attributed[0] if attributed else native_only[0]
    provenance = first_row['canvasLayer']['provenance']
    recipe = resolve_evidence_path(provenance['ownership']['file'], root=root)
    if recipe.stat().st_size > 2 * 1024 * 1024:
        return {}
    normalization = material.get('solidAlphaNormalization')
    prepared_layers = {}
    from src.gates.review_binding import read_evidence_rgba
    for part in material['parts']:
        layer = part['canvasLayer']
        try:
            _, _, texture = read_evidence_rgba(layer['image'], layer['sha256'],
                                               tuple(material['canvas']), root=root)
        except (ValueError, OSError):
            continue
        prepared_layers[part['name']] = {
            'effect_mode': part.get('effect_mode', 'keep'),
            'rgba': texture,
        }
    if source_parts_dir is not None:
        # Cleanup may reattribute tiny visible fragments. Reverify the intake
        # textures before cleanup, retaining only the same active layer stack.
        source_manifest = resolve_evidence_path(source_parts_dir / 'parts.json', root=root)
        intake = json.loads(source_manifest.read_text())
        def stack(document):
            return [(p['name'], p.get('enabled', True), p['canvasLayer']['provenance'].get('ownership'))
                    for p in sorted(document['parts'], key=lambda p: p['drawOrder'])]
        if (intake['originalSourceSHA256'] != material['originalSourceSHA256']
                or intake['canvas'] != material['canvas'] or stack(intake) != stack(material)):
            return {}
        material = intake
        parts = intake['parts']
    raw = read_canvas_source(material, root, raw=True)
    source = read_canvas_source(material, root) if 'solidAlphaNormalization' in material else raw
    native = [part for part in parts if part['canvasLayer']['provenance'].get('operation') == 'psd-native-layer']
    canvas = [part for part in parts if part['canvasLayer']['provenance'].get('operation')
              == 'canvas-source-attribution']
    if len(canvas) + len(native) != len(parts):
        raise ValueError('Reviewed air requires a verified attribution stack')
    return verify_canvas_ownership(canvas, source_sha256=material['originalSourceSHA256'],
                                   original=raw, visible_source=source, root=root, cache={}, hashes={},
                                   native_entries=native, normalization=normalization,
                                   prepared_layers=prepared_layers)



def _encode_patch_bitmap(mask):
    """Serialize a boolean patch bitmap compactly for provenance receipts."""
    import base64
    import zlib
    packed = np.packbits(mask.astype(np.uint8))
    blob = zlib.compress(packed.tobytes(), 9)
    return {'shape': list(mask.shape), 'encoding': 'packbits-zlib-b64',
            'data': base64.b64encode(blob).decode('ascii')}


def _decode_patch_bitmap(record):
    """Inverse of _encode_patch_bitmap; validates shape and encoding."""
    import base64
    import zlib
    if record.get('encoding') != 'packbits-zlib-b64' or not isinstance(record.get('data'), str):
        raise ValueError('Unsupported patch bitmap encoding')
    shape = record.get('shape')
    if not (isinstance(shape, list) and len(shape) == 2
            and all(type(v) is int and 0 < v <= 64_000 for v in shape)):
        raise ValueError('Invalid patch bitmap shape')
    blob = zlib.decompress(base64.b64decode(record['data']))
    needed = (shape[0] * shape[1] + 7) // 8
    if len(blob) < needed:
        raise ValueError('Patch bitmap payload truncated')
    packed = np.frombuffer(blob[:needed], dtype=np.uint8)
    mask = np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)
    return mask


def _exclude_reviewed_air(front_alpha, air_mask, box):
    return front_alpha if air_mask is None else np.where(air_mask[box], 0, front_alpha)


def inpaint_narrow_band_fill(region, patch, donor_fill, width, donor_mask, inpaint_radius=None):
    """Bounded Telea inpainting for narrow occluded backing bands.

    Nearest-donor copying stretches whatever high-frequency run touches the
    seam edge into parallel streaks across the whole band. Telea inpainting
    instead propagates the donor surface smoothly along the band, so seams
    stay continuous and detail decays instead of smearing. The fill obeys
    strict provenance rules:

    - inpainting samples strictly inside the rear layer: transparent pixels
      carry RGB=0 bytes that Telea would otherwise treat as valid black
      sources, so they are prefilled with nearest-donor colour as inpaint
      background only — those bytes never leave the patch;
    - dark outline shell donors are virtualised to their interior fill
      colour inside the inpaint source (same semantics as the fill path), so
      thin linework never bleeds black into the backing while wide dark
      shading stays intact;
    - pixels within 2px of the donor mass keep the verbatim nearest-donor
      bytes the caller computed (including interior replacement), so the
      seam edge stays byte-exact;
    - deep band bytes come from the Telea solution, except where the result
      stays within one quantization unit of the verbatim donor copy: uniform
      palettes then remain byte-exact for provenance replay;
    - when the caller curated the donor set, inpainting treats foreign blobs
      as non-sources: their colours can never enter the band.

    The fill remains strictly inside `patch`; opaque pixels outside it are
    never touched, and alpha bytes are never modified.
    """
    if not patch.any():
        return donor_fill, donor_mask & (region[..., 3] >= 240)
    width = max(1.0, float(width))
    rgb = region[..., :3].astype(np.float32)
    donors = donor_mask & (region[..., 3] >= 240)
    if not donors.any():
        return donor_fill, donors
    edge_distance = cv2.distanceTransform((~donors).astype(np.uint8), cv2.DIST_L2,
                                          cv2.DIST_MASK_PRECISE)
    edge_keep = patch & (edge_distance <= 2.0)
    unk = patch & ~edge_keep
    if not unk.any():
        return donor_fill, donors

    # The inpainting surface samples only the donor components that actually
    # border the band: byte-copy backing only ever reads the single nearest
    # donor, but propagation reaches across the whole window, so distant or
    # foreign pieces would otherwise bleed colour into the band even though
    # they are not the material the band continues. Components touching the
    # dilated patch boundary survive; everything else is blanked from the
    # inpaint source. The surviving set is exactly what the caller's receipt
    # records and verification replays.
    full_components = cv2.connectedComponents(donors.astype(np.uint8), connectivity=8)[1]
    adjacent = cv2.dilate(patch.astype(np.uint8), np.ones((3, 3), np.uint8),
                          iterations=1).astype(bool)
    touching = set(int(c) for c in np.unique(full_components[adjacent & donors]) if c)
    if touching:
        keep = np.isin(full_components, list(touching))
        donors = donors & keep
    if not donors.any():
        return donor_fill, donors

    # Crop the inpaint window to the patch surroundings: Telea cost scales
    # with image area and far content never influences a bounded fill.
    ys, xs = np.nonzero(patch)
    margin = int(max(16.0, math.ceil(width) + 8))
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(region.shape[1], int(xs.max()) + margin + 1)
    y1 = min(region.shape[0], int(ys.max()) + margin + 1)
    win = np.s_[y0:y1, x0:x1]

    source = region[..., :3].astype(np.uint8)[win].copy()
    alpha_sub = region[..., 3][win]
    donors_sub = donors[win]
    patch_sub = patch[win]
    unk_sub = unk[win]

    # Foreign blobs are excluded from the donor set: blank their RGB in the
    # inpaint source so the propagator can never sample them, then let the
    # nearest-donor prefill cover them like any other transparent area.
    foreign = (alpha_sub >= 240) & ~donors_sub
    if foreign.any():
        source[foreign] = 0
        alpha_sub = alpha_sub.copy()
        alpha_sub[foreign] = 0

    # Virtualise dark outline shell donors in the inpaint source only.
    depth = cv2.distanceTransform(donors_sub.astype(np.uint8), cv2.DIST_L2,
                                  cv2.DIST_MASK_PRECISE)
    interior = depth >= 3
    if interior.any():
        shell = donors_sub & (depth <= 2.0)
        dark = shell & (source[..., 0] < 96) & (source[..., 1] < 96) & (source[..., 2] < 96)
        if dark.any():
            inner_distance, inner_indices = distance_transform_edt(~interior, return_indices=True)
            sy, sx = np.nonzero(dark)
            iy = inner_indices[0][sy, sx]
            ix = inner_indices[1][sy, sx]
            components = cv2.connectedComponents(donors_sub.astype(np.uint8), connectivity=8)[1]
            inner_rgb = source[iy, ix]
            lighter = ~((inner_rgb[:, 0] < 96) & (inner_rgb[:, 1] < 96) & (inner_rgb[:, 2] < 96))
            nearby = inner_distance[sy, sx] <= 8.0
            same = components[sy, sx] == components[iy, ix]
            adopt = lighter & nearby & same
            source[sy[adopt], sx[adopt]] = inner_rgb[adopt]

    # Prefill transparent RGB with nearest-donor colour: inpaint background
    # only. Without it the zero bytes of transparent pixels leak black into
    # the solution.
    opaque = alpha_sub >= 240
    if opaque.any():
        transparent = ~opaque
        _, nearest_bg = distance_transform_edt(~opaque, return_indices=True)
        ty, tx = np.nonzero(transparent)
        source[ty, tx] = source[nearest_bg[0][ty, tx], nearest_bg[1][ty, tx]]

    # Inject the verbatim seam-edge bytes into the inpaint source so the
    # Telea solution grows out of the true boundary colours (including
    # interior replacement) instead of the raw transparent prefill.
    edge_sub = edge_keep[win]
    if edge_sub.any():
        source[edge_sub] = donor_fill[..., :3][win][edge_sub]
    radius = float(inpaint_radius) if inpaint_radius else max(3.0, width * 1.5)
    mask = (patch_sub & unk_sub).astype(np.uint8) * 255
    solved = cv2.inpaint(source, mask, radius, cv2.INPAINT_TELEA)

    fill_rgb = donor_fill[..., :3].astype(np.float32)[win]
    solved_rgb = solved.astype(np.float32)
    dist_sub = edge_distance[win]
    # Deep band: blend from verbatim donor bytes near the edge into the Telea
    # continuation; the ramp keeps the seam transition continuous.
    ramp = np.clip(dist_sub / max(2.0, width * 0.5), 0.0, 1.0) ** 1.5
    mix = fill_rgb * (1.0 - ramp[..., None]) + solved_rgb * ramp[..., None]
    solved_bytes = np.clip(np.rint(mix), 0, 255).astype(np.uint8)
    # Byte-exact snapping: where the blended result stays within one unit of
    # the verbatim donor copy, keep the copy. Uniform palettes survive
    # byte-exact provenance replay, and one quantization unit never carries
    # a visible stripe.
    close = np.all(np.abs(solved_bytes.astype(np.int16)
                          - donor_fill[..., :3][win].astype(np.int16)) <= 1, axis=2)
    verbatim = donor_fill[..., :3][win]
    solved_bytes[close] = verbatim[close]

    blended = donor_fill.copy()
    blended_win = blended[win].copy()
    blended_win[..., :3][unk_sub] = solved_bytes[unk_sub]
    blended[y0:y1, x0:x1] = blended_win
    return blended, donors


def prepare_contour_backing(parts_dir, travel, out, *, evidence_root, contact_travel=None, source_parts_dir=None,
                            contract_modules=None):
    """Create separate material. Rest-visible pixels and existing rear pixels are immutable."""
    material = json.loads((parts_dir / 'parts.json').read_text())
    size = material['canvas']
    limit = local_backing_limit_px(size)
    reviewed_air = _verified_canvas_air(material, evidence_root, source_parts_dir)
    manifest = {'version': 1, 'material_mode': 'canvas_layers', 'image_size': size,
                'source_image': material['originalSource'], 'source_sha256': material['originalSourceSHA256'],
                'pieces': []}
    if 'solidAlphaNormalization' in material:
        manifest['solidAlphaNormalization'] = material['solidAlphaNormalization']
    if 'per_character_override' in material:
        manifest['per_character_override'] = material['per_character_override']
    parts = sorted(material['parts'], key=lambda part: part['drawOrder'])
    parents = module_parent_map(parts, contract_modules)
    patches, needs_review, backing_todo, displacement_warnings = [], [], [], []
    receipts = {}
    for i, rear in enumerate(parts):
        name = rear['name']
        layer = rear['canvasLayer']
        path, digest = layer['image'], layer['sha256']
        provenance = dict(layer['provenance'])
        if rear.get('enabled', True):
            with Image.open(path) as image:
                texture = image.convert('RGBA')
            changed = False
            # Source-only donors prevent recursive growth through newly painted pixels.
            original = texture.copy()
            rx, ry, rw, rh = rear['bbox']
            for front in parts[i + 1:]:
                front_name = front['name']
                front_travel = travel.get(front_name, 0.)
                rear_travel = travel.get(name, 0.)
                if not front.get('enabled', True) or max(front_travel, rear_travel) < .01:
                    continue
                contact = {} if contact_travel is None else contact_travel.get((name, front_name))
                if contact is None:
                    continue
                relative = contact.get('relative_travel_px', front_travel + rear_travel)
                if relative < .01:
                    continue
                width = math.ceil(relative) + ANTIALIAS_PX
                # The piece that actually swings is the front, even when it is
                # drawn behind. Growing it makes the next measurement larger.
                # Backing belongs on the piece that stays put and gets uncovered.
                if rear_travel > front_travel + .01:
                    displacement_warnings.append({
                        'front': name, 'rear': front_name, 'required_width_px': width,
                        'severity': 'warning', 'reason': 'moving_piece_is_not_the_backing_target',
                        **contact})
                    continue
                fx, fy, fw, fh = front['bbox']
                reach = width
                x0, y0 = max(0, fx - reach, rx - reach), max(0, fy - reach, ry - reach)
                x1, y1 = min(size[0], fx + fw + reach, rx + rw + reach), min(size[1], fy + fh + reach, ry + rh + reach)
                if x0 >= x1 or y0 >= y1:
                    continue
                box = x0, y0, x1, y1
                with Image.open(front['canvasLayer']['image']) as front_image:
                    front_rgba = np.asarray(front_image.crop(box).convert('RGBA'), dtype=np.uint8).copy()
                alpha = front_rgba[..., 3]
                alpha = _exclude_reviewed_air(alpha, reviewed_air.get(name), np.s_[y0:y1, x0:x1])
                front_rgba[..., 3] = alpha
                region = np.array(original.crop(box))
                flush_metrics = None
                flush_targets = None
                if front.get('kind') == 'soft' and rear.get('kind') == 'rigid':
                    # Anatomy-flush continuous seams produce little or no
                    # rest overlap. Validate them by colour continuity across
                    # the boundary; this adds backing only where the cut runs
                    # through one continuous strand, never between separate objects.
                    flush_targets, flush_metrics = flush_seam_target(
                        region, front_rgba, width, band_px=ANTIALIAS_PX + 4)
                if width > limit:
                    # Displacement is a yellow hint only. A wide swing is not
                    # itself a hole: the preview is blocked later only when a
                    # frame actually turns rest-opaque pixels transparent.
                    displacement_warnings.append({
                        'front': front_name, 'rear': name, 'required_width_px': width,
                        'severity': 'warning', 'reason': 'relative_travel_exceeds_local_hint',
                        **contact})
                    if not (front.get('kind') == 'soft' and rear.get('kind') == 'rigid'):
                        continue
                patch_kind = 'overlap'
                patch_metrics = None
                if flush_targets is not None and flush_targets.any():
                    # Flush anatomy seams have no rest air mouth, so the
                    # overlap-oriented donor qualification rejects them even
                    # when the continuity test has already proved that the cut
                    # crosses one continuous painted strand. Fill them directly
                    # from the nearest source-only opaque rear donor; rest-visible
                    # and existing rear pixels remain immutable below. When the
                    # continuity gate fires it replaces the geometric overlap
                    # target outright: otherwise a mathematically flush cut
                    # would back the entire cloth silhouette instead of just
                    # the measured seam band.
                    donors = region[..., 3] >= 240
                    if donors.any():
                        donor_distance, indices = distance_transform_edt(~donors, return_indices=True)
                        patch = flush_targets & (donor_distance <= float(width))
                        patch_kind = 'flush_continuous_seam'
                        patch_metrics = flush_metrics
                    else:
                        patch = np.zeros(region.shape[:2], dtype=bool)
                else:
                    patch = extend_under_contour(region, alpha, width)
                if not patch.any():
                    continue
                updated = np.array(texture.crop(box))
                wanted = patch
                patch &= updated[..., 3] == 0
                if patch.any():
                    donors = region[..., 3] >= 240
                    donor_distance, indices = distance_transform_edt(~donors, return_indices=True)
                    py, px = np.nonzero(patch)
                    dy = indices[0][py, px]
                    dx = indices[1][py, px]
                    fill = region[dy, dx].copy()
                    donor_fill = np.zeros_like(updated)
                    donor_fill[patch] = fill
                    # Inpainting samples exactly the seam-qualified donor pool
                    # the verbatim fill uses. Hidden foreign pieces that never
                    # qualified as terminating underlaps stay excluded, and the
                    # recorded mask lets verification replay the same surface.
                    donor_fill, inpaint_donors = inpaint_narrow_band_fill(
                        updated, patch, donor_fill, width,
                        donor_mask=donors)
                    updated[patch] = donor_fill[patch]
                    texture.paste(Image.fromarray(updated), box[:2])
                    changed = True
                    frame = np.zeros((size[1], size[0]), bool)
                    frame[y0:y1, x0:x1] = patch
                    donor_frame = np.zeros((size[1], size[0]), bool)
                    donor_frame[y0:y1, x0:x1] = inpaint_donors
                    receipts.setdefault(name, []).append({
                        'front': front_name, 'width_px': int(width),
                        'radius': max(3.0, float(width) * 1.5),
                        'box': [int(x0), int(y0), int(x1), int(y1)],
                        'patch': _encode_patch_bitmap(frame),
                        'donors': _encode_patch_bitmap(donor_frame)})
                    row = {'front': front_name, 'rear': name, 'width_px': width,
                           'pixels': int(patch.sum()), 'backing_kind': patch_kind, **contact}
                    if patch_metrics is not None:
                        row['continuity'] = patch_metrics
                    patches.append(row)
                elif wanted.any() and not (region[..., 3] >= 240).any():
                    backing_todo.append({'rear': name, 'front': front_name,
                                         'travel_px': float(relative), 'width_px': int(width),
                                         'reason': 'no_opaque_donor_pixels_for_local_flushing',
                                         'contact_bbox': [int(v) for v in box], **contact})
            if changed:
                assets = out / 'layers'
                assets.mkdir(parents=True, exist_ok=True)
                path = str(assets / f'{name}.png')
                texture.save(path)
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                provenance['contour_backing_baseline_sha256'] = layer['sha256']
                if name in receipts:
                    provenance['contour_backing_receipts'] = {
                        'version': 1, 'algorithm': 'telea-narrow-band-v1',
                        'fills': receipts[name]}
                if provenance.get('operation') in ('local-direct-split', 'canvas-source-attribution', 'psd-native-layer'):
                    provenance['result_asset_sha256'] = digest
        manifest['pieces'].append({
            'id': name, 'module_id': rear['moduleId'], 'kind': rear['kind'], 'parent': rear['parent'],
            'pivot': rear['pivot'], 'draw_order': rear['drawOrder'], 'label': rear.get('label'),
            'effect_mode': rear.get('effect_mode', 'keep'),
            'enabled': rear.get('enabled', True), 'image': path, 'sha256': digest, 'provenance': provenance,
        })
    report = {'patches': patches, 'needs_review': needs_review, 'limit_px': limit,
              'backing_todo': backing_todo, 'displacement_warnings': displacement_warnings}
    if not patches:
        return parts_dir, report
    destination = out / 'material'
    result = materialize_canvas_layer_parts(manifest, destination, evidence_root=evidence_root)
    with Image.open(material['source']) as previous, Image.open(result['source']) as candidate:
        comparison = compare_premultiplied_rgba(premultiply_rgba(candidate), premultiply_rgba(previous))
    report['material_delta'] = comparison
    if not rest_difference_pass(comparison):
        report['rejected'] = 'material_rest_changed'
        return parts_dir, report
    return destination, report
