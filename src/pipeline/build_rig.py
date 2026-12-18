"""Generalized Spine 4.2.43 rig and harmonic idle animation builder.

Supports:
- `region` attachments and weighted `mesh` attachments (`grid_mesh`);
- weight recipes: `chain`, `linear_y`, `linear_x`, `limb`, `radial`, `planted`, and `contact_dist`
  (distance-based contact weights matching Erika v2's CONTACT_DIST so overlapping arm/hair/torso seams never slide);
- 1-bone and 2-bone IK constraints (auto-computing `bendPositive` when omitted);
- zero-at-start cubic-bezier 8s periodic loop + optional `twitch` + preset application + `gain`;
- outputs `<name>.spine.json`, 4px-padded `images/*.png`, and `rig-build-report.json`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter

from src.render.spine_runtime import Skeleton

from .presets import DEFAULT_DURATION, DEFAULT_FPS, DEFAULT_KEY_STEP, get_preset, resolve_preset_motion

SPINE_VERSION = "4.2.43"
REVISION = "portrait-spine-studio-v1"
PAD = 4
HARDWARE_WORLD_LIMIT_DEG = 2.0
HARDWARE_WORLD_LIMIT_PX = 6.0

# Islands below the separated_soft_islands 500px floor are residue, not cloth bodies.
CHAIN_ISLAND_MIN_AREA = 500


def _hardware_modules(contract):
    """Hardware pieces measured against rigid-body limits.

    Grip contact endpoints are NOT dragged into the hardware group: the hand
    or arm holding a weapon is a body part and keeps its normal body motion
    budget. Only pieces classified as hardware (weapons, armor pieces,
    devices) face the rigid-body measurement below. General-rig compilations
    tag every module with a partClass; contracts without the tag fall back
    to the role classification the compiler uses, so pre-partClass
    productions measure the same pieces."""
    controlled = {
        row["id"]
        for row in contract["modules"]
        if row.get("partClass") == "hardware"
        or ("partClass" not in row and row.get("role") in ("weapon", "armor"))
    }
    return {row["id"]: row for row in contract["modules"] if row["id"] in controlled}


def _attached_hardware_hosts(contract, modules, targets, runtime):
    """Resolve the host module each hardware piece is attached to.

    A hardware piece mounted on a moving host (a gripped weapon on the hand,
    armor strapped to the torso) is judged by its rotation residual against
    that host's bone instead of the absolute world rotation: when the host
    arm or torso swings naturally and the piece just follows, the piece did
    not deform or slip. Pieces whose host is itself hardware (stacked
    attachments) keep the absolute measurement."""
    host_of = {}
    for contact in contract.get("contacts", []):
        if contact.get("type") not in ("grip", "secondary_grip", "attachment"):
            continue
        a_mid, b_mid = contact["a"]["module"], contact["b"]["module"]
        piece_mid = b_mid if b_mid in targets else (a_mid if a_mid in targets else None)
        host_mid = a_mid if piece_mid == b_mid else b_mid
        if piece_mid is None or host_mid in targets:
            continue
        host_row = next((row for row in contract["modules"] if row["id"] == host_mid), None)
        if host_row is not None and host_row.get("bone") in runtime.by_name:
            host_of[piece_mid] = runtime.by_name[host_row["bone"]]
    return host_of


def hardware_world_violations(skeleton, contract, duration, fps, contours=None, *, pose_type=None):
    """Check baked rotation residuals and native-pixel travel, including ancestor motion."""
    modules = _hardware_modules(contract)
    if not modules:
        return []
    from .module_rig import articulated_grounded_hosts, integrated_sway_weapons

    by_id = {row['id']: row for row in contract['modules']}
    sway = integrated_sway_weapons(contract)
    articulated = articulated_grounded_hosts(contract, pose_type=pose_type)
    sway_hosts = {
        modules[mid].get('parent')
        for mid in sway
        if by_id.get(modules[mid].get('parent'), {}).get('partClass') != 'hardware'
    }
    runtime = Skeleton(skeleton)
    targets = {mid: runtime.by_name[module["bone"]] for mid, module in modules.items()}
    host_of = _attached_hardware_hosts(contract, modules, targets, runtime)
    runtime.apply("idle", 0.)
    rest = {mid: math.atan2(bone.c, bone.a) for mid, bone in targets.items()}
    host_rest = {mid: math.atan2(bone.c, bone.a) for mid, bone in host_of.items()}
    rest_matrix = {mid: bone.matrix().copy() for mid, bone in targets.items()}
    rest_inverse = {mid: np.linalg.inv(matrix[:, :2]) for mid, matrix in rest_matrix.items()}
    # Pieces with a resolved host are measured inside the host frame: at rest,
    # where every contour and grip point sits relative to the host bone. The
    # host's own natural swing then cancels out of both rotation and travel,
    # while independent piece motion stays fully measured.
    host_rest_frame = {mid: bone.matrix().copy() for mid, bone in host_of.items()}
    host_rest_frame_inv = {mid: np.linalg.inv(matrix[:, :2]) for mid, matrix in host_rest_frame.items()}
    # A planted two-leg stance shifts the entire held group with the torso.
    # Its own grip travel remains bounded relative to the declared host.
    host_local_grip = {}
    for mid in sway:
        if modules[mid].get('parent') in (articulated | sway_hosts):
            host = targets[mid].parent
            matrix = host.matrix()
            host_local_grip[mid] = np.linalg.solve(matrix[:, :2], rest_matrix[mid][:, 2] - matrix[:, 2])
    contours = contours or {}
    points = []
    for name, item in contours.items():
        # Contours of pieces outside the hardware measurement set are a legacy
        # recording artifact: the grip-endpoint over-inclusion wrote hulls for
        # body parts that were never meant to face rigid travel caps. The
        # same boundary the rotation and distortion checks use applies here.
        if item["module"] not in modules:
            continue
        bone = runtime.by_name[item["bone"]]
        origin = bone.matrix()
        world = np.asarray(item["world"])
        local = np.linalg.solve(origin[:, :2], (world - origin[:, 2]).T).T
        points.append((item["module"], bone, local, world))
    angles, travel, distortion = {}, {}, {}
    for index in range(1, math.ceil(duration * fps * 4) + 1):
        time = min(duration, index / (fps * 4))
        runtime.apply("idle", time)
        for mid, bone in targets.items():
            host_bone = host_of.get(mid)
            if host_bone is not None:
                # Residual rotation against the host this piece is attached to:
                # the host's own swing cancels out, independent piece rotation does not.
                piece_delta = math.remainder(math.degrees(math.atan2(bone.c, bone.a) - rest[mid]), 360.)
                host_delta = math.remainder(math.degrees(math.atan2(host_bone.c, host_bone.a) - host_rest[mid]), 360.)
                angle = abs(math.remainder(piece_delta - host_delta, 360.))
            else:
                angle = abs(math.remainder(math.degrees(math.atan2(bone.c, bone.a) - rest[mid]), 360.))
            if angle > HARDWARE_WORLD_LIMIT_DEG + 1e-6 and angle > angles.get(mid, (0., 0.))[0]:
                angles[mid] = (angle, time)
            matrix = bone.matrix()
            relative = matrix[:, :2] @ rest_inverse[mid]
            error = float(np.max(np.abs(relative.T @ relative - np.eye(2))))
            if error > 1e-5 or np.linalg.det(relative) <= 0:
                distortion.setdefault(mid, time)
            if mid in sway:
                # Angular arc travel grows with the weapon length. Its grip pivot
                # still obeys the same translation limit as other rigid hardware.
                grip_reference = rest_matrix[mid][:, 2]
                if mid in host_local_grip:
                    host_matrix = bone.parent.matrix()
                    grip_reference = host_matrix[:, :2] @ host_local_grip[mid] + host_matrix[:, 2]
                distance = float(np.linalg.norm(matrix[:, 2] - grip_reference))
                if distance > HARDWARE_WORLD_LIMIT_PX + 1e-6 and distance > travel.get(mid, (0., 0.))[0]:
                    travel[mid] = distance, time
        for mid, bone, local, world in points:
            if mid in sway or (mid in (articulated | sway_hosts)
                               and by_id.get(mid, {}).get('partClass') != 'hardware'):
                continue
            matrix = bone.matrix()
            absolute = local @ matrix[:, :2].T + matrix[:, 2]
            host_bone = host_of.get(mid)
            if host_bone is not None:
                # Host-frame residual travel: the contour points as seen from
                # the host bone now versus at rest. Carried motion cancels;
                # independent drift or slip is what remains.
                rest_positions = world
                rest_hosted = (rest_positions - host_rest_frame[mid][:, 2]) @ host_rest_frame_inv[mid].T
                now_matrix = host_bone.matrix()
                now_world = rest_hosted @ now_matrix[:, :2].T + now_matrix[:, 2]
                residual = np.linalg.norm(absolute - now_world, axis=1).max()
                distance = float(residual)
            else:
                distance = float(np.linalg.norm(absolute - world, axis=1).max())
            if distance > HARDWARE_WORLD_LIMIT_PX + 1e-6 and distance > travel.get(mid, (0., 0.))[0]:
                travel[mid] = (distance, time)
    return ([{"module": mid, "deformation": True, "time": time} for mid, time in distortion.items()] +
            [{"module": mid, "degrees": round(angle, 6), "time": time}
             for mid, (angle, time) in angles.items()] +
            [{"module": mid, "pixels": round(distance, 6), "time": time}
             for mid, (distance, time) in travel.items()])


def _limit_hardware_travel(skeleton, modules, violations):
    """Scale the baked offsets of hardware drivers and their actual ancestors."""
    bones = {row["name"]: row.get("parent") for row in skeleton["bones"]}
    tracks = skeleton["animations"]["idle"]["bones"]
    ratios = {}
    for issue in violations:
        if "pixels" not in issue:
            continue
        ratio = .98 * HARDWARE_WORLD_LIMIT_PX / issue["pixels"]
        bone = modules[issue["module"]]["bone"]
        while bone is not None:
            ratios[bone] = min(ratios.get(bone, 1.), ratio)
            bone = bones[bone]
    for bone, ratio in ratios.items():
        for kind, keys in tracks.get(bone, {}).items():
            fields = {"rotate": ("value",), "translate": ("x", "y"),
                      "scale": ("x", "y")}.get(kind, ())
            neutral = 1. if kind == "scale" else 0.
            for key in keys:
                for index, field in enumerate(fields):
                    key[field] = neutral + ratio * (key[field] - neutral)
                    curve = key.get("curve")
                    if isinstance(curve, list):
                        for control in (index * 4 + 1, index * 4 + 3):
                            curve[control] = neutral + ratio * (curve[control] - neutral)


def _bake_grips_with_hardware_limits(skel, module_contract, duration, fps, hardware_contours, *, pose_type=None):
    from src.gates.contact_motion import bake_two_hand_grip, two_hand_grips
    grips = two_hand_grips(module_contract.get("contacts", []))
    general = module_contract.get("generalRig")
    hardware_modules = _hardware_modules(module_contract) if general else {}
    base = skel
    for attempt in range(4):
        skel = base
        grip_failures = []
        for grip in grips:
            candidate = bake_two_hand_grip(skel, module_contract["modules"], grip, duration)
            if candidate is None:
                grip_failures.append(list(grip))
            else:
                skel = candidate
        violations = (hardware_world_violations(skel, module_contract, duration, fps, hardware_contours, pose_type=pose_type)
                      if general else [])
        if not violations:
            break
        first = violations[0]
        if "pixels" not in first or attempt == 3:
            from src.studio.vision_schema import VisionReviewRequired
            error = VisionReviewRequired(
                f"硬件或握持组 {first['module']} 在 {first['time']:.3f}s 超过世界角度或轮廓位移上限。")
            error.code = ("HARDWARE_WORLD_DEFORMATION" if "deformation" in first else
                          "HARDWARE_WORLD_ROTATION" if "degrees" in first else "HARDWARE_WORLD_TRAVEL")
            error.details = {"violations": violations}
            raise error
        base = copy.deepcopy(base)
        _limit_hardware_travel(base, hardware_modules, violations)
    return skel, grip_failures


def smoothstep(a: float, b: float, v: np.ndarray) -> np.ndarray:
    if abs(b - a) < 1e-12:
        return (v >= b).astype(np.float64)
    u = np.clip((v - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pad_image(src_png: Path, dst_png: Path, pad: int = PAD) -> np.ndarray:
    im = np.asarray(Image.open(src_png).convert("RGBA"), dtype=np.uint8)
    out = np.zeros((im.shape[0] + 2 * pad, im.shape[1] + 2 * pad, 4), dtype=np.uint8)
    out[pad:-pad, pad:-pad] = im
    out[out[..., 3] == 0] = 0
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(dst_png, optimize=True)
    return out


def resample_polyline(pts: Sequence[Sequence[float]], count: int) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 2:
        raise ValueError("Chain polyline must have at least 2 points")
    if count == len(arr) - 1:
        return arr
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return np.repeat(arr[:1], count + 1, axis=0)
    q = np.linspace(0.0, s[-1], count + 1)
    return np.stack([np.interp(q, s, arr[:, 0]), np.interp(q, s, arr[:, 1])], axis=1)


def grid_mesh(img: np.ndarray, bbox_pad: Tuple[float, float], cell: int = 18) -> Tuple[np.ndarray, np.ndarray, List[int], int]:
    """Regular grid mesh over padded RGBA image: perimeter hull first, then interior, triangles where alpha > 0."""
    h, w = img.shape[:2]
    nx = max(1, int(round(w / float(cell))))
    ny = max(1, int(round(h / float(cell))))
    xs = np.linspace(0.0, float(w), nx + 1)
    ys = np.linspace(0.0, float(h), ny + 1)
    perim = (
        [(i, 0) for i in range(nx)]
        + [(nx, j) for j in range(ny)]
        + [(i, ny) for i in range(nx, 0, -1)]
        + [(0, j) for j in range(ny, 0, -1)]
    )
    interior = [(i, j) for j in range(1, ny) for i in range(1, nx)]
    order = perim + interior
    index = {ij: k for k, ij in enumerate(order)}
    a = img[..., 3] > 0
    tris: List[int] = []
    for j in range(ny):
        for i in range(nx):
            x0, x1 = int(math.floor(xs[i])), int(math.ceil(xs[i + 1]))
            y0, y1 = int(math.floor(ys[j])), int(math.ceil(ys[j + 1]))
            if not a[max(0, y0 - 1) : y1 + 1, max(0, x0 - 1) : x1 + 1].any():
                continue
            v00, v10, v11, v01 = index[(i, j)], index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]
            if (i + j) % 2 == 0:
                tris.extend([v00, v10, v11, v00, v11, v01])
            else:
                tris.extend([v00, v10, v01, v10, v11, v01])
    if not tris:
        # Fallback: include full quad so slot always has valid geometry
        v00, v10, v11, v01 = index[(0, 0)], index[(nx, 0)], index[(nx, ny)], index[(0, ny)]
        tris = [v00, v10, v11, v00, v11, v01]
    uv = np.array([[xs[i] / w, ys[j] / h] for i, j in order], dtype=np.float64)
    canvas = np.array([[bbox_pad[0] + xs[i], bbox_pad[1] + ys[j]] for i, j in order], dtype=np.float64)
    return canvas, uv, tris, len(perim)


def build_contact_distance_field(parts_dir: Path, part_meta: Dict[str, Any], canvas_w: int, canvas_h: int, max_dist: int = 64) -> Callable[[np.ndarray], np.ndarray]:
    """Compute Chebyshev distance transform (0..max_dist) from a part's opaque pixels (alpha >= 128)."""
    a = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    x, y, w, h = part_meta["bbox"]
    im_a = np.asarray(Image.open(parts_dir / part_meta["image"]).convert("RGBA"), dtype=np.uint8)[..., 3]
    a[y : y + h, x : x + w] = im_a
    mask = a >= 128
    d = np.full(mask.shape, float(max_dist), dtype=np.float32)
    d[mask] = 0.0
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    for k in range(1, max_dist + 1):
        im = im.filter(ImageFilter.MaxFilter(3))
        take = (np.asarray(im) > 0) & (d == float(max_dist))
        if not take.any():
            break
        d[take] = float(k)

    def query(P: np.ndarray) -> np.ndarray:
        yy = np.clip(np.rint(P[:, 1]).astype(np.int64), 0, canvas_h - 1)
        xx = np.clip(np.rint(P[:, 0]).astype(np.int64), 0, canvas_w - 1)
        return d[yy, xx].astype(np.float64)

    return query


def build_overlap_pin_field(
    parts_dir: Path,
    cloth_meta: Dict[str, Any],
    rear_metas: List[Dict[str, Any]],
    canvas_w: int,
    canvas_h: int,
    *,
    cover_px: int = 48,
    falloff_px: int = 160,
) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Lateral pin factor for cloth overlapping rigid rear pieces.

    Cloth that covers rear material (or unpainted rear-empty space in the
    immediate vicinity of rear material) is physically sandwiched against the
    rear: when the bone chain rotates it by the same amount as the free end,
    the overlap edge slides tangentially and opens wide transparent cracks,
    because nothing underneath was ever painted (depth to the nearest visible
    donor measured 130-350px on cape/coat overlaps — far beyond any backing
    envelope). Vertices near the overlap boundary must therefore ride the
    parent driver bone so the pinned side moves with the body, while the
    free side keeps full chain weighting. The returned callable maps vertex
    positions to a pin factor in [0, 1]: 1 inside the overlap cover zone,
    decaying smoothly to 0 across `falloff_px` beyond it. Returns None when
    there is no significant overlap."""
    import cv2 as _cv2

    rear_union = np.zeros((canvas_h, canvas_w), dtype=bool)
    for meta in rear_metas:
        x, y, w, h = meta["bbox"]
        im_a = np.asarray(Image.open(parts_dir / meta["image"]).convert("RGBA"), dtype=np.uint8)[..., 3]
        region = np.zeros((canvas_h, canvas_w), dtype=bool)
        x1, y1 = min(canvas_w, x + w), min(canvas_h, y + h)
        if x1 <= x or y1 <= y:
            continue
        region[y:y1, x:x1] = im_a[: y1 - y, : x1 - x] >= 128
        rear_union |= region
    if not rear_union.any():
        return None
    x, y, w, h = cloth_meta["bbox"]
    cloth_a = np.asarray(Image.open(parts_dir / cloth_meta["image"]).convert("RGBA"), dtype=np.uint8)[..., 3]
    cloth = np.zeros((canvas_h, canvas_w), dtype=bool)
    x1, y1 = min(canvas_w, x + w), min(canvas_h, y + h)
    cloth[y:y1, x:x1] = cloth_a[: y1 - y, : x1 - x] >= 128
    if not cloth.any():
        return None
    kernel = np.ones((3, 3), np.uint8)
    # Cover zone: cloth pixels within cover_px of opaque rear material,
    # dilated by the mesh cell scale so boundary vertices fall inside.
    near_rear = _cv2.dilate(rear_union.astype(np.uint8), kernel,
                            iterations=max(1, int(math.ceil(cover_px)))).astype(bool)
    zone = cloth & near_rear
    if zone.sum() < 256:
        return None
    # Distance from the zone boundary outside the zone drives the falloff.
    inv = (~zone).astype(np.uint8)
    dist = _cv2.distanceTransform(inv, _cv2.DIST_L2, _cv2.DIST_MASK_PRECISE).astype(np.float64)

    def query(P: np.ndarray) -> np.ndarray:
        yy = np.clip(np.rint(P[:, 1]).astype(np.int64), 0, canvas_h - 1)
        xx = np.clip(np.rint(P[:, 0]).astype(np.int64), 0, canvas_w - 1)
        d = dist[yy, xx]
        # Inside the zone d == 0 → pin 1; outside, smoothstep decay over falloff.
        return 1.0 - smoothstep(0.0, float(falloff_px), d)

    return query


def chain_s_projection(P: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Arc-length coordinate of every vertex's nearest point on the chain polyline.

    Negative values sit before the root, values beyond the chain length past
    the tip: the first/last segment axes extend infinitely, so cloth hanging
    past the tip still receives a monotonically increasing parameter."""
    J = np.asarray(joints, dtype=np.float64)
    n = len(J) - 1
    seg = np.diff(J, axis=0)
    L = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    best_d = np.full(len(P), np.inf, dtype=np.float64)
    s_par = np.zeros(len(P), dtype=np.float64)
    for i in range(n):
        d = seg[i] / L[i]
        rel = P - J[i]
        t = rel @ d
        lo = -np.inf if i == 0 else 0.0
        hi = np.inf if i == n - 1 else L[i]
        tc = np.clip(t, lo, hi)
        q = J[i] + tc[:, None] * d
        dist = np.linalg.norm(P - q, axis=1)
        take = dist < best_d
        best_d[take] = dist[take]
        s_par[take] = cum[i] + tc[take]
    return s_par


def chain_s_field(mask: np.ndarray, joints: np.ndarray) -> Optional[np.ndarray]:
    """Cloth-surface arc-length field with boundary continuity across occlusion gaps.

    A pure Euclidean projection of each pixel onto the chain misplaces cloth
    islands the original art hides behind occluders. Where the chain bends or
    ends, cloth continuing past the occlusion projects onto a constant chain
    point: the island's parameters clamp flat and its vertices freeze while
    the main body of the same cloth sways. Two rules repair the frame,
    conservatively:
    - clamped islands (the flatness is itself proof the projection is wrong:
    real cloth never has zero parameter variance) continue downstream across
    the occlusion gap, extending the near rim's parameter by the gap width —
    the monotonic downstream direction is intrinsic to arc length;
    - free islands whose own Euclidean parameterization already marches in
    the continuation direction (checked against the inward-measured
    directional derivative of the projection foot) keep their frame, only
    re-anchored to exact rim continuity.
    Everything else — single-island cloth, ambiguous contacts, frames that
    already match — stays bit-identical to the legacy projection."""
    try:
        import cv2
    except ImportError:
        return None
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    coords = np.stack([xs + .5, ys + .5], axis=1)
    s_euclid = chain_s_projection(coords, joints)
    field = np.full(mask.shape, np.nan, dtype=np.float64)
    field[ys, xs] = s_euclid
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    if count <= 2:
        return field
    sizes = [(int((labels == i).sum()), i) for i in range(1, count)]
    # Tiny antialiasing fragments (stray alpha specks along the rim) are not
    # occlusion-separated cloth: below the same 500px floor the
    # separated_soft_islands probe uses, they keep the Euclidean frame and,
    # more importantly, must not activate the corrected query for the whole
    # part — otherwise a single-island cloth would stop being bit-identical.
    qualifying = [(size, island) for size, island in sizes if size >= CHAIN_ISLAND_MIN_AREA]
    if not qualifying:
        return field
    main = max(qualifying)[1]
    if len(qualifying) == 1:
        return field
    fragment_mask = np.zeros_like(mask)
    for size, island in sizes:
        if size < CHAIN_ISLAND_MIN_AREA:
            fragment_mask |= (labels == island)
            labels[labels == island] = main
    interior = (labels == main)
    if interior.sum() < 9:
        return field
    depth_in = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 3)
    cloth = np.isfinite(field)
    height, width = mask.shape
    for size, island in sorted((s, i) for s, i in qualifying if i != main):
        iy, ix = np.nonzero(labels == island)
        own = field[iy, ix]
        clamped = float(np.ptp(own)) < max(4.0, 0.02 * float(np.linalg.norm(np.diff(
            np.asarray(joints, dtype=np.float64), axis=0), axis=1).sum()))
        # Fragments never anchor propagation: a stray alpha speck is not cloth
        # surface, and letting it serve as the near rim would shift a real
        # island's frame by accident of antialiasing noise. They keep their
        # Euclidean parameters and stay out of `rest` entirely.
        rest = cloth & (labels != island) & ~fragment_mask
        if not rest.any():
            continue
        _, nearest_r = cv2.distanceTransformWithLabels((~rest).astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
        rrows, rcols = np.nonzero(rest)
        eroded_i = cv2.erode((labels == island).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        boundary = (labels == island) & ~eroded_i
        if not boundary.any():
            boundary = labels == island
        by, bx = np.nonzero(boundary)
        deltas = []
        weights = []
        for py, px in zip(by, bx):
            idx = nearest_r[py, px] - 1
            if idx < 0 or idx >= len(rrows):
                continue
            sy, sx = int(rrows[idx]), int(rcols[idx])
            if not np.isfinite(field[sy, sx]):
                continue
            gap = math.hypot(px - sx, py - sy)
            if gap < 1.5:
                continue
            ux, uy = (px - sx) / gap, (py - sy) / gap
            rim_s = float(field[sy, sx])
            if clamped:
                # Arc length grows downstream along the cloth. The island
                # continues under the occluder, so its rim parameter extends
                # the near rim by the crossing span. Where the near rim is
                # itself clamped flat (chain corner) the inward derivative is
                # unmeasurable and the physical best estimate is still the
                # downstream span.
                continued = rim_s + gap
            else:
                sample = 6.0
                xi = int(round(sx - ux * sample))
                yi = int(round(sy - uy * sample))
                if not (0 <= xi < width and 0 <= yi < height and interior[yi, xi] and depth_in[yi, xi] >= 1.0):
                    continue
                inner = float(field[yi, xi])
                along = ux * (sx - xi) + uy * (sy - yi)
                if along <= 1.0:
                    continue
                rate = (rim_s - inner) / along
                if abs(rate) > 2.0:
                    continue
                # Rim continuity only: a free island already carries its own
                # interior parameterization, so the crossing contributes no
                # span estimate, just the anchor.
                continued = rim_s + rate * gap
            deltas.append(continued - float(field[py, px]))
            weights.append(1.0 / gap)
        if len(deltas) < 3:
            continue
        # One cloth is one parameter frame: the occlusion continuation is a
        # rigid shift of the island's own Euclidean parameterization, not a
        # per-pixel overwrite. Close rim contacts dominate the weighted
        # median; wide lateral contacts are down-weighted by distance.
        order = np.argsort(deltas)
        deltas = np.asarray(deltas, dtype=float)[order]
        weights = np.asarray(weights, dtype=float)[order]
        cumulative = np.cumsum(weights)
        shift = float(deltas[np.searchsorted(cumulative, cumulative[-1] / 2.0)])
        if abs(shift) < 1e-9:
            continue
        for py, px in zip(iy, ix):
            field[py, px] = field[py, px] + shift
    return field


def chain_weights(P: np.ndarray, joints: np.ndarray, s_field=None, s_query=None) -> Tuple[np.ndarray, np.ndarray]:
    """Per-vertex weights along a bone chain (column 0 = parent anchor, columns 1..N = chain links).

    `s_query` optionally supplies per-vertex arc-length coordinates from
    chain_s_field (mask-continuity corrected); when omitted every vertex uses
    the plain Euclidean projection, exactly as before."""
    J = np.asarray(joints, dtype=np.float64)
    n = len(J) - 1
    seg = np.diff(J, axis=0)
    L = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    if s_query is not None:
        s_par = np.asarray(s_query, dtype=np.float64)
        # best_d is only diagnostic: keep the Euclidean distance for callers.
        best_d = np.full(len(P), np.inf, dtype=np.float64)
        for i in range(n):
            d = seg[i] / L[i]
            rel = P - J[i]
            t = rel @ d
            hi = np.inf if i == n - 1 else L[i]
            lo = -np.inf if i == 0 else 0.0
            q = J[i] + np.clip(t, lo, hi)[:, None] * d
            dist = np.linalg.norm(P - q, axis=1)
            take = dist < best_d
            best_d[take] = dist[take]
    else:
        s_par = chain_s_projection(P, joints)
        best_d = np.full(len(P), np.inf, dtype=np.float64)
        for i in range(n):
            d = seg[i] / L[i]
            rel = P - J[i]
            t = rel @ d
            lo = -np.inf if i == 0 else 0.0
            hi = np.inf if i == n - 1 else L[i]
            q = J[i] + np.clip(t, lo, hi)[:, None] * d
            dist = np.linalg.norm(P - q, axis=1)
            take = dist < best_d
            best_d[take] = dist[take]
    r = 0.35 * float(L.min())
    Wt = np.zeros((len(P), n + 1), dtype=np.float64)
    edges = np.concatenate([[0.0], cum[1:-1]])
    for i in range(n + 1):
        if i == 0:
            Wt[:, i] = 1.0
        else:
            start = float(edges[i - 1])
            Wt[:, i] = smoothstep(start - r, start + r, s_par)
    out = np.zeros_like(Wt)
    for i in range(n + 1):
        out[:, i] = Wt[:, i] - (Wt[:, i + 1] if i + 1 <= n else 0.0)
    return np.clip(out, 0.0, 1.0), best_d


def _sparse_weights(cols: List[np.ndarray], names: List[str], max_influences: int = 4) -> List[List[Tuple[str, float]]]:
    """Normalize and keep top-K weights per vertex with exact partition of unity."""
    mat = np.stack(cols, axis=1)
    mat = np.clip(mat, 0.0, 1.0)
    out: List[List[Tuple[str, float]]] = []
    for k in range(len(mat)):
        # Merge duplicate bone names if any
        merged: Dict[str, float] = {}
        for j, nm in enumerate(names):
            v = float(mat[k, j])
            if v > 1e-6:
                merged[nm] = merged.get(nm, 0.0) + v
        if not merged:
            merged[names[0]] = 1.0
        top = sorted(merged.items(), key=lambda kv: -kv[1])[:max_influences]
        total = sum(v for _, v in top)
        if total <= 1e-12:
            out.append([(top[0][0], 1.0)])
            continue
        ws = [round(v / total, 5) for _, v in top]
        ws[0] = round(1.0 - sum(ws[1:]), 5)
        out.append([(nm, float(w)) for (nm, _), w in zip(top, ws) if w > 0.0])
    return out


def chain_continuity_query(parts_dir: Path, part_meta: Dict[str, Any], joints: np.ndarray,
                           canvas_w: int, canvas_h: int) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Per-vertex cloth arc-length query honouring boundary continuity across occlusion gaps.

    Builds the corrected s field once over the part's opaque mask and returns
    a vertex-position lookup. Vertices outside the mask (mesh hull padding)
    fall back to the nearest cloth pixel's corrected value when there is one,
    so island edge weights stay consistent with the visible surface. Returns
    None when no multi-island correction applies or OpenCV is unavailable, in
    which case weighting keeps the plain Euclidean projection bit-identical."""
    x, y, w, h = part_meta["bbox"]
    im_a = np.asarray(Image.open(parts_dir / part_meta["image"]).convert("RGBA"), dtype=np.uint8)[..., 3]
    if not im_a.size:
        return None
    mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    x1, y1 = min(canvas_w, x + w), min(canvas_h, y + h)
    if x1 <= x or y1 <= y:
        return None
    mask[y:y1, x:x1] = im_a[: y1 - y, : x1 - x] >= 120
    if not mask.any():
        return None
    field = chain_s_field(mask, joints)
    if field is None:
        return None
    ys, xs = np.nonzero(mask)
    coords = np.stack([xs + .5, ys + .5], axis=1)
    base = chain_s_projection(coords, joints)
    cloth_values = field[ys, xs]
    changed = np.isfinite(cloth_values) & (np.abs(cloth_values - base) > 1e-9)
    if not changed.any():
        return None
    try:
        import cv2
        _, nearest = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
        seed_y, seed_x = ys[nearest - 1], xs[nearest - 1]
    except ImportError:
        seed_y = seed_x = None

    def query(P: np.ndarray) -> Optional[np.ndarray]:
        yy = np.clip(np.rint(P[:, 1]).astype(np.int64), 0, canvas_h - 1)
        xx = np.clip(np.rint(P[:, 0]).astype(np.int64), 0, canvas_w - 1)
        inside = mask[yy, xx]
        values = np.full(len(P), np.nan, dtype=np.float64)
        values[inside] = field[yy[inside], xx[inside]]
        missing = ~np.isfinite(values)
        if missing.any() and seed_y is not None:
            sy, sx = seed_y[yy[missing], xx[missing]], seed_x[yy[missing], xx[missing]]
            values[missing] = field[sy, sx]
        if not np.isfinite(values).all():
            return None
        return values

    return query


def _compute_mesh_weights(
    recipe: Dict[str, Any],
    P: np.ndarray,
    bone_pos_canvas: Dict[str, np.ndarray],
    chains_info: Dict[str, Dict[str, Any]],
    contact_fields: Dict[str, Callable[[np.ndarray], np.ndarray]],
    pin_query: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    s_query: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
) -> Tuple[List[List[Tuple[str, float]]], str]:
    """Compute per-vertex bone weights for a mesh recipe + optional `contact_overrides`."""
    rtype = recipe["recipe"]
    x, y = P[:, 0], P[:, 1]
    cols: List[np.ndarray]
    names: List[str]
    slot_bone: str

    if rtype == "rigid":
        names = [recipe["bone"]]
        cols = [np.ones(len(P), dtype=np.float64)]
        slot_bone = recipe["bone"]
    elif rtype == "chain":
        cname = recipe["chain"]
        cinfo = chains_info[cname]
        s_values = s_query(P) if s_query is not None else None
        w, _ = chain_weights(P, cinfo["joints"], s_query=s_values)
        names = [cinfo["parent"]] + list(cinfo["bones"])
        if pin_query is not None:
            # Overlap pinning: cloth vertices near the rest overlap boundary
            # consolidate weight onto the parent driver bone so the pinned
            # side rides the body instead of sliding tangentially across
            # unpainted rear space. The free side keeps full chain weighting.
            pin = np.clip(pin_query(P), 0.0, 1.0)
            w = w.copy()
            w[:, 1:] = w[:, 1:] * (1.0 - pin)[:, None]
            w[:, 0] = 1.0 - w[:, 1:].sum(axis=1)
        cols = [w[:, i] for i in range(w.shape[1])]
        slot_bone = recipe.get("slot_bone", cinfo["parent"])
    elif rtype in ("linear_y", "linear_x"):
        coord = y if rtype == "linear_y" else x
        bones = list(recipe["bones"])
        ranges = list(recipe["ranges"])  # len == len(bones) - 1, each [a, b]
        if len(bones) < 2 or len(ranges) != len(bones) - 1:
            raise ValueError(f"{rtype} requires N>=2 bones and N-1 ranges")
        cum_on = [np.ones(len(P), dtype=np.float64)]
        for a, b in ranges:
            cum_on.append(smoothstep(float(a), float(b), coord))
        cols = [np.clip(cum_on[i] - (cum_on[i + 1] if i + 1 < len(cum_on) else 0.0), 0.0, 1.0) for i in range(len(bones))]
        names = bones
        slot_bone = recipe.get("slot_bone", bones[0])
    elif rtype == "limb":
        start_bone = recipe["start_bone"]
        mid_bone = recipe["mid_bone"]
        end_bone = recipe.get("end_bone")
        p0 = bone_pos_canvas[mid_bone]
        p1 = bone_pos_canvas[end_bone] if end_bone else (p0 + np.array([0.0, 100.0]))
        axis = p1 - p0
        denom = max(float(np.sum(axis ** 2)), 1e-9)
        f = np.clip(((P - p0) @ axis) / denom, 0.0, 1.0)
        u0, u1 = recipe.get("root_blend", [0.0, 0.30])
        v0, v1 = recipe.get("tip_blend", [0.55, 0.95])
        u = smoothstep(float(u0), float(u1), f)
        if end_bone:
            v = smoothstep(float(v0), float(v1), f)
            cols = [1.0 - u, u * (1.0 - v), u * v]
            names = [start_bone, mid_bone, end_bone]
        else:
            cols = [1.0 - u, u]
            names = [start_bone, mid_bone]
        slot_bone = recipe.get("slot_bone", mid_bone)
    elif rtype == "dual_limb":
        # Two-branch limb weighting (e.g. left & right legs sharing one `legs` slot)
        root_bone = recipe["root_bone"]
        branches = recipe["branches"]  # list of {mid_bone, end_bone}
        names = [root_bone]
        cols = [np.zeros(len(P), dtype=np.float64)]
        dists = []
        per_branch_t = []
        for br in branches:
            mb = br["mid_bone"]
            eb = br.get("end_bone")
            p0 = bone_pos_canvas[mb]
            p1 = bone_pos_canvas[eb] if eb else (p0 + np.array([0.0, 100.0]))
            axis = p1 - p0
            denom = max(float(np.sum(axis ** 2)), 1e-9)
            t = np.clip(((P - p0) @ axis) / denom, 0.0, 1.0)
            proj = p0 + t[:, None] * axis
            dists.append(np.linalg.norm(P - proj, axis=1))
            per_branch_t.append((mb, eb, t))
        # Soft nearest-branch assignment (sharp enough to prevent cross-leg bleed, smooth at crotch)
        d_stack = np.stack(dists, axis=1)
        scale_d = max(12.0, float(np.percentile(d_stack, 25)) * 0.35)
        inv_w = np.exp(-d_stack / scale_d)
        inv_w /= np.maximum(inv_w.sum(axis=1, keepdims=True), 1e-9)
        u0, u1 = recipe.get("root_blend", [0.0, 0.25])
        v0, v1 = recipe.get("tip_blend", [0.45, 0.85])
        root_acc = np.zeros(len(P), dtype=np.float64)
        for bi, (mb, eb, t) in enumerate(per_branch_t):
            bw_b = inv_w[:, bi]
            u = smoothstep(float(u0), float(u1), t)
            root_acc += bw_b * (1.0 - u)
            if eb:
                v = smoothstep(float(v0), float(v1), t)
                cols.append(bw_b * u * (1.0 - v))
                names.append(mb)
                cols.append(bw_b * u * v)
                names.append(eb)
            else:
                cols.append(bw_b * u)
                names.append(mb)
        cols[0] = root_acc
        slot_bone = recipe.get("slot_bone", root_bone)
    elif rtype == "radial":
        base_bone = recipe["base_bone"]
        centers = recipe["centers"]  # list of {bone, pos?, r_in, r_out}
        ws_list: List[np.ndarray] = []
        cnames: List[str] = []
        for c in centers:
            bn = c["bone"]
            pos = np.asarray(c["pos"], dtype=np.float64) if "pos" in c else bone_pos_canvas[bn]
            dist = np.linalg.norm(P - pos, axis=1)
            ws_list.append(1.0 - smoothstep(float(c["r_in"]), float(c["r_out"]), dist))
            cnames.append(bn)
        s = sum(ws_list)
        scale = np.where(s > 1.0, 1.0 / np.maximum(s, 1e-9), 1.0)
        ws_list = [w * scale for w in ws_list]
        base_w = np.clip(1.0 - sum(ws_list), 0.0, 1.0)
        cols = [base_w] + ws_list
        names = [base_bone] + cnames
        slot_bone = recipe.get("slot_bone", base_bone)
    elif rtype == "planted":
        # Grounded long weapon: the sway driver rotates around its grip pivot while a
        # static plant bone at the ground tip holds the contact end in place. The pin
        # lives purely in vertex weights, so baking or calibration scaling of the
        # driver motion can never lift or slide the tip.
        driver = recipe["bone"]
        plant_bone = recipe["plant_bone"]
        pivot = np.asarray(recipe["pivot"], dtype=np.float64)
        tip = np.asarray(recipe["tip"], dtype=np.float64)
        axis = tip - pivot
        length = float(np.linalg.norm(axis))
        if length < 32.0:
            raise ValueError("planted weapon requires a shaft length of at least 32px")
        u0, u1 = recipe.get("blend", [0.5, 0.9])
        f = np.clip(((P - pivot) @ axis) / (length * length), 0.0, 1.0)
        u = smoothstep(float(u0), float(u1), f)
        cols = [1.0 - u, u]
        names = [driver, plant_bone]
        slot_bone = recipe.get("slot_bone", driver)
    elif rtype == "contact_dist":
        base_bone = recipe["base_bone"]
        contacts = recipe["contacts"]  # list of {part, bone, d_in, d_out}
        cols = [np.ones(len(P), dtype=np.float64)]
        names = [base_bone]
        for ct in contacts:
            q = 1.0 - smoothstep(float(ct["d_in"]), float(ct["d_out"]), contact_fields[ct["part"]](P))
            cols = [c * (1.0 - q) for c in cols] + [q]
            names.append(ct["bone"])
        slot_bone = recipe.get("slot_bone", base_bone)
    else:
        raise ValueError(f"Unsupported mesh weight recipe: {rtype!r}")

    # Optional contact_dist overrides composable on top of ANY mesh recipe
    for ct in recipe.get("contact_overrides", ()):
        q = 1.0 - smoothstep(float(ct["d_in"]), float(ct["d_out"]), contact_fields[ct["part"]](P))
        if "y_min" in ct and "y_max" in ct:
            q = q * smoothstep(float(ct["y_min"]), float(ct["y_max"]), y)
        cols = [c * (1.0 - q) for c in cols] + [q]
        names.append(ct["bone"])

    return _sparse_weights(cols, names), slot_bone


def harmonic(spec: Sequence[Tuple[float, int, float]], t: float, duration: float, gain: float = 1.0, deriv: bool = False) -> float:
    w = 2.0 * math.pi / duration
    if deriv:
        return sum(a * gain * k * w * math.cos(k * w * t - ph) for a, k, ph in spec)
    return sum(a * gain * (math.sin(k * w * t - ph) - math.sin(-ph)) for a, k, ph in spec)


def twitch_val(t: float, start: float, amp: float, gain: float = 1.0) -> float:
    up, down = 0.25, 0.80
    a = amp * gain
    if start <= t < start + up:
        u = (t - start) / up
        return a * u * u * (3.0 - 2.0 * u)
    if start + up <= t < start + up + down:
        u = (t - start - up) / down
        return a * (1.0 - u * u * (3.0 - 2.0 * u))
    return 0.0


def _fn_from(
    spec: Optional[Sequence[Tuple[float, int, float]]],
    duration: float,
    gain: float,
    offset: float = 0.0,
    twitch_spec: Optional[Tuple[float, float]] = None,
) -> Callable[[float, bool], float]:
    def f(t: float, deriv: bool = False) -> float:
        v = harmonic(spec, t, duration, gain, deriv=deriv) if spec else 0.0
        if twitch_spec is not None:
            st, amp = float(twitch_spec[0]), float(twitch_spec[1])
            if deriv:
                h = 1e-4
                v += (twitch_val(t + h, st, amp, gain) - twitch_val(t - h, st, amp, gain)) / (2.0 * h)
            else:
                v += twitch_val(t, st, amp, gain)
        return v + (0.0 if deriv else offset)

    return f


def _keyframes(fn: Callable[[float, bool], float], duration: float, key_step: float, extra_times: Sequence[float] = ()) -> Tuple[List[float], List[float], List[float]]:
    n_steps = int(round(duration / key_step))
    base_times = [round(i * key_step, 4) for i in range(n_steps + 1)]
    if base_times[-1] != round(duration, 4):
        base_times.append(round(duration, 4))
    times = sorted(set(base_times) | {round(t, 4) for t in extra_times if 0.0 <= t <= duration})
    vals = [fn(t, False) for t in times]
    ders = [fn(t, True) for t in times]
    vals[-1] = vals[0]
    ders[-1] = ders[0]
    return times, vals, ders


def bezier_keys(channels: Sequence[Tuple[List[float], List[float]]], value_names: Sequence[str], times: Sequence[float]) -> List[Dict[str, Any]]:
    keys: List[Dict[str, Any]] = []
    for i, t in enumerate(times):
        k: Dict[str, Any] = {}
        if t:
            k["time"] = round(float(t), 4)
        for (vals, _ders), nm in zip(channels, value_names):
            k[nm] = round(float(vals[i]), 5)
        if i + 1 < len(times):
            dt = float(times[i + 1] - t)
            curve: List[float] = []
            for vals, ders in channels:
                curve.extend(
                    [
                        round(float(t + dt / 3.0), 5),
                        round(float(vals[i] + ders[i] * dt / 3.0), 5),
                        round(float(times[i + 1] - dt / 3.0), 5),
                        round(float(vals[i + 1] - ders[i + 1] * dt / 3.0), 5),
                    ]
                )
            k["curve"] = curve
        keys.append(k)
    return keys


def check_zero_at_start(anim: Dict[str, Any]) -> bool:
    ident = {"rotate": {"value": 0.0}, "translate": {"x": 0.0, "y": 0.0}, "scale": {"x": 1.0, "y": 1.0}}
    for bname, tls in anim.get("bones", {}).items():
        for kind, keys in tls.items():
            for k in (keys[0], keys[-1]):
                for field, v0 in ident[kind].items():
                    if abs(float(k.get(field, v0)) - v0) > 1e-6:
                        raise AssertionError(
                            f"Non-zero boundary key on {bname}.{kind}.{field} at t={k.get('time', 0.0)}: {k.get(field)}"
                        )
    return True


def build_rig(
    parts_dir: Union[str, Path],
    rig_spec: Dict[str, Any],
    out_dir: Union[str, Path],
    *,
    preset: str = "agile_full",
    gain: float = 1.0,
    include_animation: bool = True,
) -> Dict[str, Any]:
    """Build a Spine 4.2.43 rig from `parts_dir` and `rig_spec` into `out_dir`."""
    module_contract = rig_spec.get("moduleContract")
    if module_contract:
        from .module_rig import validate_module_rig_spec, MAX_MODULE_GAIN
        from src.studio.vision_schema import VisionReviewRequired
        validate_module_rig_spec(rig_spec)
        if not math.isfinite(gain) or not 0 < gain <= MAX_MODULE_GAIN:
            raise VisionReviewRequired("模块动作gain必须非零且在统一上限内，不以冻结或过幅换取通过。")
    pdir = Path(parts_dir).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    pj_path = pdir / "parts.json"
    pj = json.loads(pj_path.read_text(encoding="utf-8"))
    parts = sorted(pj["parts"], key=lambda x: x["drawOrder"])
    by_part = {p["name"]: p for p in parts}

    W, H = int(pj["canvas"][0]), int(pj["canvas"][1])
    origin = rig_spec.get("origin")
    OX, OY = (float(origin[0]), float(origin[1])) if origin else (W / 2.0, float(H))

    preset_obj = get_preset(preset)
    duration = float(rig_spec.get("duration", preset_obj["duration"]))
    fps = int(rig_spec.get("fps", preset_obj["fps"]))
    key_step = float(rig_spec.get("key_step", preset_obj["key_step"]))
    character = str(rig_spec.get("character", "character"))
    bone_roles = {b["name"]: b["role"] for b in rig_spec["bones"] if b.get("role")}

    def to_spine(pt: Sequence[float]) -> np.ndarray:
        return np.array([float(pt[0]) - OX, OY - float(pt[1])], dtype=np.float64)

    # 1. Assemble bone rows (base bones + chain bones)
    rows: List[Dict[str, Any]] = []
    for b in rig_spec["bones"]:
        rows.append(
            {
                "name": b["name"],
                "parent": b.get("parent"),
                "pos": [float(b["pos"][0]), float(b["pos"][1])],
                "aim": [float(b["aim"][0]), float(b["aim"][1])] if b.get("aim") is not None else None,
            }
        )

    chains_info: Dict[str, Dict[str, Any]] = {}
    chains_bones_map: Dict[str, List[str]] = {}
    for cname, cspec in rig_spec.get("chains", {}).items():
        pts = cspec.get("pts")
        if pts is None and cspec.get("part") in by_part and by_part[cspec["part"]].get("centerline"):
            pts = by_part[cspec["part"]]["centerline"]
        if pts is None:
            raise ValueError(f"Chain {cname!r} has neither pts nor part centerline")
        count = int(cspec.get("count", len(pts) - 1))
        joints = resample_polyline(pts, count)
        parent = cspec["parent"]
        link_names: List[str] = []
        for i in range(count):
            bn = f"{cname}{i + 1}"
            rows.append(
                {
                    "name": bn,
                    "parent": parent if i == 0 else f"{cname}{i}",
                    "pos": [float(joints[i, 0]), float(joints[i, 1])],
                    "aim": [float(joints[i + 1, 0]), float(joints[i + 1, 1])],
                }
            )
            link_names.append(bn)
        chains_info[cname] = {"parent": parent, "joints": joints, "bones": link_names}
        chains_bones_map[cname] = link_names

    # 2. Convert bone rows to Spine local coordinates
    # Chain bones are emitted after every driver row, but a soft child driver
    # may legitimately parent onto a parent chain link. Reorder rows so every
    # parent precedes its children before local coordinates are derived.
    row_names = {row["name"] for row in rows}
    ordered_rows: List[Dict[str, Any]] = []
    remaining = list(rows)
    placed = set()
    while remaining:
        progress = False
        leftovers = []
        for row in remaining:
            if row["parent"] is None or row["parent"] in placed or row["parent"] not in row_names:
                ordered_rows.append(row)
                placed.add(row["name"])
                progress = True
            else:
                leftovers.append(row)
        if not progress:
            raise ValueError("Bone parent rows form a cycle or reference a missing bone")
        remaining = leftovers
    rows = ordered_rows
    world_map: Dict[str, Tuple[np.ndarray, float]] = {}
    bone_pos_canvas: Dict[str, np.ndarray] = {}
    bones_json: List[Dict[str, Any]] = []
    for r in rows:
        bone_pos_canvas[r["name"]] = np.asarray(r["pos"], dtype=np.float64)
        p = to_spine(r["pos"])
        if r["aim"] is not None:
            dv = to_spine(r["aim"]) - p
            ang = math.degrees(math.atan2(dv[1], dv[0]))
            length = float(np.linalg.norm(dv))
        else:
            ang = 0.0
            length = 0.0
        world_map[r["name"]] = (p, ang)
        bd: Dict[str, Any] = {"name": r["name"]}
        if r["parent"]:
            pp, pa = world_map[r["parent"]]
            rad = math.radians(-pa)
            c, s = math.cos(rad), math.sin(rad)
            loc = np.array([[c, -s], [s, c]], dtype=np.float64) @ (p - pp)
            bd["parent"] = r["parent"]
            bd["x"] = round(float(loc[0]), 4)
            bd["y"] = round(float(loc[1]), 4)
            bd["rotation"] = round(float(ang - pa), 4)
        else:
            bd["x"] = round(float(p[0]), 4)
            bd["y"] = round(float(p[1]), 4)
            if abs(ang) > 1e-9:
                bd["rotation"] = round(float(ang), 4)
        if length > 0.0:
            bd["length"] = round(length, 4)
        bones_json.append(bd)

    # 3. Build IK constraints (auto-computing bendPositive for 2-bone IK when omitted)
    ik_json: List[Dict[str, Any]] = []
    for order_idx, c in enumerate(rig_spec.get("ik", [])):
        cbones = list(c["bones"])
        entry: Dict[str, Any] = {
            "name": c["name"],
            "order": int(c.get("order", order_idx)),
            "bones": cbones,
            "target": c["target"],
            "mix": 1.0,
        }
        if c.get("stretch"):
            if len(cbones) != 2 or c.get("uniform") is not True:
                raise ValueError("Only explicit two-bone uniform IK stretch is supported")
            entry.update(stretch=True, uniform=True)
        if len(cbones) == 2:
            if "bendPositive" in c and c["bendPositive"] is not None:
                entry["bendPositive"] = bool(c["bendPositive"])
            else:
                p0 = world_map[cbones[0]][0]
                p1 = world_map[cbones[1]][0]
                pt = world_map[c["target"]][0]
                u = p1 - p0
                v = pt - p0
                cross = float(u[0] * v[1] - u[1] * v[0])
                entry["bendPositive"] = cross >= 0.0
        ik_json.append(entry)

    skel: Dict[str, Any] = {
        "skeleton": {
            "hash": "",
            "spine": SPINE_VERSION,
            "x": -OX,
            "y": float(OY - H),
            "width": W,
            "height": H,
            "fps": fps,
            "images": "./images/",
        },
        "bones": bones_json,
        "ik": ik_json,
        "slots": [],
        "skins": [{"name": "default", "attachments": {}}],
        "animations": {},
    }

    # Evaluate setup world matrices
    sk = Skeleton(skel)
    sk.setup_pose()
    sk.update_world()
    if module_contract:
        from .module_rig import validate_expanded_soft_chains
        parent_of = {b.name: (None if b.parent is None else b.parent.name) for b in sk.bones}
        validate_expanded_soft_chains(module_contract, parent_of)
    mats = {b.name: b.matrix() for b in sk.bones}
    bidx = sk.bone_index

    # Precompute contact distance fields only for referenced parts
    skin_specs = rig_spec.get("skin", {})
    needed_contact_parts = set()
    for _pname, sspec in skin_specs.items():
        if sspec.get("recipe") == "contact_dist":
            for ct in sspec.get("contacts", ()):
                needed_contact_parts.add(ct["part"])
        for ct in sspec.get("contact_overrides", ()):
            needed_contact_parts.add(ct["part"])
    contact_fields = {
        pn: build_contact_distance_field(pdir, by_part[pn], W, H)
        for pn in sorted(needed_contact_parts)
        if pn in by_part
    }

    # 3b. Overlap pin fields for soft chain pieces: cloth overlapping rigid
    # kinematically-connected rear pieces pins its overlap boundary onto the
    # parent driver bone, so the covered edge moves with the body instead of
    # shearing open transparent cracks. Modules without parents (floaters,
    # ground shadows) are excluded: they are never a pinned rear.
    pin_fields: Dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    if module_contract:
        from .module_rig import BODY_ROLES
        contract_mods = {m["id"]: m for m in module_contract.get("modules", [])}

        def _ancestors(mid: str) -> set:
            chain = set()
            cur = mid
            guard = 0
            while cur is not None and cur not in chain and guard < 64:
                chain.add(cur)
                row = contract_mods.get(cur)
                cur = row.get("parent") if row else None
                guard += 1
            return chain

        for pname, sspec in skin_specs.items():
            if sspec.get("recipe") != "chain" or pname not in by_part:
                continue
            cloth_mod = contract_mods.get(sspec.get("module_id") or "")
            if cloth_mod is None:
                continue
            cloth_anc = _ancestors(cloth_mod["id"])
            rear_metas = []
            for rear in parts:
                if rear["name"] == pname:
                    continue
                if not rear.get("enabled", True):
                    # Disabled pieces render no slot and contribute no pixels;
                    # their stale masks must never pin live cloth weights.
                    continue
                # Rigid anatomy anchors the cloth edge regardless of draw
                # order: armour painted above the cloth at rest is still the
                # surface the fabric rests against, and the cloth edge must
                # stay glued to it instead of shearing open a vacuum crack.
                # (Soft pieces are filtered below; effects, weapons and
                # ground are filtered by the body-role whitelist.)
                rmod = contract_mods.get(rear.get("module_id") or rear.get("moduleId") or "")
                if rmod is None:
                    continue
                if rmod.get("shape") == "soft" or rmod.get("motionType") == "soft":
                    continue
                # Only body anatomy is a physically-pinned rear: a rigid
                # weapon, effect, or prop under the cloth is not a backing
                # surface, and treating it as one would pin the cloth edge
                # onto empty air around thin props.
                if (rmod.get("role") or "") not in BODY_ROLES:
                    continue
                rid = rmod["id"]
                if rmod.get("parent") is None and rid not in cloth_anc:
                    # Independent floater (ground shadow, prop, pet): never a
                    # pinned rear. A kinematic chain root (legs) is reachable
                    # through the cloth's own ancestry.
                    continue
                if rid in cloth_anc or cloth_anc & _ancestors(rid):
                    rear_metas.append(rear)
            if not rear_metas:
                continue
            # Resolution-scale the pinned band: measured at 4096px-tall
            # canvases, the cover zone needs ~48px of sandwich margin and a
            # ~160px weight transition across the cloth width.
            hscale = max(1.0, H / 4096.0)
            query = build_overlap_pin_field(
                pdir, by_part[pname], rear_metas, W, H,
                cover_px=int(round(48 * hscale)),
                falloff_px=int(round(160 * hscale)))
            if query is not None:
                pin_fields[pname] = query

    # 4. Build padded images, slots, and region/mesh attachments
    att_report: List[Dict[str, Any]] = []
    general = bool(module_contract and module_contract.get("generalRig"))
    hardware_modules = _hardware_modules(module_contract) if general else {}
    hardware_contours = {}
    for p in parts:
        name = p["name"]
        im = pad_image(pdir / p["image"], img_dir / f"{name}.png", pad=PAD)
        h_pad, w_pad = im.shape[:2]
        bx, by_ = float(p["bbox"][0] - PAD), float(p["bbox"][1] - PAD)

        sspec = skin_specs.get(name)
        if sspec is None:
            # Sensible default: rigid attachment on matching bone name or root
            default_bone = name if name in mats else "root"
            sspec = {"type": "region", "bone": default_bone}

        att_type = sspec.get("type", "region")
        if att_type == "region":
            slot_bone = sspec["bone"]
            M = mats[slot_bone]
            center_sp = to_spine((bx + w_pad / 2.0, by_ + h_pad / 2.0))
            loc = np.linalg.solve(M[:, :2], center_sp - M[:, 2])
            rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
            att: Dict[str, Any] = {
                "x": round(float(loc[0]), 4),
                "y": round(float(loc[1]), 4),
                "rotation": round(float(-rot), 4),
                "width": w_pad,
                "height": h_pad,
            }
            recipe_label = "region"
        elif att_type == "mesh":
            cell = int(sspec.get("cell", 18))
            P_canvas, uv, tris, hull = grid_mesh(im, (bx, by_), cell=cell)
            # grid_mesh emits canvas coordinates already (padded-bbox origin),
            # so the pin field can be queried directly.
            s_query_fn = None
            if sspec.get("recipe") == "chain" and sspec.get("chain") in chains_info and module_contract:
                s_query_fn = chain_continuity_query(pdir, p, chains_info[sspec["chain"]]["joints"], W, H)
            ws, slot_bone = _compute_mesh_weights(sspec, P_canvas, bone_pos_canvas, chains_info, contact_fields,
                                                  pin_query=pin_fields.get(name), s_query=s_query_fn)
            verts: List[Union[int, float]] = []
            for xy, ww in zip(P_canvas, ws):
                verts.append(len(ww))
                sp = to_spine(xy)
                for bn, wt in ww:
                    M = mats[bn]
                    loc = np.linalg.solve(M[:, :2], sp - M[:, 2])
                    verts.extend([bidx[bn], round(float(loc[0]), 4), round(float(loc[1]), 4), round(float(wt), 5)])
            att = {
                "type": "mesh",
                "uvs": [round(float(v), 6) for v in uv.reshape(-1)],
                "triangles": tris,
                "vertices": verts,
                "hull": hull,
                "width": w_pad,
                "height": h_pad,
            }
            recipe_label = str(sspec.get("recipe", "mesh"))
        else:
            raise ValueError(f"Unsupported attachment type {att_type!r} for part {name!r}")

        if p.get("enabled", True):
            skel["slots"].append({"name": name, "bone": slot_bone, "attachment": name})
        skel["skins"][0]["attachments"][name] = {name: att}
        module_id = sspec.get("module_id")
        if p.get("enabled", True) and module_id in hardware_modules:
            import cv2
            samples = cv2.findNonZero((im[..., 3] > 0).astype(np.uint8))
            if samples is not None:
                hull = cv2.convexHull(samples).reshape(-1, 2).astype(float)
                world = [to_spine((bx + x + .5, by_ + y + .5)).tolist() for x, y in hull]
                hardware_contours[name] = {"module": module_id, "bone": slot_bone, "world": world}
        att_report.append({
            "part": name, "attachment": att_type, "recipe": recipe_label, "bone": slot_bone,
            "semanticRole": sspec.get("semantic_role") or sspec.get("role") or bone_roles.get(sspec.get("bone")),
            **({"moduleId":sspec.get("module_id"), "pieceId":sspec.get("piece_id")} if module_contract else {}),
        })

    # 5. Build zero-at-start cubic-bezier idle animation (skipped when generating binding-only preview)
    # Estimate body height for proportional translation normalization (1080px reference height)
    if rig_spec.get("body_height_px"):
        body_h_px = float(rig_spec["body_height_px"])
    else:
        ys_min = min((float(p["bbox"][1]) for p in parts), default=0.0)
        ys_max = max((float(p["bbox"][1] + p["bbox"][3]) for p in parts), default=float(H))
        body_h_px = max(64.0, ys_max - ys_min)
    height_scale = max(0.35, min(4.0, body_h_px / 1080.0))

    bone_roles = {b["name"]: str(b.get("role")) for b in rig_spec.get("bones", []) if b.get("role")}
    ik_driven = {bn for c in ik_json for bn in c.get("bones", [])}
    ik_targets = {c.get("target") for c in ik_json if c.get("target")}

    native_translation_bones = set()
    if include_animation:
        parent_world_rot = {
            b.name: (math.degrees(math.atan2(b.parent.c, b.parent.a)) if b.parent is not None else 0.0)
            for b in sk.bones
        }
        if module_contract:
            from .module_rig import articulated_grounded_hosts, integrated_sway_weapons, resolve_module_motion
            motion = resolve_module_motion(rig_spec, preset, duration=duration)
            if module_contract.get("generalRig"):
                by_id = {module["id"]: module for module in module_contract["modules"]}
                native_translation_bones = {by_id[mid]["bone"] for mid in articulated_grounded_hosts(
                    module_contract, pose_type=rig_spec.get("pose_type"))}
                # Only hardware pieces are clamped to the rigid-body budget.
                # The body bone a weapon hangs from keeps its own motion:
                # A1 measures the weapon as a residual against that host, and
                # squeezing the host back down to 2° is the misclassification
                # A1 removes.
                hardware = {module["bone"] for module in by_id.values()
                            if module.get("partClass") == "hardware"}
                sway = {by_id[mid]["bone"] for mid in integrated_sway_weapons(module_contract)}
                heads = {row["bone"] for row in by_id.values() if row["role"] in {"head", "face"}}
                for bone in (hardware - sway) | heads:
                    rotation = motion.get(bone, {}).get("rotate", [])
                    bound = 2 * gain * sum(abs(amplitude) for amplitude, _, _ in rotation)
                    limit = HARDWARE_WORLD_LIMIT_DEG if bone in hardware else 3.5
                    if bound > limit:
                        motion[bone]["rotate"] = [(amplitude * limit / bound, harmonic, phase)
                                                   for amplitude, harmonic, phase in rotation]
        else:
            motion = resolve_preset_motion(
                preset, bone_names=[b.name for b in sk.bones], chains=chains_bones_map,
                overrides=rig_spec.get("motion"), duration=duration, bone_roles=bone_roles,
                ik_driven_bones=ik_driven | ik_targets,
            )

        anim_bones: Dict[str, Dict[str, Any]] = {}
        for bname, ch in motion.items():
            tl: Dict[str, Any] = {}
            extra: List[float] = []
            if "twitch" in ch and ch["twitch"] is not None:
                s0 = float(ch["twitch"][0])
                extra = [round(s0 + d, 4) for d in (0.0, 0.25, 0.50, 0.75, 1.05)]
            if "rotate" in ch or "twitch" in ch:
                times, v, d = _keyframes(
                    _fn_from(ch.get("rotate"), duration, gain, 0.0, ch.get("twitch")),
                    duration,
                    key_step,
                    extra,
                )
                tl["rotate"] = bezier_keys([(v, d)], ["value"], times)
            if "tx" in ch or "ty" in ch:
                tx_gain = gain if bname in native_translation_bones else gain * height_scale
                times, vx, dx = _keyframes(_fn_from(ch.get("tx"), duration, tx_gain), duration, key_step)
                _, vy, dy = _keyframes(_fn_from(ch.get("ty"), duration, tx_gain), duration, key_step)
                pa = math.radians(parent_world_rot[bname])
                c_, s_ = math.cos(-pa), math.sin(-pa)
                lx = [c_ * a - s_ * b for a, b in zip(vx, vy)]
                ly = [s_ * a + c_ * b for a, b in zip(vx, vy)]
                ldx = [c_ * a - s_ * b for a, b in zip(dx, dy)]
                ldy = [s_ * a + c_ * b for a, b in zip(dx, dy)]
                tl["translate"] = bezier_keys([(lx, ldx), (ly, ldy)], ["x", "y"], times)
            if "sx" in ch or "sy" in ch:
                times, vx, dx = _keyframes(_fn_from(ch.get("sx"), duration, gain, 1.0), duration, key_step)
                _, vy, dy = _keyframes(_fn_from(ch.get("sy"), duration, gain, 1.0), duration, key_step)
                tl["scale"] = bezier_keys([(vx, dx), (vy, dy)], ["x", "y"], times)
            if tl:
                anim_bones[bname] = tl

        if general:
            for module in module_contract["modules"]:
                margin = module.get("effectDriftMarginPx")
                bone_tracks = anim_bones.get(module["bone"], {})
                keys = bone_tracks.get("translate", [])
                if margin is None or not keys:
                    continue
                # Each cubic lies inside the convex hull of its keys and control points.
                positions = [(key["x"], key["y"]) for key in keys]
                positions.extend((curve[x], curve[y]) for key in keys
                                 if isinstance(curve := key.get("curve"), list)
                                 for x, y in ((1, 5), (3, 7)))
                peak = max(math.hypot(x, y) for x, y in positions)
                if peak + 2 > margin:
                    del bone_tracks["translate"]
                    if not bone_tracks:
                        del anim_bones[module["bone"]]

        idle_anim = {"bones": anim_bones}
        if module_contract and module_contract.get("generalRig"):
            effect_slots = {}
            for module in module_contract["modules"]:
                if module.get("partClass") != "effect" or module["motionProfile"] == "static":
                    continue
                ratio = rig_spec.get("canvas_motion_ratios", {}).get(module["id"], 1.)
                depth = min(.12, .07 * gain * module.get("motion_scale", 1.) * ratio)
                keys = []
                for i in range(33):
                    channel = round(255 * (1 - depth * (1 - math.cos(i * math.pi / 8)) / 2))
                    keys.append({"time": i * duration / 32, "color": f"{channel:02x}" * 3})
                for piece in module["pieces"]:
                    effect_slots[piece] = {"rgb": keys}
            if effect_slots:
                idle_anim["slots"] = effect_slots
        check_zero_at_start(idle_anim)
        skel["animations"]["idle"] = idle_anim

    grip_failures = []
    module_preflight = None
    if module_contract and include_animation:
        from .module_rig import preflight_module_motion
        skel, grip_failures = _bake_grips_with_hardware_limits(
            skel, module_contract, duration, fps, hardware_contours, pose_type=rig_spec.get("pose_type"))
        module_preflight = preflight_module_motion(skel, rig_spec, duration=duration)
    skel["skeleton"]["hash"] = hashlib.sha1(json.dumps(skel, sort_keys=True).encode("utf-8")).hexdigest()[:22]
    spine_filename = f"{character}.spine.json"
    spine_path = out / spine_filename
    spine_path.write_text(json.dumps(skel, separators=(",", ":")) + "\n", encoding="utf-8")

    # Scale soft displacement reference ranges proportionally to actual body height
    ref_scale = max(0.5, body_h_px / 1080.0)
    scaled_soft_ranges = {
        k: [round(float(lo) * ref_scale, 2), round(float(hi) * ref_scale, 2)]
        for k, (lo, hi) in preset_obj["soft_displacement_ranges"].items()
    }

    report = {
        "revision": REVISION,
        "generationMode": ("canvas_layers_binding_candidate"
                           if module_contract and module_contract.get('materialMode') == 'canvas_layers'
                           else "complete_modules_v2" if module_contract else "legacy_diagnostic"),
        "spineVersion": SPINE_VERSION,
        "character": character,
        "spineFile": spine_filename,
        "preset": preset,
        "gain": float(gain),
        "includeAnimation": bool(include_animation),
        "gripFailures": grip_failures,
        "bodyHeightPx": round(body_h_px, 1),
        "heightScale": round(height_scale, 4),
        "poseType": rig_spec.get("pose_type", "grounded"),
        "duration": duration,
        "fps": fps,
        "canvas": [W, H],
        "origin": [OX, OY],
        "padPx": PAD,
        "partsDir": str(pdir),
        "partsJsonSHA256": _sha256_file(pj_path),
        "boneCount": len(bones_json),
        "boneRoles": bone_roles,
        "slotCount": len(skel["slots"]),
        "ikCount": len(ik_json),
        "ik": ik_json,
        "attachments": att_report,
        "frame0": "setup; all channel offsets zero at 0 and duration",
        "softReferenceRanges": scaled_soft_ranges,
    }
    if module_contract:
        report["moduleContract"] = module_contract
        report["moduleMotionPreflight"] = module_preflight
        if general:
            report["hardwareContours"] = hardware_contours
        source = pj.get("source")
        if isinstance(source, str) and source.strip():
            src = Path(source)
            if src.is_absolute():
                candidates = [src]
            else:
                candidates = [(pdir / src).resolve(), src.resolve()]
            src_path = next((c for c in candidates if c.is_file()), None)
            if src_path is None:
                raise FileNotFoundError("V2 叠加图原图缺失: %s" % source)
            from .module_rig import render_rig_mask_overlay
            overlay_rel = "review/rig_mask_overlay.png"
            render_rig_mask_overlay(src_path, rig_spec, out / overlay_rel)
            report["rigMaskOverlay"] = overlay_rel
    report_path = out / "rig-build-report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {
        "spine_path": str(spine_path),
        "report_path": str(report_path),
        "report": report,
    }
