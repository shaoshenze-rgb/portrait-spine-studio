"""Deterministic normalization of nearly opaque interior alpha."""
from pathlib import Path

import numpy as np
from PIL import Image

from src.gates.review_binding import read_evidence_rgba

THRESHOLD = 240
RADIUS = 2


def normalize_solid_interior_alpha(rgba):
    """Keep RGB and a two-pixel ring around every lower-alpha boundary."""
    alpha = rgba[..., 3]
    solid = np.pad(alpha >= THRESHOLD, RADIUS, constant_values=False)
    h, w = alpha.shape
    core = np.logical_and.reduce([
        solid[y:y+h, x:x+w]
        for y in range(2*RADIUS+1) for x in range(2*RADIUS+1)
    ])
    result = rgba.copy()
    result[..., 3][core] = 255
    return result


def apply_contour_clip(rgba, mask):
    """Multiply the alpha channel by a binary contour mask (alpha-only).

    The mask is the Figma-clean portrait contour aligned onto the working
    frame: pixels outside the artist-approved silhouette become fully
    transparent, interior pixels keep their exact bytes. RGB is never
    touched, which keeps the transform inside the alpha-only gauge contract
    of the dual rest comparison.
    """
    if mask.shape != rgba.shape[:2]:
        raise ValueError('contour mask shape does not match the artwork frame')
    binary = (mask > 0).astype(np.uint16)
    result = rgba.copy()
    result[..., 3] = (rgba[..., 3].astype(np.uint16) * binary).astype(np.uint8)
    return result


def normalization_record(raw, normalized, raw_sha, normalized_sha, path):
    return {
        'version': 1,
        'raw_source_sha256': raw_sha,
        'normalized_source_sha256': normalized_sha,
        'normalized_source': str(path),
        'normalized_pixels': int(np.count_nonzero(raw[..., 3] != normalized[..., 3])),
        'erosion_radius_px': RADIUS,
        'alpha_threshold': THRESHOLD,
    }


def contour_clip_record(mask_path, mask_sha, mask_frame, clipped_pixels):
    return {
        'mask_file': str(mask_path),
        'mask_sha256': mask_sha,
        'mask_frame': [int(mask_frame[0]), int(mask_frame[1])],
        'clipped_pixels': int(clipped_pixels),
    }


def contour_support_from_record(record, size, *, root):
    """Boolean support of the artist-approved contour clip in a normalization record.

    The contour declares exactly which pixels the approved artwork may ever
    carry: everything outside it is discarded debris, so ownership domains
    must never attribute it. Returns None when the record carries no contour.
    """
    contour = record.get('contour') if isinstance(record, dict) else None
    if contour is None:
        return None
    from .canvas_layer_parts import read_evidence_rgba
    _, _, mask_rgba = read_evidence_rgba(
        contour.get('mask_file'), contour.get('mask_sha256'),
        tuple(size), root=root)
    return extract_contour_alpha(mask_rgba) > 0


def extract_contour_alpha(mask_rgba):
    """Read the contour values out of an evidence RGBA array.

    Authored masks may be grayscale PNGs (luminance carries the contour and
    conversion fills alpha with 255) or alpha-channel masks. Exactly one
    interpretation must apply or the evidence is ambiguous and fails closed.
    """
    alpha = mask_rgba[..., 3]
    luminance = mask_rgba[..., 0]
    alpha_is_flat = bool((alpha == 255).all())
    if alpha_is_flat:
        return luminance
    if (luminance == alpha).all():
        return alpha
    raise ValueError('Contour mask carries different signals in luminance and alpha')


def write_contour_mask(mask, path):
    """Persist a binary contour mask as an RGBA PNG whose alpha is the mask.

    The mask round-trips through the evidence reader as RGBA, so the contour
    must live in the alpha channel (luminance stays opaque white otherwise).
    """
    from .canvas_layer_parts import _sha

    path = Path(path).resolve()
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    rgba = np.zeros((binary.shape[0], binary.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = binary[..., None]
    rgba[..., 3] = binary
    Image.fromarray(rgba).save(path)
    return _sha(path)


def write_normalization(raw, normalized, raw_sha, path, *, contour=None):
    from .canvas_layer_parts import _sha

    path = path.resolve()
    Image.fromarray(normalized).save(path)
    record = normalization_record(raw, normalized, raw_sha, _sha(path), path)
    if contour is not None:
        record['contour'] = contour
    return record


def verify_solid_alpha(raw, raw_sha, record, *, root):
    if not isinstance(record, dict):
        raise ValueError('Invalid solid alpha record')
    path, digest, actual = read_evidence_rgba(record.get('normalized_source'),
        record.get('normalized_source_sha256'), raw.shape[1::-1], root=root)
    expected = normalize_solid_interior_alpha(raw)
    expected_record = normalization_record(raw, expected, raw_sha, digest, path)
    contour = record.get('contour')
    if contour is not None:
        if not isinstance(contour, dict):
            raise ValueError('Invalid contour normalization record')
        mask_path, mask_digest, mask_rgba = read_evidence_rgba(
            contour.get('mask_file'), contour.get('mask_sha256'),
            raw.shape[1::-1], root=root)
        frame = contour.get('mask_frame')
        if (not isinstance(frame, list) or len(frame) != 2
                or frame != [int(raw.shape[1]), int(raw.shape[0])]):
            raise ValueError('Contour mask frame does not match the artwork')
        unclipped = expected
        expected = apply_contour_clip(expected, extract_contour_alpha(mask_rgba))
        contour_expected = contour_clip_record(
            str(mask_path), mask_digest, (raw.shape[1], raw.shape[0]),
            int(np.count_nonzero(unclipped[..., 3] != expected[..., 3])))
        # The clip is deterministic: the whole contour record must reproduce.
        if contour != contour_expected:
            raise ValueError('Contour normalization does not reproduce from the raw source')
        expected_record['contour'] = contour_expected
        expected_record['normalized_pixels'] = int(
            np.count_nonzero(raw[..., 3] != expected[..., 3]))
    if (record != expected_record
            or not np.array_equal(expected, actual)):
        raise ValueError('Solid alpha normalization does not reproduce from the raw source')
    return actual
