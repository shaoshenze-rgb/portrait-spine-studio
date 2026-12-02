"""Deterministic normalization of nearly opaque interior alpha."""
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


def write_normalization(raw, normalized, raw_sha, path):
    from .canvas_layer_parts import _sha

    path = path.resolve()
    Image.fromarray(normalized).save(path)
    return normalization_record(raw, normalized, raw_sha, _sha(path), path)


def verify_solid_alpha(raw, raw_sha, record, *, root):
    if not isinstance(record, dict):
        raise ValueError('Invalid solid alpha record')
    path, digest, actual = read_evidence_rgba(record.get('normalized_source'),
        record.get('normalized_source_sha256'), raw.shape[1::-1], root=root)
    expected = normalize_solid_interior_alpha(raw)
    if (record != normalization_record(raw, expected, raw_sha, digest, path)
            or not np.array_equal(expected, actual)):
        raise ValueError('Solid alpha normalization does not reproduce from the raw source')
    return actual
