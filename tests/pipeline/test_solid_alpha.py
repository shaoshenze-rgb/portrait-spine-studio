from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.gates.contact_motion import compare_premultiplied_rgba, premultiply_rgba
from src.pipeline.canvas_layer_parts import _sha
from src.pipeline.contour_backing import extend_under_contour
from src.pipeline.solid_alpha import normalize_solid_interior_alpha, verify_solid_alpha, write_normalization


class SolidAlphaTests(unittest.TestCase):
    def test_core_only_and_idempotent(self):
        raw = np.zeros((13, 23, 4), np.uint8)
        raw[..., :3] = [101, 95, 23]
        raw[1:12, 1:22, 3] = 170
        raw[2:11, 2:21, 3] = 255
        raw[5, 4:19, 3] = np.arange(240, 255)
        raw[2, 6, 3] = 248
        normalized = normalize_solid_interior_alpha(raw)
        expected = raw.copy()
        expected[5, 4:19, 3] = 255
        np.testing.assert_array_equal(normalized, expected)
        np.testing.assert_array_equal(normalize_solid_interior_alpha(normalized), expected)

    def test_rehashed_non_deterministic_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'normalized.png'
            raw = np.full((15, 15, 4), 255, np.uint8)
            raw[7, 7, 3] = 249
            normalized = normalize_solid_interior_alpha(raw)
            record = write_normalization(raw, normalized, 'a'*64, path)
            np.testing.assert_array_equal(verify_solid_alpha(raw, 'a'*64, record, root=folder), normalized)
            for index, value in (((0, 0, 0), 5), ((7, 7, 3), 254)):
                with self.subTest(index=index):
                    changed = normalized.copy()
                    changed[index] = value
                    Image.fromarray(changed).save(path)
                    with self.assertRaisesRegex(ValueError, 'does not reproduce'):
                        verify_solid_alpha(raw, 'a'*64, dict(record, normalized_source_sha256=_sha(path)),
                                           root=folder)

    def test_contour_backing_closes_interior_alpha_pinholes_without_static_drift(self):
        front = np.zeros((18, 24, 4), np.uint8)
        rear = np.zeros_like(front)
        front[2:16, 8:22] = [81, 43, 52, 255]
        rear[2:16, 2:8] = [17, 41, 94, 255]
        front[6:11, 10, 3] = np.arange(249, 254)
        raw = np.asarray(Image.alpha_composite(Image.fromarray(rear), Image.fromarray(front)))
        probe = rear.copy()
        before = extend_under_contour(probe, front[..., 3], 4)
        self.assertFalse(before[6:11, 10].any())

        normalized = normalize_solid_interior_alpha(raw)
        front[front[..., 3] != 0, 3] = normalized[front[..., 3] != 0, 3]
        after = extend_under_contour(rear, front[..., 3], 4)
        self.assertTrue(after[6:11, 10].all())
        composite = Image.alpha_composite(Image.fromarray(rear), Image.fromarray(front))
        self.assertEqual(compare_premultiplied_rgba(premultiply_rgba(composite),
            premultiply_rgba(normalized))['maxRGBA'], 0)
