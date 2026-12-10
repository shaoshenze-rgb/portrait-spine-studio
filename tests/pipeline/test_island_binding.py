"""Multi-island cloth binding: continuity-corrected weights and measured coherence."""
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from src.pipeline.build_rig import chain_s_field, chain_s_projection, chain_weights
from src.gates.motion_floor import cloth_chain_scale, island_coherence_failures, island_phase_advisories, _kd_nearest_deterministic
from src.gates.human_preview import general_rig_review_gates


def vertical_chain(x=100, y0=50, length=400, count=4):
    step = length / count
    return np.array([[x, y0 + i * step] for i in range(count + 1)], dtype=float)


class ChainFieldTest(unittest.TestCase):
    def test_single_island_bit_identical(self):
        mask = np.zeros((500, 300), bool)
        mask[50:450, 80:120] = True
        joints = vertical_chain()
        field = chain_s_field(mask, joints)
        ys, xs = np.nonzero(mask)
        coords = np.stack([xs + .5, ys + .5], axis=1)
        euclid = chain_s_projection(coords, joints)
        np.testing.assert_allclose(field[ys, xs], euclid)

    def test_clamped_tail_island_unfreezes(self):
        # Chain descends then bends horizontal at y=250; the tail island
        # continues downward but shifted sideways past an occluder. The
        # Euclidean projection clamps it to the corner (s == 200 everywhere);
        # continuity must advance the parameter downstream.
        joints = np.array([[100, 50], [100, 150], [100, 250], [175, 250], [250, 250]], dtype=float)
        mask = np.zeros((500, 400), bool)
        mask[60:260, 82:118] = True
        mask[300:430, 20:70] = True
        ys, xs = np.nonzero(mask)
        coords = np.stack([xs + .5, ys + .5], axis=1)
        euclid = chain_s_projection(coords, joints)
        tail = ys >= 300
        baseline = euclid[tail]
        self.assertLess(float(np.ptp(baseline)), 4.0, 'fixture must exhibit the Euclidean clamp')
        field = chain_s_field(mask, joints)
        shifted = field[ys[tail], xs[tail]]
        self.assertGreater(float(shifted.mean()), float(baseline.mean()) + 15,
                           'clamped island must inherit downstream parameters')

    def test_aligned_tail_stays_euclidean(self):
        joints = vertical_chain()
        mask = np.zeros((500, 300), bool)
        mask[60:260, 82:118] = True
        mask[300:440, 84:116] = True
        field = chain_s_field(mask, joints)
        ys, xs = np.nonzero(mask)
        coords = np.stack([xs + .5, ys + .5], axis=1)
        euclid = chain_s_projection(coords, joints)
        tail = ys >= 300
        # A tail whose own Euclidean frame already marches downstream keeps
        # it within a narrow continuity re-anchor, never a wild rewrite.
        diff = field[ys[tail], xs[tail]] - euclid[tail]
        self.assertLess(abs(diff).mean(), 5.0)
        self.assertLess(abs(diff).max(), 12.0)

    def test_antialias_fragments_do_not_activate_propagation(self):
        # Real cloth masks carry tiny alpha specks along the rim (10号 scarf
        # had 50 fragments of 4-72px beside one 227k body). Below the 500px
        # separated_soft_islands floor they are residue, not occlusion-split
        # cloth: the corrected field must stay bit-identical everywhere so
        # the part is weighted exactly like a clean single island.
        mask = np.zeros((500, 300), bool)
        mask[50:450, 80:120] = True
        for fy, fx in ((47, 95), (455, 100), (200, 122), (320, 75)):
            mask[fy:fy + 3, fx:fx + 3] = True
        joints = vertical_chain()
        field = chain_s_field(mask, joints)
        ys, xs = np.nonzero(mask)
        coords = np.stack([xs + .5, ys + .5], axis=1)
        euclid = chain_s_projection(coords, joints)
        np.testing.assert_allclose(field[ys, xs], euclid)

    def test_fragments_relabeled_beside_two_real_islands(self):
        # Two genuine occlusion islands plus tiny alpha specks: the specks
        # must merge into the main island before rim pairing so they never
        # act as a third island nor as a spurious propagation target, while
        # the real second island still receives its downstream shift.
        joints = np.array([[100, 50], [100, 150], [100, 250], [175, 250], [250, 250]], dtype=float)
        mask = np.zeros((500, 400), bool)
        mask[60:260, 82:118] = True          # main body along the vertical run
        mask[300:430, 20:70] = True          # clamped continuation island
        mask[440:446, 200:206] = True        # 36px antialias speck, far away
        mask[120:124, 200:202] = True        # 4px speck next to nothing
        field = chain_s_field(mask, joints)
        ys, xs = np.nonzero(mask)
        coords = np.stack([xs + .5, ys + .5], axis=1)
        euclid = chain_s_projection(coords, joints)
        tail = ys >= 300
        is_speck = ((ys >= 440) & (xs >= 190)) | ((ys >= 115) & (ys < 130) & (xs >= 190) & ~tail)
        # specks keep the raw Euclidean frame: never propagation-shifted
        np.testing.assert_allclose(field[ys[is_speck], xs[is_speck]], euclid[is_speck])
        # the genuine clamped island still unfreezes exactly as without specks
        clean = np.zeros((500, 400), bool)
        clean[60:260, 82:118] = True
        clean[300:430, 20:70] = True
        field_clean = chain_s_field(clean, joints)
        cy, cx = np.nonzero(clean)
        tail_clean = cy >= 300
        # Same pixels must carry the same corrected parameter whether or not
        # unrelated alpha specks exist elsewhere in the layer.
        np.testing.assert_allclose(field[cy[tail_clean], cx[tail_clean]],
                                   field_clean[cy[tail_clean], cx[tail_clean]])
        np.testing.assert_allclose(field[cy[~tail_clean], cx[~tail_clean]],
                                   field_clean[cy[~tail_clean], cx[~tail_clean]])

    def test_weights_without_query_bit_identical(self):
        joints = vertical_chain()
        rng = np.random.RandomState(0)
        points = rng.rand(64, 2) * 300
        first_w, first_d = chain_weights(points, joints)
        second_w, second_d = chain_weights(points, joints, s_query=None)
        np.testing.assert_array_equal(first_w, second_w)
        np.testing.assert_array_equal(first_d, second_d)

    def test_corrected_s_drives_different_weights(self):
        joints = vertical_chain()
        point = np.array([[100.0, 400.0]])
        corrected = np.array([350.0])
        adjusted, _ = chain_weights(point, joints, s_query=corrected)
        baseline, _ = chain_weights(np.array([[100.0, 50 + 350.0]]), joints)
        np.testing.assert_allclose(adjusted[0], baseline[0], atol=1e-9)


class IslandCoherenceVerdictTest(unittest.TestCase):
    def entry(self, islands, rims):
        return {'piece': {'islands': islands, 'rim_pairs': rims}}

    def test_frozen_island_rejected(self):
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 9.0},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 0.3}],
            'rim_pairs': []}}
        failures = island_coherence_failures(report, 3000)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]['code'], 'frozen_island')

    def test_frozen_main_with_moving_minor_rejected(self):
        # Symmetric check: the largest island frozen while a smaller one
        # visibly moves is exactly as incoherent as the inverse — one cloth
        # cannot animate in one place and stay nailed in another.
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 0.4},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 9.0}],
            'rim_pairs': []}}
        failures = island_coherence_failures(report, 3000)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]['code'], 'frozen_island')
        self.assertEqual(failures[0]['island'], 0)

    def test_coherent_islands_pass(self):
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 9.0},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 7.5}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': 2.0, 'rim_amplitude_px': 7.4}]}}
        self.assertEqual(island_coherence_failures(report, 3000), [])

    def test_rim_divergence_rejected(self):
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 30.0},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 28.0}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': 32.0, 'rim_amplitude_px': 32.9}]}}
        failures = island_coherence_failures(report, 3000)
        self.assertTrue(any(item['code'] == 'rim_divergence' for item in failures))

    def test_both_frozen_passes(self):
        # Nothing visibly moving cannot be incoherent.
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 0.5},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 0.2}],
            'rim_pairs': []}}
        self.assertEqual(island_coherence_failures(report, 3000), [])

    def test_counterphase_wide_gap_advises_but_never_fails(self):
        # Phase coherence rests on only three real-portrait samples; long
        # travelling waves can legitimately lag past the margin. Counter-
        # phase therefore surfaces as a human-review advisory, never a
        # machine verdict — the motion floor must stay pass here.
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 9.0},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 8.0}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': None, 'rim_amplitude_px': None,
                           'unmeasurable': 'wide_gap', 'phase_coherence': -0.35}]}}
        self.assertEqual(island_coherence_failures(report, 3000), [])
        advisories = island_phase_advisories(report, 3000)
        self.assertEqual(len(advisories), 1)
        self.assertEqual(advisories[0]['code'], 'phase_incoherent')

    def test_uncorrelated_wide_gap_advises_but_never_fails(self):
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 9.0},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 8.0}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': None, 'rim_amplitude_px': None,
                           'unmeasurable': 'wide_gap', 'phase_coherence': 0.05}]}}
        self.assertEqual(island_coherence_failures(report, 3000), [])
        advisories = island_phase_advisories(report, 3000)
        self.assertTrue(any(item['code'] == 'phase_incoherent' for item in advisories))

    def test_lagged_wide_gap_passes(self):
        # 11 号大衣实测 0.428 的合法遮挡岛（波动跨布传播有相位滞后）不得被误拒。
        report = {'coat': {'islands': [
            {'area': 202803, 'bbox': [0, 0, 10, 10], 'amplitude_px': 22.19},
            {'area': 5700, 'bbox': [20, 0, 30, 10], 'amplitude_px': 9.65}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': None, 'rim_amplitude_px': None,
                           'unmeasurable': 'wide_gap', 'phase_coherence': 0.428}]}}
        self.assertEqual(island_coherence_failures(report, 3062), [])

    def test_incoherent_but_frozen_islands_pass(self):
        # Both nearly still: nothing visibly incoherent on screen.
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 0.5},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 0.2}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': None, 'rim_amplitude_px': None,
                           'unmeasurable': 'wide_gap', 'phase_coherence': -0.9}]}}
        self.assertEqual(island_coherence_failures(report, 3000), [])

    def test_wide_gap_unmeasurable_never_fails(self):
        report = {'cape': {'islands': [
            {'area': 10000, 'bbox': [0, 0, 10, 10], 'amplitude_px': 9.0},
            {'area': 500, 'bbox': [20, 0, 30, 10], 'amplitude_px': 8.0}],
            'rim_pairs': [{'island': 1, 'rim_divergence_px': None, 'rim_amplitude_px': None,
                           'unmeasurable': 'wide_gap'}]}}
        self.assertEqual(island_coherence_failures(report, 3000), [])


class OneObjectGateTest(unittest.TestCase):
    def base(self):
        return {
            'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
            'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0.0,
                               'planted_tip': {}},
            'cleanup': {'warnings': []},
            'original_material_composite_diff': {'maxRGBA': 0, 'meanAbsDiff': 0.0, 'pixelsOver2': 0},
            'original_rest_composite_diff': {'maxRGBA': 0, 'meanAbsDiff': 0.0, 'pixelsOver2': 0},
        }

    def gate(self, diagnostics):
        return general_rig_review_gates(diagnostics, grip_failures=[])['one_object_per_part']

    def test_island_geometry_alone_no_longer_fails(self):
        # Occlusion-split islands are legitimate; the verdict comes from measured motion.
        diagnostics = self.base()
        diagnostics['cleanup']['warnings'].append({'code': 'separated_soft_islands'})
        self.assertIsNot(self.gate(diagnostics), False)

    def test_incoherent_islands_fail(self):
        diagnostics = self.base()
        diagnostics['motion_floor']['island_coherence_failures'] = [
            {'piece': 'cape', 'island': 1, 'code': 'frozen_island'}]
        self.assertIs(self.gate(diagnostics), False)

    def test_fragment_warnings_still_fail(self):
        diagnostics = self.base()
        diagnostics['cleanup']['warnings'].append({'code': 'local_layer_pixel_bleed'})
        self.assertIs(self.gate(diagnostics), False)
        diagnostics = self.base()
        diagnostics['cleanup']['warnings'].append({'code': 'duplicate_layer_silhouette'})
        self.assertIs(self.gate(diagnostics), False)


class ClothChainScaleTest(unittest.TestCase):
    def test_long_cloth_unchanged(self):
        self.assertEqual(cloth_chain_scale(1000, 3000), 1.0)
        self.assertEqual(cloth_chain_scale(None, 3000), 1.0)
        self.assertEqual(cloth_chain_scale(0, 3000), 1.0)

    def test_short_cloth_scales_linearly(self):
        scale = cloth_chain_scale(218, 3000)  # 7.3% of body height ≈ half the reference
        self.assertAlmostEqual(scale, 218 / 3000 / 0.1456, places=3)
        self.assertLess(scale, 1.0)

    def test_reference_derivation(self):
        # The ratio constant itself must equal the geometric derivation from
        # the two source-of-truth floors, not a tuned number.
        import math
        from src.gates.motion_floor import SOFT_REFERENCE_CHAIN_HEIGHT_RATIO
        self.assertAlmostEqual(SOFT_REFERENCE_CHAIN_HEIGHT_RATIO,
                               0.00483 / math.tan(math.radians(1.9)), places=6)



class DeterministicNearestTest(unittest.TestCase):
    """KD-tree ties must resolve exactly like the broadcast argmin they replaced."""

    def test_equidistant_tie_picks_lowest_index(self):
        # Reviewer sample: integer-lattice pixels equidistant from the query —
        # the broadcast picked index 0 while a raw cKDTree k=1 query returned
        # index 25 on the same layout. Deterministic tie-break must restore 0.
        from scipy.spatial import cKDTree
        pts = np.array([[0, 0], [2, 0], [0, 2], [2, 2]], dtype=float)
        tree = cKDTree(pts)
        dist, idx = _kd_nearest_deterministic(tree, np.array([[1.0, 1.0]]))
        self.assertEqual(int(idx[0]), 0)
        self.assertAlmostEqual(float(dist[0]), np.sqrt(2.0))

    def test_unique_nearest_unaffected(self):
        from scipy.spatial import cKDTree
        pts = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], dtype=float)
        tree = cKDTree(pts)
        dist, idx = _kd_nearest_deterministic(tree, np.array([[1.0, 0.6]]))
        self.assertEqual(int(idx[0]), 0)
        self.assertAlmostEqual(float(dist[0]), np.linalg.norm(np.array([1.0, 0.6]) - pts[0]))


class RealSizeCoherenceIntegrationTest(unittest.TestCase):
    """Real-size multi-island cloth end-to-end through measure_island_coherence.

    Sized like the 11号 coat_tail case (~200k-px main island, ~3.1k mesh
    vertices on an 18px cell grid): the quadratic broadcast this replaces
    needed ~5-10GB of temporaries per island and killed previews. Runs in a
    subprocess so the child's peak RSS is measurable; the verdict must match
    the in-phase synthetic input exactly."""

    CHILD = r"""
import json, sys
import numpy as np
from PIL import Image
from pathlib import Path
sys.path.insert(0, '@@ROOT@@')
from src.gates.motion_floor import measure_island_coherence

root = Path(sys.argv[1])
# cloth: main island ~201k px ellipse + minor island ~9.5k px, wide gap
W, H = 3616, 4096
img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
px = img.load()
yy, xx = np.mgrid[0:729, 0:516]
e = ((xx - 258) / 258.0) ** 2 + ((yy - 364) / 364.0) ** 2
for row, col in zip(*np.nonzero(e <= 1.0)):
    px[2200 + col, 2070 + row] = (200, 100, 80, 255)
for row in range(70, 190):
    for col in range(40, 119):
        px[1247 + col, 2236 + row] = (200, 100, 80, 255)
img.save(root / 'coat_tail.png', optimize=False)

# mesh vertices on an 18px grid over the cloth bbox union
xs = np.arange(1200, 2900, 18)
ys = np.arange(2000, 2900, 18)
gx, gy = np.meshgrid(xs, ys)
verts = np.stack([gx.ravel() + .5, gy.ravel() + .5], axis=1)

class FakeSkeleton:
    def __init__(self):
        self.slots = [{'name': 'coat_tail'}]
        self.t = 0.0
    def apply(self, anim, t, gain=1):
        self.t = float(t)
    def attachment_vertices(self, slot):
        phase = 2 * np.pi * self.t / 8.0
        # in-phase travelling wave: same direction everywhere, cloth-coherent
        dy = 12.0 * np.sin(phase - verts[:, 1] * 0.002)
        dx = 8.0 * np.cos(phase - verts[:, 1] * 0.002)
        world = np.column_stack([verts[:, 0] + dx, -(verts[:, 1] + dy)])
        return world, None, None, None

skel = FakeSkeleton()
modules = [{'id': 'coat', 'role': 'cloth', 'pieces': ['coat_tail']}]
parts = {'parts': [{'name': 'coat_tail', 'image': 'coat_tail.png', 'bbox': [0, 0, W, H], 'enabled': True}]}
out = measure_island_coherence(skel, root, modules, {'coat_tail'}, 8.0, (W, H), (0.0, float(H)), parts)
import resource
print(json.dumps({'report': out, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
"""

    def test_real_size_multi_island_fast_and_coherent(self):
        try:
            import resource  # noqa: F401 — POSIX-only; Windows has no ru_maxrss
        except ImportError:
            self.skipTest('resource module unavailable on this platform')
        with tempfile.TemporaryDirectory() as tmp:
            start = time.time()
            proc = subprocess.run(
                [sys.executable, '-c', self.CHILD.replace('@@ROOT@@', os.getcwd()), tmp],
                capture_output=True, text=True, timeout=300)
            elapsed = time.time() - start
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            report = payload['report']
            entry = report['coat_tail']
            self.assertGreaterEqual(len(entry['islands']), 2)
            # in-phase wave: wide-gap islands must measure strongly coherent
            wide = [row for row in entry['rim_pairs'] if row.get('unmeasurable') == 'wide_gap']
            self.assertTrue(wide, entry['rim_pairs'])
            for row in wide:
                self.assertIsNotNone(row.get('phase_coherence'))
                self.assertGreater(row['phase_coherence'], 0.9)
            self.assertEqual(island_coherence_failures(report, 3062), [])
            # Linear-memory proof: the old broadcast needed ~5GB for this
            # island size; the KDTree path stays in low hundreds of MB total
            # including the Python runtime itself, and finishes in seconds.
            # ru_maxrss units are platform-dependent: KiB on Linux, raw bytes
            # on macOS. The child runs on this same platform, so convert here.
            if sys.platform == 'darwin':
                peak_bytes = payload['peak_rss_bytes']
            else:
                peak_bytes = payload['peak_rss_bytes'] * 1024
            peak_mb = peak_bytes / (1024 * 1024)
            # Whole-child peak including the Python runtime, numpy/scipy/PIL
            # imports and the ~50MB PNG writer: the old broadcast needed ~5GB
            # for the measurement alone, so a sub-1GB total is decisive proof
            # of linear memory. The measurement itself dominates elapsed.
            self.assertLess(peak_mb, 1000, f'child peak RSS {peak_mb:.0f}MB')
            self.assertLess(elapsed, 60, f'measurement took {elapsed:.1f}s')
            print(f'integration: elapsed={elapsed:.1f}s child-peak={peak_mb:.0f}MB')


if __name__ == '__main__':
    unittest.main()
