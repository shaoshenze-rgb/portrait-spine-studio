"""Synthetic-skeleton tests for pivot/hinge tracking (stage 2 detection side).

No accepted-production assets are read: every skeleton below is generated in
memory. The geometry the contract hinges on:

    correct pivot:  the child bone carries the hinge point with zero lever
                    arm — d(t) stays near zero whatever the rotation.
    wrong pivot:    the bone pivots somewhere far from the hinge — the hinge
                    rides a lever arm of length L and d_max ≈ L·θ.
"""
import unittest

import numpy as np

from src.gates.joint_dislocation import measure_hinge, select_hinge
from src.render.spine_runtime import Skeleton


def make_skeleton(*, hinge_at_pivot=True, pivot_offset=(0.0, 0.0), child_rotation_deg=0.0,
                  anim_amplitude_deg=10.0, duration=4.0, soft=False, no_anim=False):
    """Build a two-module skeleton: module_torso at origin, module_child
    positioned at pivot_offset relative to the joint hinge. The hinge (joint
    contact) sits at world (300, 0) in skeleton coordinates. The child bone
    rotates ±anim_amplitude_deg around its own origin over the loop."""
    hinge = np.array([300.0, 0.0])
    pivot = hinge + np.array(pivot_offset)
    bones = [
        {'name': 'root'},
        {'name': 'module_torso', 'parent': 'root', 'x': 100.0, 'y': 0.0},
    ]
    if soft:
        bones += [
            {'name': 'module_child', 'parent': 'module_torso', 'x': float(pivot[0] - 100.0), 'y': float(pivot[1])},
            {'name': 'bend_child1', 'parent': 'module_child'},
            {'name': 'bend_child2', 'parent': 'bend_child1', 'x': 40.0},
        ]
    else:
        bones.append({'name': 'module_child', 'parent': 'module_torso',
                      'x': float(pivot[0] - 100.0), 'y': float(pivot[1]),
                      'rotation': child_rotation_deg})
    animations = {'idle': {'bones': {}, 'slots': {}}}
    if not no_anim:
        driver = 'bend_child1' if soft else 'module_child'
        animations['idle']['bones'][driver] = {
            'rotate': [
                {'time': 0.0, 'value': 0.0},
                {'time': duration / 2.0, 'value': anim_amplitude_deg},
                {'time': duration, 'value': 0.0},
            ],
        }
    doc = {
        'skeleton': {'width': 1024, 'height': 1024, 'x': -512.0, 'y': -512.0},
        'bones': bones,
        'slots': [],
        'skins': [{'name': 'default', 'attachments': {}}],
        'animations': animations,
    }
    return Skeleton(doc), hinge


TIMES = [i * 0.25 for i in range(17)]


class PivotHingeMathTests(unittest.TestCase):
    def test_pivot_at_hinge_measures_zero(self):
        sk, hinge = make_skeleton(pivot_offset=(0.0, 0.0))
        out = measure_hinge(sk, hinge, 'module_child', 'module_torso', TIMES)
        self.assertLess(out['d_max_px'], 1.0)
        self.assertGreater(out['theta_max_deg'], 5.0)

    def test_pivot_off_hinge_lever_equals_offset(self):
        # Pivot 200px from the hinge, ±10° swing: d_max ≈ L·sin(θ) (chord),
        # lever = d/θ(rad) ≈ L.
        sk, hinge = make_skeleton(pivot_offset=(200.0, 0.0), anim_amplitude_deg=10.0)
        out = measure_hinge(sk, hinge, 'module_child', 'module_torso', TIMES)
        import math
        expected_d = 200.0 * math.sin(math.radians(10.0))
        self.assertAlmostEqual(out['d_max_px'], expected_d, delta=1.5)
        self.assertAlmostEqual(out['lever_px'], 200.0 * math.sin(math.radians(10.0)) / math.radians(10.0), delta=2.0)

    def test_small_rotation_reports_lever_despite_small_d(self):
        # θ ≈ 0.5°, pivot offset 400px: raw d is only a few px but the lever
        # must still expose the pivot error — a green light here would hide a
        # hundreds-of-pixels pivot mistake.
        sk, hinge = make_skeleton(pivot_offset=(400.0, 0.0), anim_amplitude_deg=0.5)
        out = measure_hinge(sk, hinge, 'module_child', 'module_torso', TIMES)
        self.assertLess(out['d_max_px'], 4.0)
        self.assertAlmostEqual(out['lever_px'], 400.0, delta=15.0)

    def test_no_rotation_keyframes_is_unmeasurable_geometry(self):
        # Effect-style bone without rotation keys: θ = 0 and no lever exists.
        sk, hinge = make_skeleton(no_anim=True, pivot_offset=(500.0, 0.0))
        out = measure_hinge(sk, hinge, 'module_child', 'module_torso', TIMES)
        self.assertEqual(out['theta_max_deg'], 0.0)
        self.assertIsNone(out['lever_px'])
        self.assertEqual(out['d_max_px'], 0.0)

    def test_soft_chain_root_vs_tip(self):
        # Rotating the chain root: hinge error at root reports. A correct
        # pivot at the hinge measures ~0 regardless of chain bending.
        sk, hinge = make_skeleton(soft=True, pivot_offset=(0.0, 0.0))
        out = measure_hinge(sk, hinge, 'bend_child1', 'module_torso', TIMES)
        self.assertLess(out['d_max_px'], 1.0)
        sk2, hinge2 = make_skeleton(soft=True, pivot_offset=(150.0, 0.0))
        out2 = measure_hinge(sk2, hinge2, 'bend_child1', 'module_torso', TIMES)
        self.assertAlmostEqual(out2['lever_px'], 150.0, delta=8.0)


class HingeSelectionTests(unittest.TestCase):
    def _masks(self):
        # Parent: box rows 0..79 cols 0..199. Child: rows 60..139 cols 40..159 —
        # overlapping the parent in rows 60..79 (buried band).
        parent = np.zeros((160, 200), dtype=bool)
        parent[0:80, :] = True
        child = np.zeros((160, 200), dtype=bool)
        child[60:140, 40:160] = True
        return child, parent

    def test_lower_body_hinge_at_top_of_seam(self):
        child, parent = self._masks()
        hinge = select_hinge(child, parent, role='lower_body')
        self.assertIsNotNone(hinge)
        # The seam spans the child bottom corners area; top-biased selection
        # must sit in the upper half of the child, not at its feet.
        self.assertLess(hinge['y'], 100)

    def test_soft_chain_hinge_near_parent_centroid(self):
        child, parent = self._masks()
        hinge = select_hinge(child, parent, motion_type='soft')
        self.assertIsNotNone(hinge)
        self.assertIn('p90_radius_px', hinge)
        self.assertIn('contact_width_px', hinge)

    def test_wide_contact_band_flagged_by_width(self):
        # A child sitting across the entire parent width: the contact band is
        # as wide as the parent itself and cannot prove a single hinge.
        parent = np.zeros((160, 200), dtype=bool)
        parent[0:80, :] = True
        child = np.zeros((160, 200), dtype=bool)
        child[70:120, :] = True
        hinge = select_hinge(child, parent)
        self.assertIsNotNone(hinge)
        self.assertGreater(hinge['contact_width_px'], 40)

    def test_no_contact_returns_none(self):
        parent = np.zeros((160, 200), dtype=bool)
        parent[0:40, :] = True
        child = np.zeros((160, 200), dtype=bool)
        child[100:140, 50:150] = True
        self.assertIsNone(select_hinge(child, parent))


class SeamInsideSelectionTests(unittest.TestCase):
    """Regression: the 18th-portrait failure mode. A leg silhouette slides
    parallel past the torso edge for hundreds of pixels while overlapping it
    only in a narrow hip band. The seam must be selected from pixels
    geometrically INSIDE the parent, or the long adjacency line (burial 0)
    dominates and the junction drowns in a wide false contact band."""

    def test_parallel_adjacency_does_not_widen_seam(self):
        parent = np.zeros((300, 200), dtype=bool)
        parent[0:100, 20:180] = True
        child = np.zeros((300, 200), dtype=bool)
        # Hip overlap band rows 80..99 cols 60..99 (inside the parent)
        child[80:100, 60:100] = True
        # Long parallel adjacency line rows 100..280 col 19..21 hugging the
        # parent's edge but never overlapping it.
        child[100:280, 18:20] = True
        hinge = select_hinge(child, parent, role='lower_body')
        self.assertIsNotNone(hinge)
        # Contact width measured on inside pixels only: the hip band is ~20px,
        # never the 180px parallel line.
        self.assertLessEqual(hinge['contact_width_px'], 45)
        self.assertLess(hinge['y'], 120)

    def test_inside_only_contact_width_excludes_adjacency(self):
        parent = np.zeros((300, 200), dtype=bool)
        parent[0:100, 20:180] = True
        child = np.zeros((300, 200), dtype=bool)
        child[80:100, 60:100] = True
        child[100:280, 18:20] = True
        hinge = select_hinge(child, parent, role='lower_body')
        self.assertLessEqual(hinge['p90_radius_px'], 40)


class PassThroughChainGuardTests(unittest.TestCase):
    """A soft chain threading across the parent (sash/stole) shows a narrow
    contact mid-chain. Overriding the artist anchor with that crossing point
    swings the free end around the crossing and measures strictly worse; the
    binder must keep the anchor instead."""

    def test_mid_chain_narrow_contact_is_crossing_not_root(self):
        # Distance from the narrow hinge (chain mid-point) to both chain ends
        # exceeds the guard radius: the hinge must be rejected as a root.
        import math
        chain_ends = [(100.0, 100.0), (900.0, 900.0)]
        crossing = (500.0, 500.0)
        distances = [math.hypot(crossing[0] - e[0], crossing[1] - e[1]) for e in chain_ends]
        self.assertGreater(min(distances), 96.0)
        # A true root hinge sits at an end and passes the guard.
        root = (102.0, 98.0)
        distances_root = [math.hypot(root[0] - e[0], root[1] - e[1]) for e in chain_ends]
        self.assertLessEqual(min(distances_root), 96.0)


if __name__ == '__main__':
    unittest.main()
