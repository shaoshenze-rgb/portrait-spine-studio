"""Geometry-derived phase assignment for soft chains and sibling modules (stage 2).

Synthetic rigs only — no accepted-production assets are read. The contract
under test:

1.  Wave propagation along a chain is proportional to rest arc length: link
    delays are monotonic in chain order and scale with segment lengths, never
    with the number of links or the parity of the index.
2.  Total tip lag is count-invariant: the same physical chain rigged with 2 or
    4 links arrives at the same tip lag.
3.  Sibling slot jitter is spatially normalized: adding sibling modules does
    not linearly extend the total phase spread budget.
"""
import math
import unittest

from src.pipeline.module_rig import resolve_module_motion, _soft_chain_link_fracs


def _module(mid, role, motion_type, parent, pivot, *, soft=False, nlinks=0, profile=None):
    item = {
        'id': mid, 'role': role, 'shape': 'soft' if soft else 'rigid',
        'parent': parent, 'bone': 'module_' + mid, 'pivot': list(pivot),
        'pieces': [mid + '_p0'], 'motion': 'required',
        'motionProfile': profile or ('soft_bend' if soft else 'breath'),
        'motionType': motion_type,
        'softBones': ['bend_%s%d' % (mid, i + 1) for i in range(nlinks)] if soft else [],
        'confidence': 0.95,
    }
    return item


def make_rig(*, chains, modules, body_h=1000.0):
    bones = [{'name': 'root', 'pos': [512, 1000], 'role': 'root'}]
    skin = {}
    for m in modules:
        parent_bone = ('module_' + m['parent']) if m['parent'] else 'root'
        bones.append({'name': m['bone'], 'parent': parent_bone, 'pos': list(m['pivot']), 'role': m['role']})
        for sb in m['softBones']:
            idx = int(sb.rsplit('bend_', 1)[-1].replace(m['id'], '')) if False else None
        for i, sb in enumerate(m['softBones']):
            prev = m['bone'] if i == 0 else m['softBones'][i - 1]
            bones.append({'name': sb, 'parent': prev})
        for piece in m['pieces']:
            if m['softBones']:
                skin[piece] = {'type': 'mesh', 'recipe': 'chain', 'chain': 'bend_' + m['id'], 'module_id': m['id'], 'piece_id': piece}
            else:
                skin[piece] = {'type': 'region', 'bone': m['bone'], 'module_id': m['id'], 'piece_id': piece}
    return {
        'body_height_px': body_h,
        'pose_type': 'airborne',
        'bones': bones,
        'chains': chains,
        'skin': skin,
        'moduleContract': {
            'sourceVersion': 2, 'version': 1, 'generalRig': True,
            'modules': modules, 'contacts': [], 'occlusions': [],
        },
    }


def base_modules(*, cloth_nlinks, extra=()):
    mods = [
        _module('torso', 'torso', 'rigid', None, [512, 400]),
        _module('cloth', 'cloth', 'soft', 'torso', [512, 600], soft=True, nlinks=cloth_nlinks),
    ]
    return mods + list(extra)


def h3_lag(motion, bone, duration=8.0):
    for amp, harmonic, phase in motion[bone]['rotate']:
        if harmonic == 3:
            return phase * duration / (2 * math.pi * harmonic)
    raise AssertionError('no h3 term on ' + bone)


class ChainWavePropagationTests(unittest.TestCase):
    PTS = [[512, 600], [512, 800], [662, 950], [512, 1100], [512, 1300]]

    def _rig(self, pts, nlinks):
        chains = {'bend_cloth': {'parent': 'module_cloth', 'pts': [list(p) for p in pts], 'count': len(pts) - 1}}
        return make_rig(chains=chains, modules=base_modules(cloth_nlinks=nlinks))

    def test_link_fracs_follow_arc_length(self):
        rig = self._rig(self.PTS, 4)
        bh, fracs = _soft_chain_link_fracs(rig, 'cloth', 4)
        seg_mid = math.dist((512, 800), (662, 950))
        total = 200 + seg_mid + seg_mid + 200
        self.assertAlmostEqual(bh, total / 1000.0, places=3)
        self.assertAlmostEqual(fracs[0], 200 / total, places=3)
        self.assertAlmostEqual(fracs[-1], 1.0, places=6)

    def test_link_lags_monotonic_and_arc_proportional(self):
        rig = self._rig(self.PTS, 4)
        motion = resolve_module_motion(rig, 'standard', duration=8.0)
        lags = [h3_lag(motion, 'bend_cloth%d' % (i + 1)) for i in range(4)]
        for prev, cur in zip(lags, lags[1:]):
            self.assertGreater(cur, prev)
        incs = [cur - prev for prev, cur in zip(lags, lags[1:])]
        # bent middle segments (~212px) carry more delay than the straight end (200px)
        self.assertGreater(incs[0], incs[-1] * 1.01)

    def test_tip_lag_count_invariant(self):
        pts2 = [[512, 600], [512, 900], [512, 1300]]
        pts4 = [[512, 600], [512, 750], [512, 900], [512, 1050], [512, 1300]]
        m2 = resolve_module_motion(self._rig(pts2, 2), 'standard', duration=8.0)
        m4 = resolve_module_motion(self._rig(pts4, 4), 'standard', duration=8.0)
        tip2 = h3_lag(m2, 'bend_cloth2')
        tip4 = h3_lag(m4, 'bend_cloth4')
        self.assertAlmostEqual(tip2, tip4, delta=0.02)

    def test_no_parity_hack_equal_segments_equal_increments(self):
        pts = [[512, 600], [512, 800], [512, 1000], [512, 1200]]
        motion = resolve_module_motion(self._rig(pts, 3), 'standard', duration=8.0)
        lags = [h3_lag(motion, 'bend_cloth%d' % (i + 1)) for i in range(3)]
        incs = [cur - prev for prev, cur in zip(lags, lags[1:])]
        self.assertAlmostEqual(incs[0], incs[1], delta=0.005)

    def test_fallback_uniform_when_geometry_missing(self):
        rig = self._rig(self.PTS, 4)
        rig['chains']['bend_cloth'] = {'parent': 'module_cloth', 'count': 4}
        bh, fracs = _soft_chain_link_fracs(rig, 'cloth', 4)
        self.assertEqual(bh, 0.0)
        self.assertEqual(fracs, [0.25, 0.5, 0.75, 1.0])
        motion = resolve_module_motion(rig, 'standard', duration=8.0)
        lags = [h3_lag(motion, 'bend_cloth%d' % (i + 1)) for i in range(4)]
        for prev, cur in zip(lags, lags[1:]):
            self.assertGreater(cur, prev)


class SiblingSpreadTests(unittest.TestCase):
    def _rig_with_siblings(self, count):
        extras = []
        chains = {'bend_cloth': {'parent': 'module_cloth', 'pts': [[512, 600], [512, 800], [512, 1100]], 'count': 2}}
        for i in range(1, count):
            x = 300 + 200 * i
            extras.append(_module('cloth%d' % i, 'cloth', 'soft', 'torso', [x, 600], soft=True, nlinks=2))
            chains['bend_cloth%d' % i] = {'parent': 'module_cloth%d' % i, 'pts': [[x, 600], [x, 800], [x, 1100]], 'count': 2}
        return make_rig(chains=chains, modules=base_modules(cloth_nlinks=2, extra=extras))

    def test_spread_budget_invariant_to_sibling_count(self):
        lags = {}
        for count in (2, 4):
            rig = self._rig_with_siblings(count)
            motion = resolve_module_motion(rig, 'standard', duration=8.0)
            ids = ['cloth'] + ['cloth%d' % i for i in range(1, count)]
            root_lags = {}
            for mid in ids:
                bone = 'bend_%s1' % mid
                link1 = h3_lag(motion, bone)
                # subtract the first link's travel share: total travel is
                # identical for all chains (same geometry), so differences in
                # bend_<mid>1 lags isolate the module root lag assignment.
                root_lags[mid] = link1
            lags[count] = root_lags
        spread2 = max(lags[2].values()) - min(lags[2].values())
        spread4 = max(lags[4].values()) - min(lags[4].values())
        self.assertAlmostEqual(spread2, spread4, delta=0.02)


if __name__ == '__main__':
    unittest.main()
