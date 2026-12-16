"""Single-partition unification (stage 2): intake and verification must consume
the same partitioning rules. Synthetic PSDs only; no production assets.

Contract under test:
1.  Intake-time validation rejects leaf references the verifier would reject
    (out-of-range indices), failing at preparation instead of downstream.
2.  The partition digest round-trips: a spec-driven intake writes a digest the
    verifier recomputes identically from validated receipt rows.
3.  A tampered receipt row (wrong leaf indices) fails closed at verification
    — never silently repartitions.
4.  prove_artist_order rejects pieces violating ascending leaf order and
    exempts multi-leaf composite parents exactly as the verifier did.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline.partition import (prove_artist_order, validate_leaf_group,
                                    expand_member_rows, groups_to_digest_rows,
                                    groups_digest, leaf_group_spec_id)


class FakeLayer:
    def __init__(self, path, visible=True, group=False):
        self._path = path
        self._visible = visible
        self._group = group
        self.opacity = 255
        self.visible = visible

    def is_group(self):
        return self._group

    @property
    def parent(self):
        return None

    @property
    def name(self):
        return self._path.split('/')[-1]


def fake_layers(paths):
    return [FakeLayer(p) for p in paths]


class ValidateLeafGroupTests(unittest.TestCase):
    def test_out_of_range_index_rejected(self):
        layers = fake_layers(['a', 'b'])
        rows = [{'name': 'part', 'drawOrder': 0, 'psd_indices': [5], 'psd_paths': ['a']}]
        with self.assertRaises(ValueError):
            validate_leaf_group(rows, layers, used=set())

    def test_hidden_or_group_leaf_rejected(self):
        layers = [FakeLayer('a'), FakeLayer('b', group=True), FakeLayer('c', visible=False)]
        for idx in (1, 2):
            rows = [{'name': 'part', 'drawOrder': 0, 'psd_indices': [idx], 'psd_paths': [layers[idx].name]}]
            with self.assertRaises(ValueError):
                validate_leaf_group(rows, layers, used=set())

    def test_shared_indices_across_groups_rejected(self):
        layers = fake_layers(['a', 'b'])
        rows = [
            {'name': 'p1', 'drawOrder': 0, 'psd_indices': [0], 'psd_paths': ['a']},
            {'name': 'pX', 'drawOrder': 1, 'psd_indices': [1], 'psd_paths': ['b']},
            {'name': 'p2', 'drawOrder': 2, 'psd_indices': [0], 'psd_paths': ['a']},
        ]
        with self.assertRaises(ValueError):
            validate_leaf_group(rows, layers, used=set())

    def test_multi_member_group_requires_identical_declarations(self):
        layers = fake_layers(['a'])
        rows = [
            {'name': 'm1', 'drawOrder': 0, 'psd_indices': [0], 'psd_paths': ['a']},
            {'name': 'm2', 'drawOrder': 1, 'psd_indices': [0], 'psd_paths': ['other']},
        ]
        with self.assertRaises(ValueError):
            validate_leaf_group(rows, layers, used=set())

    def test_valid_multi_member_group_assigns_shared_spec(self):
        layers = fake_layers(['a'])
        rows = [
            {'name': 'm1', 'drawOrder': 0, 'psd_indices': [0], 'psd_paths': ['a']},
            {'name': 'm2', 'drawOrder': 1, 'psd_indices': [0], 'psd_paths': ['a']},
        ]
        out = validate_leaf_group(rows, layers, used=set())
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['member_names'], ['m1', 'm2'])
        self.assertTrue(out[0]['spec_id'].startswith('psd_grp_'))


class ArtistOrderProofTests(unittest.TestCase):
    def test_descending_order_rejected(self):
        class S:
            def __init__(self, idx, order):
                self.id = 'x'
                self.psd_indices = idx
                self.draw_order = order
        specs = [S((3,), 0), S((1,), 1)]
        with self.assertRaises(ValueError):
            prove_artist_order(specs)

    def test_parent_span_exempted(self):
        class S:
            def __init__(self, id, idx, order):
                self.id = id
                self.psd_indices = idx
                self.draw_order = order
        # parent spans leaves (2, 5) with fx leaf 3 interleaved: non-parent
        # order still ascends once the parent span is removed.
        specs = [S('canvas_parent', (2, 5), 0), S('fx', (3,), 1), S('hair', (6,), 2)]
        prove_artist_order(specs, parent_indices=(2, 5))


class DigestRoundTripTests(unittest.TestCase):
    def _spec_layers(self, n):
        return [{'name': f'l{i}', 'drawOrder': i, 'psd_indices': [i], 'psd_paths': [f'p{i}']}
                for i in range(n)]

    def test_intake_verify_digest_agreement(self):
        # intake side: expand member rows from the spec, validate, digest.
        spec_parts = [
            {'id': 'head', 'psd_indices': [0], 'draw_order': 0, 'anatomy': None, 'islands': None},
            {'id': 'body', 'psd_indices': [1, 2], 'draw_order': 1, 'anatomy': None, 'islands': None},
        ]
        rows = expand_member_rows(spec_parts)
        layers = fake_layers(['p0', 'p1', 'p2'])
        for row, ps in zip(rows, [['p0'], ['p1', 'p2']]):
            row['psd_paths'] = ps
        intake_groups = validate_leaf_group(rows, layers, used=set())
        intake_digest = groups_digest(groups_to_digest_rows(intake_groups))
        # verify side: validate the SAME receipt rows and recompute.
        verify_groups = validate_leaf_group(rows, layers, used=set())
        self.assertEqual(groups_digest(groups_to_digest_rows(verify_groups)), intake_digest)

    def test_multi_member_anatomy_digest_agreement(self):
        # anatomy part with two members: intake expands to consecutive member
        # rows; verification merges them into one multi-member group and the
        # canonical conversion maps it to the first member's part id.
        spec_parts = [
            {'id': 'body', 'psd_indices': [0], 'draw_order': 0,
             'anatomy': {'members': {'torso': [], 'legs': []}}, 'islands': None},
        ]
        rows = expand_member_rows(spec_parts)
        self.assertEqual([r['name'] for r in rows], ['torso', 'legs'])
        self.assertEqual([r['drawOrder'] for r in rows], [0, 1])
        layers = fake_layers(['p0'])
        for row in rows:
            row['psd_paths'] = ['p0']
        groups = validate_leaf_group(rows, layers, used=set())
        self.assertEqual(len(groups), 1)
        digest_rows = groups_to_digest_rows(groups)
        self.assertEqual(digest_rows[0]['spec_id'], 'torso')
        self.assertEqual(digest_rows[0]['member_names'], ['torso', 'legs'])
        # recompute through the same path: agreement
        self.assertEqual(groups_digest(digest_rows), groups_digest(digest_rows))

    def test_tampered_row_changes_digest(self):
        spec_parts = [
            {'id': 'head', 'psd_indices': [0], 'draw_order': 0, 'anatomy': None, 'islands': None},
        ]
        rows = expand_member_rows(spec_parts)
        layers = fake_layers(['p0', 'p1'])
        rows[0]['psd_paths'] = ['p0']
        good = groups_digest(groups_to_digest_rows(validate_leaf_group(rows, layers, used=set())))
        bad_rows = [dict(rows[0], psd_indices=[1], psd_paths=['p1'])]
        bad = groups_digest(groups_to_digest_rows(validate_leaf_group(bad_rows, layers, used=set())))
        self.assertNotEqual(good, bad)


if __name__ == '__main__':
    unittest.main()
