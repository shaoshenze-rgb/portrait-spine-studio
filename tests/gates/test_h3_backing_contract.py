"""Stage-2 closure tests for H3 backing integrity.

The calibrated decision is deliberately narrow: no gradient-domain NCC or
pixel statistic may turn H3 red, visible backing must surface as a
human-review yellow, and the evidence chain must produce backing/foreground
comparison images for every complete backing patch.
"""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.gates.contract import evaluate
from src.gates.evidence import write_evidence_pack
from src.gates.produce_tail import collect_backing_pairs


def _base_diagnostics():
    return {
        'original_rest_composite_diff': {'maxRGBA': 1},
        'motion_floor': {'independent_motion_groups': {'review_moving_count': 2}},
        'dynamic_checks': {'rigid_max_singular_deviation': 0.0,
                           'new_gap': {'area_px': 0}},
        'loop_seam_max_diff': 0,
        'files': {'hero.spine.json': 1},
    }


def _with_backing(patches):
    diagnostics = _base_diagnostics()
    diagnostics['cleanup'] = {'contour_backing': {'patches': patches, 'backing_todo': []}}
    return diagnostics


class H3BackingGateTests(unittest.TestCase):
    def test_backing_presence_never_turns_h3_red(self):
        diagnostics = _with_backing([
            {'front': 'front_a', 'rear': 'rear_a', 'contact_bbox': [0, 0, 4, 4]},
        ])
        verdict = evaluate(diagnostics, joint_report={'measured': True, 'pairs': []},
                           canvas_size=(64, 64), export_valid=True)
        self.assertTrue(verdict['hard']['H3_backing_integrity']['pass'])
        self.assertNotIn('H3_backing_integrity', verdict['hard_failures'])
        self.assertNotEqual(verdict['traffic_light'], 'red')
        self.assertIn('backing_review_required', {row['code'] for row in verdict['warn']})

    def test_no_backing_has_no_backing_review_warning(self):
        verdict = evaluate(_base_diagnostics(), joint_report={'measured': True, 'pairs': []},
                           canvas_size=(64, 64), export_valid=True)
        self.assertNotIn('backing_review_required', {row['code'] for row in verdict['warn']})
        self.assertTrue(verdict['hard']['H3_backing_integrity']['pass'])

    def test_backing_metrics_record_statistical_detector_disabled(self):
        diagnostics = _with_backing([
            {'front': 'front_a', 'rear': 'rear_a', 'contact_bbox': [0, 0, 4, 4]},
        ])
        verdict = evaluate(diagnostics, joint_report={'measured': True, 'pairs': []},
                           canvas_size=(64, 64), export_valid=True)
        metrics = verdict['hard']['H3_backing_integrity']['metrics']
        self.assertEqual(metrics['red_detection'], 'disabled_no_statistical_detector')
        self.assertEqual(metrics['backing_patches'], 1)


class BackingEvidenceChainTests(unittest.TestCase):
    def test_complete_pairs_are_never_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'production'
            backing_dir = out / 'contour-backing' / 'layers'
            backing_dir.mkdir(parents=True)
            front = root / 'front.png'
            Image.new('RGBA', (40, 40), (200, 20, 20, 255)).save(front)
            patches = []
            for index in range(7):
                rear = backing_dir / 'rear_{}.png'.format(index)
                Image.new('RGBA', (40, 40), (20, 200, 20, 255)).save(rear)
                patches.append({'rear': 'rear_{}'.format(index), 'front': 'front_{}'.format(index),
                                'contact_bbox': [2, 2, 12, 12]})
            patches.append({'rear': 'rear_missing', 'front': 'front_missing',
                            'contact_bbox': [2, 2, 12, 12]})
            diagnostics = _with_backing(patches)
            pairs = collect_backing_pairs(diagnostics, {'source': str(front)}, out)
            self.assertEqual(len(pairs), 7)

            rig = root / 'rig'
            (rig / 'images').mkdir(parents=True)
            Image.new('RGBA', (4, 4), (1, 2, 3, 255)).save(rig / 'images' / 'part.png')
            inventory = write_evidence_pack(out, renderer=None, rig_dir=rig, joint_report=None,
                                            backing_pairs=pairs)
            self.assertEqual(len(inventory['backing']), 7)
            for index in range(7):
                self.assertTrue((out / 'evidence' / 'backing' / 'backing-audit-{:02d}.png'.format(index)).is_file())


if __name__ == '__main__':
    unittest.main()
