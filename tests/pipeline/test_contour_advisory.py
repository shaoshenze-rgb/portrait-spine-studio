"""Advisory decision inside build_contour_candidate.

The advisory flag only ever reaches this function through the eligibility-
checked p4-pending-review policy in run_preview (validated in
test_p4_review_policy.py). Advisory continues the preview with the over-limit
seam unbacked; the default path raises the hard gate before any preview work.
"""
import unittest
from unittest import mock
from pathlib import Path

from src.gates.p4_batch import P4_REVIEW_POLICY
from src.gates.human_preview import contour_backing_advisory_lines, review_warnings


def diagnostics_with_contour(contour, policy=None):
    result = {'cleanup': {'contour_backing': contour, 'warnings': []},
              'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0.0},
              'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}}}
    if policy:
        result['review_policy'] = policy
    return result


class AdvisoryWarningTextTest(unittest.TestCase):

    def test_advisory_warning_lists_seam_width_position_and_report(self):
        row = {'rear': 'coat_tail', 'front': 'body_core', 'required_width_px': 61,
               'contact_bbox': [2316, 2382, 2426, 2908]}
        contour = {'needs_review': [row], 'limit_px': 48, 'advisory': True}
        diagnostics = diagnostics_with_contour(contour, P4_REVIEW_POLICY)
        lines = contour_backing_advisory_lines(diagnostics)
        self.assertEqual(len(lines), 1)
        line = lines[0]
        self.assertIn('coat_tail', line)
        self.assertIn('body_core', line)
        self.assertIn('61 px', line)
        self.assertIn('2316', line)
        self.assertIn('limit-report.json', line)
        warnings = review_warnings(diagnostics)
        self.assertIn(line, warnings)

    def test_advisory_flag_alone_is_noop_without_needs_review(self):
        contour = {'needs_review': [], 'limit_px': 48, 'advisory': True}
        diagnostics = diagnostics_with_contour(contour, P4_REVIEW_POLICY)
        self.assertEqual(contour_backing_advisory_lines(diagnostics), [])


class AdvisoryDecisionTest(unittest.TestCase):
    """The exact decision inside build_contour_candidate: advisory continues,
    the default path raises the hard gate before any preview work."""

    def _run(self, **kwargs):
        from scripts.canvas_to_spine import build_contour_candidate
        report = {'needs_review': [{'rear': 'r', 'front': 'f', 'required_width_px': 61}],
                  'patches': [], 'slot_travel_px': {}}
        with mock.patch('src.pipeline.contour_backing.prepare_contour_backing',
                        return_value=('parts', dict(report))), \
             mock.patch('src.pipeline.contour_backing.measure_slot_travel', return_value={}), \
             mock.patch('src.pipeline.contour_backing.measure_contact_travel', return_value={}), \
             mock.patch('scripts.canvas_to_spine.SpineRenderer') as renderer, \
             mock.patch('pathlib.Path.write_text'), \
             mock.patch('pathlib.Path.mkdir'):
            renderer.return_value.sk = object()
            renderer.return_value.origin_x = renderer.return_value.origin_y = 0
            return build_contour_candidate('parts', {}, {'duration': 8.0, 'fps': 30},
                                           Path('out'), 'root', 'preset', 1.0, **kwargs)

    def test_non_advisory_over_limit_raises_vision_review(self):
        from src.studio.vision_schema import VisionReviewRequired
        with self.assertRaises(VisionReviewRequired) as caught:
            self._run()
        self.assertEqual(caught.exception.code, 'CONTOUR_BACKING_LIMIT')
        with self.assertRaises(VisionReviewRequired):
            self._run(advisory=False)

    def test_advisory_over_limit_marks_report_and_continues(self):
        parts, revised, result = self._run(advisory=True)
        self.assertTrue(result['advisory'])
        self.assertEqual(parts, 'parts')

    def test_advisory_parameter_must_be_boolean(self):
        from scripts.canvas_to_spine import build_contour_candidate
        with self.assertRaises(ValueError):
            build_contour_candidate('parts', {}, {}, Path('out'), 'root', 'preset', 1.0, advisory='yes')


if __name__ == '__main__':
    unittest.main()
