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

    def test_advisory_displacement_warning_is_worded_as_a_hint(self):
        row = {'rear': 'cape_r', 'front': 'torso', 'required_width_px': 225,
               'contact_bbox': [830, 1241, 1327, 2453], 'relative_travel_px': 223.}
        contour = {'needs_review': [], 'displacement_warnings': [row], 'limit_px': 32, 'advisory': True}
        diagnostics = diagnostics_with_contour(contour, P4_REVIEW_POLICY)
        lines = contour_backing_advisory_lines(diagnostics)
        self.assertEqual(len(lines), 1)
        self.assertIn('位移提示', lines[0])
        self.assertIn('不代表已经露底', lines[0])
        self.assertIn('不阻塞', lines[0])
        self.assertNotIn('需补底', lines[0])
        self.assertNotIn('limit-report.json', lines[0])
        self.assertIn(lines[0], review_warnings(diagnostics))

    def test_advisory_flag_alone_is_noop_without_needs_review(self):
        contour = {'needs_review': [], 'limit_px': 48, 'advisory': True}
        diagnostics = diagnostics_with_contour(contour, P4_REVIEW_POLICY)
        self.assertEqual(contour_backing_advisory_lines(diagnostics), [])


class AdvisoryDecisionTest(unittest.TestCase):
    """The exact decision inside build_contour_candidate: advisory continues,
    the default path raises the hard gate before any preview work."""

    def _run(self, exposure=None, **kwargs):
        from scripts.canvas_to_spine import build_contour_candidate
        report = {'needs_review': [], 'patches': [], 'slot_travel_px': {},
                  'displacement_warnings': [{'rear': 'r', 'front': 'f', 'required_width_px': 61}]}
        passed = {'enclosed_holes_max': 0, 'time_s': 0.0, 'frames': 2, 'passed': True}
        with mock.patch('src.pipeline.contour_backing.prepare_contour_backing',
                        return_value=('parts', dict(report))), \
             mock.patch('src.pipeline.contour_backing.measure_slot_travel', return_value={}), \
             mock.patch('src.pipeline.contour_backing.measure_contact_travel', return_value={}), \
             mock.patch('src.pipeline.contour_backing.measure_motion_exposure',
                        return_value=exposure or passed), \
             mock.patch('scripts.canvas_to_spine.SpineRenderer') as renderer, \
             mock.patch('pathlib.Path.write_text'), \
             mock.patch('pathlib.Path.mkdir'):
            renderer.return_value.sk = object()
            renderer.return_value.origin_x = renderer.return_value.origin_y = 0
            return build_contour_candidate('parts', {}, {'duration': 8.0, 'fps': 30},
                                           Path('out'), 'root', 'preset', 1.0, **kwargs)

    def test_real_exposure_blocks_even_when_advisory(self):
        from src.studio.vision_schema import VisionReviewRequired
        holes = {'enclosed_holes_max': 12, 'time_s': 1.0, 'frames': 2, 'passed': False}
        for advisory in (False, True):
            with self.assertRaises(VisionReviewRequired) as caught:
                self._run(exposure=holes, advisory=advisory)
            self.assertEqual(caught.exception.code, 'CONTOUR_BACKING_LIMIT')

    def test_displacement_alone_does_not_block(self):
        parts, revised, result = self._run()
        self.assertEqual(parts, 'parts')
        self.assertFalse(result.get('advisory'))
        self.assertTrue(result['motion_exposure']['passed'])

    def test_advisory_displacement_marks_report_and_continues(self):
        parts, revised, result = self._run(advisory=True)
        self.assertTrue(result['advisory'])
        self.assertEqual(parts, 'parts')

    def test_exposure_is_measured_on_the_backed_rig(self):
        from scripts.canvas_to_spine import build_contour_candidate
        from src.studio.vision_schema import VisionReviewRequired

        def run(exposure):
            report = {'needs_review': [], 'patches': [{'front': 'f', 'rear': 'r'}], 'slot_travel_px': {}}
            first, second = mock.Mock(), mock.Mock()
            measured = []
            first.frame.return_value = object()
            second.frame.return_value = object()
            first.sk = object()
            first.origin_x = first.origin_y = 0
            with mock.patch('src.pipeline.contour_backing.prepare_contour_backing',
                            return_value=(Path('backed-parts'), dict(report))), \
                 mock.patch('src.pipeline.contour_backing.measure_slot_travel', return_value={}), \
                 mock.patch('src.pipeline.contour_backing.measure_contact_travel', return_value={}), \
                 mock.patch('src.pipeline.contour_backing.measure_motion_exposure',
                            side_effect=lambda renderer, *a: measured.append(renderer) or dict(exposure)), \
                 mock.patch('scripts.canvas_to_spine.SpineRenderer', side_effect=[first, second]), \
                 mock.patch('scripts.canvas_to_spine.compile_canvas_layer_bindings', return_value={'character': 'x'}), \
                 mock.patch('scripts.canvas_to_spine.build_rig'), \
                 mock.patch('scripts.canvas_to_spine._diff', return_value={'maxRGBA': 0, 'pixelsOver2': 0}), \
                 mock.patch('pathlib.Path.write_text'), \
                 mock.patch('pathlib.Path.mkdir'), \
                 mock.patch('pathlib.Path.rename'):
                return measured, second, build_contour_candidate(
                    'parts', {}, {'duration': 8.0, 'fps': 30, 'character': 'x'},
                    Path('out'), 'root', 'preset', 1.0)

        passed = {'enclosed_holes_max': 0, 'time_s': 0.0, 'frames': 2, 'passed': True}
        measured, candidate, (parts, _, report) = run(passed)
        self.assertEqual(parts, Path('backed-parts'))
        self.assertEqual(len(measured), 1)
        self.assertIs(measured[0], candidate)
        self.assertTrue(report['motion_exposure']['passed'])

        holes = {'enclosed_holes_max': 7, 'time_s': 1.0, 'frames': 2, 'passed': False}
        with self.assertRaises(VisionReviewRequired) as caught:
            run(holes)
        self.assertEqual(caught.exception.code, 'CONTOUR_BACKING_LIMIT')

    def test_advisory_parameter_must_be_boolean(self):
        from scripts.canvas_to_spine import build_contour_candidate
        with self.assertRaises(ValueError):
            build_contour_candidate('parts', {}, {}, Path('out'), 'root', 'preset', 1.0, advisory='yes')


if __name__ == '__main__':
    unittest.main()
