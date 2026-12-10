"""The p4-pending-review policy contract.

Preview production for the approved P4 10-31 batch blocks only on the two
hard gates (rest-frame pixel fidelity, two independent moving groups); every
other measured pressure is a per-portrait note. Signoff, lock and export never
consume lenient preview-time values: eligibility is a trusted roster, contour
rejections are hard failures everywhere, and P4 diagnostics store no lenient
general_rig_gates.
"""
import unittest
from unittest import mock
import json
import os
import shutil
import tempfile
from pathlib import Path

from src.gates.human_preview import (contour_backing_advisory_lines, contour_backing_rejected,
                                     dynamic_gap_lines, general_rig_review_gates,
                                     has_contour_backing_limit, is_p4_pending_review,
                                     planted_tip_lines, review_warnings)
from src.gates.p4_batch import P4_REVIEW_POLICY, is_p4_review_character

ROOT2 = Path(__file__).resolve().parents[2]


def diagnostics_with_contour(contour, policy=None):
    result = {'cleanup': {'contour_backing': contour, 'warnings': []},
              'dynamic_checks': {'new_gap': {'area_px': 0}, 'rigid_max_singular_deviation': 0.0},
              'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}}}
    if policy:
        result['review_policy'] = policy
    return result


class TrustedRosterTest(unittest.TestCase):

    def test_roster_is_exactly_the_approved_batch(self):
        for member in ('10', '11', '12', '13', '14', '15', '16', '17', '18',
                       '20', '21', '22', '23', '24', '25', '27', '28', '29', '30', '31'):
            self.assertTrue(is_p4_review_character(member), member)
        for outsider in ('19', '26', '01', '9', '32', 'hero', '', '10 '):
            self.assertFalse(is_p4_review_character(outsider), outsider)


class SignoffIgnoresAdvisoryTest(unittest.TestCase):

    def setUp(self):
        self.row = {'rear': 'coat_tail', 'front': 'body_core', 'required_width_px': 61,
                    'contact_bbox': [2316, 2382, 2426, 2908]}

    def test_signoff_check_never_honours_advisory_marker(self):
        # Even if a stored diagnostic carries advisory=True, the strict signoff
        # vocabulary must still report the over-limit backing.
        for policy in (None, P4_REVIEW_POLICY):
            contour = {'needs_review': [self.row], 'limit_px': 48, 'advisory': True}
            diagnostics = diagnostics_with_contour(contour, policy)
            self.assertTrue(has_contour_backing_limit(diagnostics), policy)
            self.assertIs(general_rig_review_gates(diagnostics, grip_failures=[])['no_gaps'], False)

    def test_advisory_warning_lines_require_p4_policy(self):
        contour = {'needs_review': [self.row], 'limit_px': 48, 'advisory': True}
        without_policy = diagnostics_with_contour(contour)
        self.assertEqual(contour_backing_advisory_lines(without_policy), [])
        with_policy = diagnostics_with_contour(contour, P4_REVIEW_POLICY)
        lines = contour_backing_advisory_lines(with_policy)
        self.assertEqual(len(lines), 1)
        self.assertIn('coat_tail', lines[0])
        self.assertIn('2316', lines[0])

    def test_contour_rejection_is_reported_and_never_hidden(self):
        contour = {'needs_review': [], 'rejected': 'rendered_rest_changed'}
        diagnostics = diagnostics_with_contour(contour, P4_REVIEW_POLICY)
        self.assertTrue(contour_backing_rejected(diagnostics))
        warnings = review_warnings(diagnostics)
        self.assertTrue(any('拒收' in line for line in warnings))


class PreviewPolicyValidationTest(unittest.TestCase):

    def _parts_with_sha(self, sha):
        tmp = tempfile.TemporaryDirectory()
        parts = Path(tmp.name)
        (parts / 'parts.json').write_text(json.dumps({'originalSourceSHA256': sha}))
        self.addCleanup(tmp.cleanup)
        return parts

    def test_p4_sha_binding_rejects_foreign_artwork(self):
        # A self-reported batch id carrying another portrait's material must
        # fail closed before any preview work begins.
        from scripts.canvas_to_spine import run_preview
        parts = self._parts_with_sha('0' * 64)
        with self.assertRaises(ValueError) as caught:
            run_preview(parts, 'plan', 'out', character='10', review_policy=P4_REVIEW_POLICY)
        self.assertIn('does not match', str(caught.exception))

    def test_p4_sha_binding_accepts_registered_artwork(self):
        # The registered 10 foreground SHA passes verification; the run then
        # fails later for unrelated missing files, proving the identity gate
        # itself did not fire.
        from scripts.canvas_to_spine import run_preview
        parts = self._parts_with_sha('7bde69a92c85d44b7f0fe07f07fff3513174b18eb7a95fd5082c00948e963a5f')
        out = Path(parts) / 'production'
        with self.assertRaises((FileNotFoundError, OSError, KeyError, ValueError)) as caught:
            run_preview(parts, Path(parts) / 'missing-plan.json', out,
                        character='10', review_policy=P4_REVIEW_POLICY)
        message = str(caught.exception)
        self.assertNotIn('does not match', message)
        self.assertNotIn('no registered', message)

    def test_unregistered_member_fails_closed(self):
        # Member 15 is registered in the batch manifest now, so the missing-
        # entry path is exercised against a manifest copy that lacks it: the
        # gate must still fail closed rather than infer rights.
        from src.gates.p4_batch import verify_p4_material
        with tempfile.TemporaryDirectory() as tmp:
            manifest = json.loads((Path('docs/contracts/p4-batch-manifest.json')).read_text())
            manifest['characters'].pop('15', None)
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError) as caught:
                verify_p4_material('15', '0' * 64, path=path)
        self.assertIn('no registered foreground SHA-256', str(caught.exception))

    def test_p4_policy_rejects_ineligible_character(self):
        from scripts.canvas_to_spine import run_preview
        with self.assertRaises(ValueError) as caught:
            run_preview('parts', 'plan', 'out', character='19', review_policy=P4_REVIEW_POLICY)
        self.assertIn('not eligible', str(caught.exception))

    def test_unknown_policy_rejected(self):
        from scripts.canvas_to_spine import run_preview
        with self.assertRaises(ValueError):
            run_preview('parts', 'plan', 'out', character='10', review_policy='lenient-everything')


class P4StagingPublishTest(unittest.TestCase):
    """The run_preview staging contract: render into a fresh private staging
    directory, verify the two hard gates, publish with one rename; failures are
    quarantined and never reach the output path."""

    SHA10 = '7bde69a92c85d44b7f0fe07f07fff3513174b18eb7a95fd5082c00948e963a5f'

    def _setup(self, tmp):
        work = Path(tmp)
        parts = work / 'parts'
        parts.mkdir()
        (parts / 'parts.json').write_text(json.dumps({'originalSourceSHA256': self.SHA10}))
        return work, parts

    def _run(self, work, parts, impl):
        import scripts.canvas_to_spine as c2s
        with mock.patch.object(c2s, '_run_preview_impl', side_effect=impl) as patched:
            result = None
            error = None
            try:
                result = c2s.run_preview(parts, work / 'plan.json', work / 'production',
                                         character='10', review_policy=P4_REVIEW_POLICY)
            except Exception as exc:
                error = exc
            return result, error, patched

    def test_publish_happy_path_renames_staging_into_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)

            def impl(parts_dir, plan_path, out_dir, **kwargs):
                self.assertIn('.preview-staging-', str(out_dir))
                Path(out_dir, 'marker.txt').write_text('rendered')
                return {'review_gates': {'original_rest': True, 'independent_motion': True}}

            result, error, patched = self._run(work, parts, impl)
            self.assertIsNone(error)
            self.assertTrue((work / 'production' / 'marker.txt').is_file())
            self.assertFalse(list(work.glob('.preview-staging-*')))
            self.assertFalse(list(work.glob('.preview-failed-*')))
            # The staging directory is the impl's output root: the publish
            # happened exactly once, through the wrapper's single rename.
            self.assertTrue(Path(patched.call_args.args[2]).name.startswith('.preview-staging-'))


    def test_publish_rewrites_staging_absolute_paths_in_json_payloads(self):
        import scripts.canvas_to_spine as c2s
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)
            captured = {}

            def impl(parts_dir, plan_path, out_dir, **kwargs):
                out = Path(out_dir)
                material = out / 'contour-backing' / 'material'
                material.mkdir(parents=True)
                (material / 'piece.png').write_bytes(b'png')
                (material / 'parts.json').write_text(json.dumps({
                    'source': str(material / 'setup_composite.png'),
                    'parts': [{'canvasLayer': {'image': str(material / 'piece.png')}}]}))
                (out / 'rig').mkdir()
                (out / 'rig-spec').mkdir()
                (out / 'rig' / 'rig-build-report.json').write_text(json.dumps({'partsDir': str(material)}))
                (out / 'rig-spec' / 'rig-spec.json').write_text(json.dumps({'mask': str(out / 'rig-spec' / 'mask.png')}))
                (out / 'motion-plan.json').write_text(json.dumps({'modules': []}))
                diagnostics = {
                    'parts_dir': str(material),
                    'nested': [{'mask': str(out / 'rig-spec' / 'mask.png')}],
                    'review_gates': {'original_rest': True, 'independent_motion': True}}
                (out / 'preview-diagnostics.json').write_text(json.dumps(diagnostics))
                captured['staging'] = out
                captured['diagnostics'] = diagnostics
                return diagnostics

            result, error, patched = self._run(work, parts, impl)
            self.assertIsNone(error)
            production = work / 'production'
            staging = captured['staging']
            self.assertNotEqual(staging, production)
            self.assertTrue(os.path.realpath(str(staging)).startswith(
                os.path.realpath(str(work)) + os.sep + '.preview-staging-'))
            stored = (production / 'preview-diagnostics.json').read_text()
            self.assertNotIn(str(staging), stored)
            self.assertNotIn('.preview-staging-', stored)
            parsed = json.loads(stored)
            expected_parts = production / 'contour-backing' / 'material'
            self.assertEqual(os.path.realpath(parsed['parts_dir']), os.path.realpath(str(expected_parts)))
            # The rewritten location is not just textual: signoff re-checks can
            # find the layered material beneath it.
            self.assertTrue((Path(parsed['parts_dir']) / 'piece.png').is_file())
            material_manifest = json.loads((production / 'contour-backing' / 'material' / 'parts.json').read_text())
            image = Path(material_manifest['parts'][0]['canvasLayer']['image'])
            self.assertTrue(image.is_file())
            self.assertEqual(os.path.realpath(str(image)), os.path.realpath(str(expected_parts / 'piece.png')))
            self.assertTrue(os.path.realpath(str(image)).startswith(os.path.realpath(str(production))))
            self.assertEqual(os.path.realpath(result['parts_dir']), os.path.realpath(str(expected_parts)))
            import hashlib
            evidence = parsed['motion_evidence_sha256']
            actual = {
                'plan': production / 'motion-plan.json',
                'parts': production / 'contour-backing' / 'material' / 'parts.json',
                'spec': production / 'rig-spec' / 'rig-spec.json',
                'build': production / 'rig' / 'rig-build-report.json'}
            for name, file in actual.items():
                self.assertEqual(evidence.get(name), hashlib.sha256(file.read_bytes()).hexdigest(), name)
            self.assertFalse(list(work.glob('.preview-staging-*')))

    def test_hard_gate_failure_quarantines_and_raises(self):
        import scripts.canvas_to_spine as c2s
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)

            def impl(parts_dir, plan_path, out_dir, **kwargs):
                Path(out_dir, 'partial.mp4').write_text('garbage')
                return {'review_gates': {'original_rest': False, 'independent_motion': True}}

            result, error, patched = self._run(work, parts, impl)
            self.assertIsInstance(error, c2s.P4HardGateFailure)
            self.assertFalse((work / 'production').exists())
            failed = list(work.glob('.preview-failed-*'))
            self.assertEqual(len(failed), 1)
            self.assertTrue((failed[0] / 'partial.mp4').is_file())
            state = json.loads((failed[0] / 'preview-failed.json').read_text())
            self.assertEqual(state['reason'], 'P4HardGateFailure')

    def test_impl_exception_quarantines_and_reraises_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)

            def impl(parts_dir, plan_path, out_dir, **kwargs):
                raise RuntimeError('ffmpeg died')

            result, error, patched = self._run(work, parts, impl)
            self.assertIsInstance(error, RuntimeError)
            self.assertEqual(str(error), 'ffmpeg died')
            self.assertFalse((work / 'production').exists())
            failed = list(work.glob('.preview-failed-*'))
            self.assertEqual(len(failed), 1)
            self.assertEqual(json.loads((failed[0] / 'preview-failed.json').read_text())['reason'],
                             'RuntimeError')

    def test_preexisting_output_refused_before_any_staging(self):
        import scripts.canvas_to_spine as c2s
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)
            (work / 'production').mkdir()
            with mock.patch.object(c2s, '_run_preview_impl') as impl:
                with self.assertRaises(ValueError):
                    c2s.run_preview(parts, work / 'plan.json', work / 'production',
                                    character='10', review_policy=P4_REVIEW_POLICY)
            impl.assert_not_called()
            self.assertFalse(list(work.glob('.preview-staging-*')))

    def test_rejected_identity_leaves_no_staging_debris(self):
        import scripts.canvas_to_spine as c2s
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)
            (parts / 'parts.json').write_text(json.dumps({'originalSourceSHA256': '0' * 64}))
            with mock.patch.object(c2s, '_run_preview_impl') as impl:
                with self.assertRaises(ValueError):
                    c2s.run_preview(parts, work / 'plan.json', work / 'production',
                                    character='10', review_policy=P4_REVIEW_POLICY)
            impl.assert_not_called()
            self.assertFalse(list(work.glob('.preview-failed-*')))
            self.assertFalse(list(work.glob('.preview-staging-*')))

    def test_non_p4_path_never_stages(self):
        import scripts.canvas_to_spine as c2s
        with tempfile.TemporaryDirectory() as tmp:
            work, parts = self._setup(tmp)
            with mock.patch.object(c2s, '_run_preview_impl', return_value={}) as impl:
                c2s.run_preview(parts, work / 'plan.json', work / 'production', character='hero')
            self.assertFalse(impl.call_args.kwargs.get('_staged'))
            self.assertFalse(list(work.glob('.preview-staging-*')))


class ContourRejectionHardFailureTest(unittest.TestCase):

    def test_build_candidate_raises_on_rejected_rest_change(self):
        from scripts.canvas_to_spine import build_contour_candidate
        from src.studio.vision_schema import VisionReviewRequired
        report = {'needs_review': [], 'patches': [{'front': 'f', 'rear': 'r'}], 'slot_travel_px': {}}
        with mock.patch('src.pipeline.contour_backing.prepare_contour_backing',
                        return_value=(Path('backed'), dict(report))), \
             mock.patch('src.pipeline.contour_backing.measure_slot_travel', return_value={}), \
             mock.patch('src.pipeline.contour_backing.measure_contact_travel', return_value={}), \
             mock.patch('scripts.canvas_to_spine.SpineRenderer') as renderer, \
             mock.patch('scripts.canvas_to_spine.compile_canvas_layer_bindings',
                        return_value={'character': 'x'}), \
             mock.patch('scripts.canvas_to_spine.build_rig'), \
             mock.patch('scripts.canvas_to_spine._diff',
                        return_value={'maxRGBA': 9, 'pixelsOver2': 3}), \
             mock.patch('pathlib.Path.write_text'), \
             mock.patch('pathlib.Path.mkdir'):
            renderer.return_value.sk = object()
            renderer.return_value.origin_x = renderer.return_value.origin_y = 0
            renderer.return_value.frame.return_value = None
            with self.assertRaises(VisionReviewRequired) as caught:
                build_contour_candidate('parts', {}, {'duration': 8.0, 'fps': 30, 'character': 'x'},
                                        Path('out'), 'root', 'preset', 1.0)
            self.assertEqual(caught.exception.code, 'CONTOUR_BACKING_REJECTED')
            self.assertIn('rendered_rest_changed', str(caught.exception))


class P4PreviewGateShapeTest(unittest.TestCase):
    """render_preview never stores lenient general_rig_gates for a P4 preview,
    and the two blocking gates live in review_gates exactly as SKILL.md R7."""

    def test_review_gates_cover_exactly_the_two_hard_gates(self):
        from src.gates.human_preview import review_gates
        motion_floor = {'independent_motion_groups': {'review_moving_count': 2}}
        diagnostics = {'motion_floor': motion_floor,
                       'original_rest_composite_diff': {'maxRGBA': 1, 'pixelsOver2': 0},
                       'original_material_composite_diff': {'maxRGBA': 1, 'pixelsOver2': 0}}
        gates = review_gates(diagnostics)
        self.assertEqual(sorted(gates), ['independent_motion', 'original_rest'])
        self.assertTrue(all(gates.values()))
        motion_floor['independent_motion_groups'] = {'review_moving_count': 1}
        self.assertFalse(review_gates(diagnostics)['independent_motion'])


class PerPortraitNoteTest(unittest.TestCase):
    """P4 review notes must carry the dynamic-hole and planted-tip evidence:
    part, time, bbox and measured magnitude, present on failure and absent on
    a clean frame."""

    def _diagnostics(self, dynamic_checks):
        return {'dynamic_checks': dynamic_checks, 'cleanup': {'warnings': []},
                'motion_floor': {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}},
                'review_policy': P4_REVIEW_POLICY}

    def test_new_gap_note_reports_area_time_and_bbox(self):
        gap = {'new_gap': {'area_px': 4544, 'time': 4.0, 'bbox': [1532, 2716, 1592, 2932]}}
        lines = dynamic_gap_lines(self._diagnostics(gap))
        self.assertEqual(len(lines), 1)
        for fragment in ('4544', '1532', '2716', '4.0'):
            self.assertIn(fragment, lines[0])
        self.assertIn(lines[0], review_warnings(self._diagnostics(gap)))

    def test_clean_frame_has_no_gap_note(self):
        quiet = {'new_gap': {'area_px': 0, 'time': 0.0, 'bbox': None}}
        self.assertEqual(dynamic_gap_lines(self._diagnostics(quiet)), [])
        self.assertFalse(any('新洞' in line for line in review_warnings(self._diagnostics(quiet))))

    def test_planted_tip_failure_reports_module_drift_limit_and_time(self):
        planted = {'planted_tip': {'scythe_shaft': {
            'pieces': ['shaft_mesh'], 'measuredPieces': ['shaft_mesh'], 'maxTipDriftPx': 3.25,
            'time': 5.0, 'limitPx': 0.5, 'passed': False}}}
        lines = planted_tip_lines(self._diagnostics(planted))
        self.assertEqual(len(lines), 1)
        for fragment in ('scythe_shaft', '3.25', '0.50', '5.0'):
            self.assertIn(fragment, lines[0])
        self.assertIn(lines[0], review_warnings(self._diagnostics(planted)))

    def test_passing_planted_tip_has_no_note(self):
        quiet = {'planted_tip': {'scythe_shaft': {
            'pieces': ['shaft_mesh'], 'measuredPieces': ['shaft_mesh'], 'maxTipDriftPx': 0.2,
            'time': 0.0, 'limitPx': 0.5, 'passed': True}}}
        self.assertEqual(planted_tip_lines(self._diagnostics(quiet)), [])

    def test_unmeasured_planted_piece_is_named(self):
        planted = {'planted_tip': {'scythe_shaft': {
            'pieces': ['tip_mesh', 'heel_mesh'], 'measuredPieces': ['tip_mesh'],
            'maxTipDriftPx': 0.0, 'time': 0.0, 'limitPx': 0.5, 'passed': False}}}
        lines = planted_tip_lines(self._diagnostics(planted))
        self.assertIn('heel_mesh', lines[0])


class P4StagingEndToEndSmokeTest(unittest.TestCase):
    """End-to-end staging smoke: run the REAL preview implementation (no
    _run_preview_impl mock) on the small fixture derived from portrait 11 and
    prove the gate/quarantine machinery works end to end. The downscaled
    fixture cannot satisfy the strict rest-pixel gate (fixture precision
    limit, followup #7), so the positive publish path is covered by the
    mocked wrapper tests and real full-scale portrait productions; here the
    real implementation must refuse publication and quarantine evidence."""

    FIXTURE = ROOT2 / 'tests' / 'pipeline' / 'fixtures' / 'p4-smoke-11'

    def _paths(self, tmp):
        # The fixture material is copied into the temporary work directory
        # and its tokenized evidence paths rewritten to the copy, so the
        # fixture itself stays machine-independent and the repo tree is
        # never touched. Only the output goes into the work directory.
        return Path(tmp) / 'work'

    TOKEN = '__FIXTURE_ROOT__'

    def _materialize(self, work):
        """Copy the fixture inputs into `work` and rewrite token paths.

        material.json and parts/parts.json ship with __FIXTURE_ROOT__
        placeholders instead of the authoring machine's absolute paths;
        each test run rewrites them to the local copy."""
        fix_in = work / 'fixture'
        shutil.copytree(self.FIXTURE / 'parts', fix_in / 'parts')
        shutil.copy2(self.FIXTURE / 'plan.json', fix_in / 'plan.json')
        shutil.copy2(self.FIXTURE / 'material.json', fix_in / 'material.json')
        shutil.copy2(self.FIXTURE / 'psd-foreground.png', fix_in / 'psd-foreground.png')
        shutil.copytree(self.FIXTURE / 'layers', fix_in / 'layers')
        for jf in [fix_in / 'material.json', fix_in / 'parts' / 'parts.json']:
            txt = jf.read_text()
            jf.write_text(txt.replace(self.TOKEN, str(fix_in)))
        return fix_in

    def _run_e2e(self, work, character='11', auto_calibrate=True):
        import scripts.canvas_to_spine as c2s
        import src.gates.p4_batch as p4
        fix_in = self._materialize(work)
        with mock.patch.object(p4, 'MANIFEST_PATH', self.FIXTURE / 'test-manifest.json'):
            return c2s.run_preview(fix_in / 'parts', fix_in / 'plan.json',
                                   work / 'production', character=character,
                                   evidence_root=ROOT2,
                                   review_policy=P4_REVIEW_POLICY,
                                   auto_calibrate=auto_calibrate)

    def test_real_preview_hard_gate_failure_quarantines_end_to_end(self):
        # Full real implementation: prepare -> compile -> rig -> backing ->
        # render -> diagnose, no mocks. The downscaled fixture's original-rest
        # diff exceeds the strict pixel gate at semi-transparent edges
        # (NEAREST resize vs cubic texture sampling; tracked in
        # .studio-work/issue-8-followups.md #7), so the run must be refused
        # by the real hard gate and quarantined atomically: no publish, no
        # staging debris, non-zero evidence of failure. The passing publish
        # path is proven by the mocked wrapper tests above and by the real
        # full-scale portrait productions.
        (ROOT2 / '.studio-work').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT2 / '.studio-work') as tmp:
            work = self._paths(tmp)
            import scripts.canvas_to_spine as c2s
            with self.assertRaises(c2s.P4HardGateFailure) as caught:
                self._run_e2e(work)
            self.assertIn('original_rest', str(caught.exception))
            # The preview was never published into the output directory.
            self.assertFalse((work / 'production').exists())
            # Exactly one quarantined attempt holds the evidence instead.
            quarantined = list(work.glob('.preview-failed-*'))
            self.assertEqual(len(quarantined), 1)
            self.assertTrue((quarantined[0] / 'preview-diagnostics.json').is_file() or
                            (quarantined[0] / 'production' / 'preview-diagnostics.json').is_file())
            # No staging debris anywhere.
            self.assertFalse(list(work.glob('.preview-staging-*')))
            self.assertFalse(list((self.FIXTURE).glob('.preview-staging-*')))

    def test_identity_mismatch_fails_before_any_work_end_to_end(self):
        # A member id presenting foreign artwork never even allocates staging:
        # this is the real implementation path, not a mocked one.
        import scripts.canvas_to_spine as c2s
        import src.gates.p4_batch as p4
        (ROOT2 / '.studio-work').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT2 / '.studio-work') as tmp:
            work = self._paths(tmp)
            fix_in = self._materialize(work)
            with mock.patch.object(p4, 'MANIFEST_PATH', self.FIXTURE / 'test-manifest.json'):
                with self.assertRaises(ValueError) as caught:
                    c2s.run_preview(fix_in / 'parts', fix_in / 'plan.json',
                                    work / 'production', character='12',
                                    evidence_root=ROOT2,
                                    review_policy=P4_REVIEW_POLICY)
            self.assertIn('does not match', str(caught.exception))
            self.assertFalse((work / 'production').exists())
            self.assertFalse(list(work.glob('.preview-staging-*')))
            self.assertFalse(list(work.glob('.preview-failed-*')))


if __name__ == '__main__':
    unittest.main()
