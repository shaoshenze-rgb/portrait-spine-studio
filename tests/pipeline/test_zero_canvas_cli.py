"""Generic zero-canvas CLI contracts: binder preflight + static reasons, and
the producer's run-dir confinement / character validation."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class StaticReasonTest(unittest.TestCase):

    def test_reason_follows_the_role_not_a_lower_body_excuse(self):
        sys.path.insert(0, str(ROOT))
        from scripts.zero_canvas_bind import static_reason
        self.assertEqual(static_reason('ground', 'shadow'), '原画地面投影')
        self.assertEqual(static_reason('lower_body', 'legs'), '站姿双腿与地面接触，锁定下身')
        for role in ('pet', 'prop', 'effect_group'):
            reason = static_reason(role, 'some_module')
            self.assertNotIn('双腿', reason, role)
            self.assertNotIn('地面接触，锁定下身', reason, role)
        reason = static_reason('torch', 'torch_static')
        self.assertIn('torch', reason)
        self.assertNotIn('双腿', reason)


class BinderPreflightTest(unittest.TestCase):

    def test_existing_parts_refuses_before_any_write(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            run = Path(tmp)
            parts = run / 'joint-intake' / 'parts'
            parts.mkdir(parents=True)
            (parts / 'stale.json').write_text('{}')
            bind = run / 'bind.json'
            bind.write_text(json.dumps({'modules': []}))
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/zero_canvas_bind.py'), str(run), str(bind)],
                capture_output=True, text=True, cwd=ROOT)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('never overwrite', result.stderr + result.stdout)
            self.assertFalse((run / 'joint-intake' / 'plan.json').exists())
            self.assertFalse((run / 'joint-intake' / 'material.json').exists())
            self.assertTrue((parts / 'stale.json').exists(), 'existing parts must be untouched')

    def test_partial_intake_without_parts_also_refuses(self):
        # A half-published intake is corrupt state: refuse instead of mixing.
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            run = Path(tmp)
            intake = run / 'joint-intake'
            intake.mkdir()
            (intake / 'plan.json').write_text('{}')
            bind = run / 'bind.json'
            bind.write_text(json.dumps({'modules': []}))
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/zero_canvas_bind.py'), str(run), str(bind)],
                capture_output=True, text=True, cwd=ROOT)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('never overwrite', result.stderr + result.stdout)

    def test_run_dir_must_stay_inside_workspace(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/zero_canvas_bind.py'), '/etc', '/etc/x.json'],
            capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('workspace root', result.stderr + result.stdout)

    def test_force_flag_is_gone(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/zero_canvas_bind.py'), '--help'],
            capture_output=True, text=True, cwd=ROOT)
        self.assertNotIn('--force', result.stdout)


class AtomicPublishTest(unittest.TestCase):
    """The whole joint-intake publishes in one rename; a failure anywhere
    leaves neither intake nor staging behind."""

    def _workspace(self):
        from PIL import Image
        import numpy as np
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work')
        run = Path(tmp.name)
        frame = np.zeros((64, 64, 4), np.uint8)
        frame[8:56, 8:56] = (200, 120, 90, 255)
        Image.fromarray(frame).save(run / 'psd-foreground.png')
        row = {'name': 'body', 'drawOrder': 0,
               'canvasLayer': {'image': str((run / 'psd-foreground.png').resolve()),
                               'sha256': 'x' * 64, 'provenance': {'operation': 'test'}}}
        (run / 'candidate-parts.json').write_text(json.dumps([row]))
        bind = {'modules': [{'id': 'legs', 'role': 'lower_body', 'kind': 'static', 'parent': None,
                             'motion': 'static', 'anchors': [[32, 32]], 'pieces': ['body']}]}
        (run / 'bind.json').write_text(json.dumps(bind))
        return tmp, run

    def test_successful_publish_is_complete(self):
        from unittest import mock
        tmp, run = self._workspace()
        with tmp:
            from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts
            real = materialize_canvas_layer_parts
            def patched(manifest, dest, **kwargs):
                # Minimal stand-in: produce a valid parts dir shape.
                Path(dest).mkdir(parents=True, exist_ok=True)
                (Path(dest) / 'parts.json').write_text('{}')
                return {'source': manifest['source_image']}
            sys.path.insert(0, str(ROOT))
            import scripts.zero_canvas_bind as binder
            with mock.patch.object(binder, 'materialize_canvas_layer_parts', patched):
                argv = sys.argv
                try:
                    sys.argv = ['zero_canvas_bind.py', str(run), str(run / 'bind.json')]
                    binder.main()
                finally:
                    sys.argv = argv
            intake = run / 'joint-intake'
            for piece in ('parts', 'plan.json', 'material.json'):
                self.assertTrue((intake / piece).exists(), piece)
            self.assertFalse(list(run.glob('.joint-intake-staging-*')))

    def test_materialize_failure_leaves_no_intake_or_staging(self):
        from unittest import mock
        tmp, run = self._workspace()
        with tmp:
            sys.path.insert(0, str(ROOT))
            import scripts.zero_canvas_bind as binder
            def explode(manifest, dest, **kwargs):
                raise RuntimeError('disk full mid-materialize')
            with mock.patch.object(binder, 'materialize_canvas_layer_parts', explode):
                argv = sys.argv
                try:
                    sys.argv = ['zero_canvas_bind.py', str(run), str(run / 'bind.json')]
                    with self.assertRaises(RuntimeError):
                        binder.main()
                finally:
                    sys.argv = argv
            self.assertFalse((run / 'joint-intake').exists())
            self.assertFalse(list(run.glob('.joint-intake-staging-*')))

    def test_published_manifest_never_references_staging_paths(self):
        """Regression: the composite reference inside parts.json pointed at
        the staging directory, which disappears after the atomic rename —
        every downstream evidence read then failed with ExportApprovalError."""
        from unittest import mock
        tmp, run = self._workspace()
        with tmp:
            sys.path.insert(0, str(ROOT))
            import scripts.zero_canvas_bind as binder
            def patched(manifest, dest, **kwargs):
                parts_dir = Path(dest)
                parts_dir.mkdir(parents=True, exist_ok=True)
                composite = parts_dir / 'setup_composite.png'
                composite.write_bytes(b'png-bytes')
                manifest_out = {'version': '1.0', 'materialMode': 'canvas_layers',
                                'source': str(composite.resolve()), 'parts': []}
                (parts_dir / 'parts.json').write_text(json.dumps(manifest_out))
                return {'source': manifest['source_image']}
            with mock.patch.object(binder, 'materialize_canvas_layer_parts', patched):
                argv = sys.argv
                try:
                    sys.argv = ['zero_canvas_bind.py', str(run), str(run / 'bind.json')]
                    binder.main()
                finally:
                    sys.argv = argv
            intake = run / 'joint-intake'
            published = json.loads((intake / 'parts' / 'parts.json').read_text())
            reference = Path(published['source'])
            self.assertTrue(str(reference).startswith(str(intake.resolve())),
                            'composite reference must point inside the published intake: ' + str(reference))
            self.assertNotIn('.joint-intake-staging-', str(reference))
            self.assertTrue(reference.exists(), 'referenced composite must exist after publish')

    def test_rename_failure_cleans_staging_and_raises(self):
        import os
        from unittest import mock
        tmp, run = self._workspace()
        with tmp:
            sys.path.insert(0, str(ROOT))
            import scripts.zero_canvas_bind as binder
            def patched(manifest, dest, **kwargs):
                Path(dest).mkdir(parents=True, exist_ok=True)
                (Path(dest) / 'parts.json').write_text('{}')
                return {'source': manifest['source_image']}
            with mock.patch.object(binder, 'materialize_canvas_layer_parts', patched), \
                 mock.patch.object(os, 'replace', side_effect=OSError('rename denied')):
                argv = sys.argv
                try:
                    sys.argv = ['zero_canvas_bind.py', str(run), str(run / 'bind.json')]
                    with self.assertRaises(OSError):
                        binder.main()
                finally:
                    sys.argv = argv
            self.assertFalse((run / 'joint-intake').exists())
            self.assertFalse(list(run.glob('.joint-intake-staging-*')))


class ProducerValidationTest(unittest.TestCase):

    def test_derive_character_comes_from_directory_layout(self):
        sys.path.insert(0, str(ROOT))
        import scripts.zero_canvas_produce as produce
        run = produce.resolve_run_dir('.studio-work/issue-8-general-verify/12/zero-canvas')
        self.assertEqual(produce.derive_character(run), '12')
        with self.assertRaises(ValueError):
            produce.derive_character(produce.resolve_run_dir('.studio-work/issue-8-general-verify'))

    def test_write_json_atomic_refuses_symlink_target(self):
        sys.path.insert(0, str(ROOT))
        import scripts.zero_canvas_produce as produce
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            run = Path(tmp)
            outside = ROOT / '.studio-work' / 'outside-target.json'
            outside.write_text('{}')
            self.addCleanup(outside.unlink)
            link = run / 'production-seed-plan.json'
            link.symlink_to(outside)
            from src.pipeline.safe_fs import atomic_write_json
            with self.assertRaises(ValueError):
                atomic_write_json(link, {'a': 1}, within=run)
            self.assertEqual(outside.read_text(), '{}', 'symlink target must be untouched')

    def test_write_json_atomic_refuses_escaping_parent(self):
        sys.path.insert(0, str(ROOT))
        import scripts.zero_canvas_produce as produce
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            run = Path(tmp) / 'run'
            run.mkdir()
            escape = Path(tmp) / 'linked'
            escape.symlink_to(ROOT / '.studio-work')
            (run / 'sub').symlink_to(ROOT / '.studio-work')
            from src.pipeline.safe_fs import atomic_write_json
            with self.assertRaises(ValueError):
                atomic_write_json(run / 'sub' / 'evil.json', {'a': 1}, within=run)

    def test_run_dir_must_stay_inside_workspace(self):
        sys.path.insert(0, str(ROOT))
        import scripts.zero_canvas_produce as produce
        with self.assertRaises(ValueError):
            produce.resolve_run_dir('/etc/passwd')
        with self.assertRaises(ValueError):
            produce.resolve_run_dir('../../../../etc')
        inside = produce.resolve_run_dir('.studio-work/issue-8-general-verify/12/zero-canvas')
        self.assertTrue(str(inside).startswith(str(ROOT)))

    def test_character_must_be_a_safe_id(self):
        sys.path.insert(0, str(ROOT))
        import scripts.zero_canvas_produce as produce
        for bad in ('../x', '/abs', 'a/b', 'a b', '', '..', 'x' * 65):
            with self.assertRaises(ValueError, msg=bad):
                produce.validate_character(bad)
        for good in ('12', 'hero-01', 'a_b'):
            self.assertEqual(produce.validate_character(good), good)

    def test_produce_rejects_non_p4_character_before_any_work(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/zero_canvas_produce.py'),
             '--run-dir', '.studio-work/19/zero-canvas'],
            capture_output=True, text=True, cwd=ROOT)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('not an approved P4 batch character', result.stderr + result.stdout)

    def test_produce_has_no_character_override(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/zero_canvas_produce.py'), '--help'],
            capture_output=True, text=True, cwd=ROOT)
        self.assertNotIn('--character', result.stdout)

    def test_produce_exit_nonzero_and_state_failed_on_vision_block(self):
        # A hard contour rejection must exit non-zero and leave explicit failed state.
        from unittest import mock
        with tempfile.TemporaryDirectory(dir=ROOT / '.studio-work') as tmp:
            target = Path(tmp) / '10' / 'zero-canvas'
            (target / 'joint-intake' / 'parts').mkdir(parents=True)
            (target / 'joint-intake' / 'plan.json').write_text(json.dumps({
                'modules': [], 'general_rig': True}))
            (target / 'joint-intake' / 'parts' / 'parts.json').write_text(json.dumps({
                'originalSourceSHA256': '7bde69a92c85d44b7f0fe07f07fff3513174b18eb7a95fd5082c00948e963a5f'}))
            sys.path.insert(0, str(ROOT))
            import scripts.zero_canvas_produce as produce
            from src.studio.vision_schema import VisionReviewRequired

            def rejected(*args, **kwargs):
                error = VisionReviewRequired('轮廓补底被拒收，阻断预览：rendered_rest_changed')
                error.code = 'CONTOUR_BACKING_REJECTED'
                raise error

            argv = sys.argv
            try:
                sys.argv = ['zero_canvas_produce.py', '--run-dir', str(target)]
                with mock.patch('scripts.canvas_to_spine.run_preview', side_effect=rejected):
                    with self.assertRaises(SystemExit) as caught:
                        produce.main()
                self.assertNotEqual(caught.exception.code, 0)
            finally:
                sys.argv = argv
            state = json.loads((target / 'produce-state-failed.json').read_text())
            self.assertEqual(state['status'], 'failed')
            self.assertEqual(state['failure'], 'CONTOUR_BACKING_REJECTED')
            self.assertFalse((target / 'production').exists(),
                             'a failed attempt must never publish as production')


if __name__ == '__main__':
    unittest.main()


class AirborneHipPivotTest(unittest.TestCase):
    """Airborne rigid lower-body pivot snaps inside the mask's upper hip band —
    never the feet (22nd portrait regression: ankle pivot flung the hips)."""

    def _workspace(self, pose_type, leg_rows):
        from PIL import Image
        import numpy as np
        tmp = tempfile.TemporaryDirectory(dir=ROOT / '.studio-work')
        run = Path(tmp.name)
        frame = np.zeros((64, 64, 4), np.uint8)
        # torso block top rows, legs column hip y=8..14 down to foot y=56
        frame[2:8, 20:44] = (200, 120, 90, 255)
        Image.fromarray(frame).save(run / 'psd-foreground.png')
        legs_img = np.zeros((64, 64, 4), np.uint8)
        for y0, y1 in leg_rows:
            legs_img[y0:y1, 28:36] = (90, 120, 200, 255)
        Image.fromarray(legs_img).save(run / 'legs.png')
        rows = [
            {'name': 'body', 'drawOrder': 0,
             'canvasLayer': {'image': str((run / 'psd-foreground.png').resolve()),
                             'sha256': 'x' * 64, 'provenance': {'operation': 'test'}}},
            {'name': 'legs', 'drawOrder': 1,
             'canvasLayer': {'image': str((run / 'legs.png').resolve()),
                             'sha256': 'y' * 64, 'provenance': {'operation': 'test'}}},
        ]
        (run / 'candidate-parts.json').write_text(json.dumps(rows))
        bind = {'pose_type': pose_type,
                'modules': [
                    {'id': 'torso', 'role': 'torso', 'kind': 'rigid', 'parent': None,
                     'motion': 'breath', 'anchors': [[32, 5]], 'pieces': ['body']},
                    {'id': 'legs', 'role': 'lower_body', 'kind': 'rigid', 'parent': 'torso',
                     'motion': 'sway', 'anchors': [[32, 50]], 'pieces': ['legs']},
                ]}
        (run / 'bind.json').write_text(json.dumps(bind))
        return tmp, run

    def _run_bind(self, run):
        from unittest import mock
        sys.path.insert(0, str(ROOT))
        import scripts.zero_canvas_bind as binder

        def patched(manifest, dest, **kwargs):
            Path(dest).mkdir(parents=True, exist_ok=True)
            (Path(dest) / 'parts.json').write_text('{}')
            return {'source': manifest['source_image']}
        with mock.patch.object(binder, 'materialize_canvas_layer_parts', patched):
            argv = sys.argv
            try:
                sys.argv = ['zero_canvas_bind.py', str(run), str(run / 'bind.json')]
                binder.main()
            finally:
                sys.argv = argv
        return json.loads((run / 'joint-intake' / 'plan.json').read_text())

    def test_airborne_pivot_snaps_into_hip_band(self):
        tmp, run = self._workspace('airborne', [(8, 58)])
        with tmp:
            plan = self._run_bind(run)
            legs = next(m for m in plan['modules'] if m['id'] == 'legs')
            # mask vertical extent is y 8..57; upper-45% hip band ends at y=30.
            pivot_y = legs['pivot'][1] * 64
            self.assertLessEqual(pivot_y, 30.5,
                                 'airborne legs pivot must stay in the hip band, got y=%.1f' % pivot_y)

    def test_grounded_pivot_also_hinges_at_the_hip(self):
        # Stage-2 hinge-driven pivots: grounded legs rotate around the hip
        # junction too, never around the nearest anchor. The leg column starts
        # at y=8 immediately below the torso block, so the measured hinge sits
        # at the top of the leg — the anatomically correct rotation center.
        tmp, run = self._workspace('grounded', [(8, 58)])
        with tmp:
            plan = self._run_bind(run)
            legs = next(m for m in plan['modules'] if m['id'] == 'legs')
            pivot_y = legs['pivot'][1] * 64
            self.assertLessEqual(pivot_y, 12.0,
                                 'grounded legs pivot must hinge at the hip junction, got y=%.1f' % pivot_y)

    def test_airborne_pivot_crosses_mask_gap_to_hip_cluster(self):
        # Legs mask has a hip cluster (y 8..19) and a separate foot cluster
        # (y 40..57); the anchor sits next to the foot cluster. The airborne
        # snap must still reach across the gap into the hip band.
        tmp, run = self._workspace('airborne', [(8, 20), (40, 58)])
        with tmp:
            plan = self._run_bind(run)
            legs = next(m for m in plan['modules'] if m['id'] == 'legs')
            pivot_y = legs['pivot'][1] * 64
            self.assertLessEqual(pivot_y, 19.5,
                                 'pivot must snap to the hip cluster, got y=%.1f' % pivot_y)
import unittest

import numpy as np

from scripts.zero_canvas_bind import validate_effect_piece_attachments


class EffectAttachmentGuardTests(unittest.TestCase):
    """Guardrail 3 (2026-12-10): limb-attached effects must ride limb bones."""

    def _specs(self):
        # (role, kind, parent, motion, anchors, scale, pieces)
        return {
            'torso': ('torso', 'rigid', None, 'breath', [(0, 0)], 1.0, ['torso']),
            'arm_r': ('arm', 'rigid', 'torso', 'sway', [(0, 0)], 1.0, ['arm_r']),
            'fx_fire': ('effect_group', 'static', 'torso', 'static', [(0, 0)], 1.0, ['fx_flame']),
        }

    def _frame(self, h=200, w=200):
        types = {k: np.zeros((h, w), np.uint8) for k in ('torso', 'arm_r', 'fx_fire')}
        types['torso'][40:140, 60:120] = 1
        types['arm_r'][20:80, 120:170] = 1
        return types

    def test_whole_piece_on_limb_under_torso_rejected(self):
        types = self._frame()
        alpha = np.zeros((200, 200), np.uint8)
        alpha[25:75, 125:165] = 1  # glow wrapped around the arm only
        with self.assertRaises(ValueError) as ctx:
            validate_effect_piece_attachments({'fx_flame': alpha}, types, self._specs())
        self.assertIn('fx_flame', str(ctx.exception))

    def test_same_piece_riding_limb_passes(self):
        types = self._frame()
        alpha = np.zeros((200, 200), np.uint8)
        alpha[25:75, 125:165] = 1
        specs = self._specs()
        specs['fx_fire'] = ('effect_group', 'rigid', 'arm_r', 'sway', [(0, 0)], 1.0, ['fx_flame'])
        validate_effect_piece_attachments({'fx_flame': alpha}, types, specs)

    def test_cross_body_layer_with_limb_island_rejected(self):
        types = self._frame()
        alpha = np.zeros((200, 200), np.uint8)
        alpha[20:80, 120:168] = 1        # limb island (~80% inside dilated arm)
        alpha[50:110, 60:100] = 1        # torso island stays part of the layer
        with self.assertRaises(ValueError) as ctx:
            validate_effect_piece_attachments({'fx_flame': alpha}, types, self._specs())
        self.assertIn('连通域', str(ctx.exception))

    def test_ambient_scatter_passes(self):
        types = self._frame()
        alpha = np.zeros((200, 200), np.uint8)
        # sparse embers over the whole frame: no host reaches 70%
        rng = np.random.default_rng(7)
        xs = rng.integers(0, 200, 4000)
        ys = rng.integers(0, 200, 4000)
        alpha[ys, xs] = 1
        validate_effect_piece_attachments({'fx_flame': alpha}, types, self._specs())

    def test_non_fx_piece_never_checked(self):
        types = self._frame()
        alpha = np.zeros((200, 200), np.uint8)
        alpha[25:75, 125:165] = 1
        specs = self._specs()
        specs['torso'] = ('torso', 'rigid', None, 'breath', [(0, 0)], 1.0, ['torso', 'cape_sash'])
        validate_effect_piece_attachments({'cape_sash': alpha}, types, specs)


