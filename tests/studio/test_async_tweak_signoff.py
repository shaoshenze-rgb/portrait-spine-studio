"""B1: saving tweaks only records parameters and returns in well under the
render time; regeneration happens in the background, reusing baked materials
for motion-only retunes, skipping work when nothing changed, and failures
keep the previous version with a plain-language explanation.

The fixture is a fully-registered synthetic canvas job built through the real
pipeline (canvas-layer materials + motion plan + complete evidence chain),
mirroring tests/studio/test_canvas_studio_flow.py's preview fixture, so the
reuse/recheck path can actually measure.
"""
import copy
import hashlib
import base64
import json
import shutil
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from src.studio.server import InvalidJobStateError, StudioJobManager, _canonical_digest
import src.studio.signoff_recheck as signoff_recheck
from src.studio.signoff_recheck import _sha256_file
from tests.pipeline import test_canvas_layer_rig as fixtures

# ---------------------------------------------------------------------------
# Fixture: a fully-registered synthetic canvas job built through the real
# pipeline (same materials as tests/studio/test_canvas_studio_flow.py).
# ---------------------------------------------------------------------------

def build_canvas_job(manager, job_id, work):
    """Create a real canvas job: create_job + apply_canvas_layers on the
    synthetic 64x64 three-layer production (body/flame/head). Returns the
    internal job dict; the caller keeps the fixture instance alive."""
    fixture = fixtures.CanvasLayerRigTests()
    fixture.setUp()
    plan = copy.deepcopy(fixture.plan)
    next(module for module in plan['modules'] if module['id'] == 'head')['label'] = '角色头部'
    manifest = json.loads((fixture.parts / 'parts.json').read_text())
    source = Path(manifest['originalSource'])
    source.write_bytes(Path(manifest['source']).read_bytes())
    manifest['originalSourceSHA256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    for part in manifest['parts']:
        provenance = part['canvasLayer']['provenance']
        provenance['source_asset_sha256'] = manifest['originalSourceSHA256']
        provenance['local_derivation']['source_sha256'] = manifest['originalSourceSHA256']
    (fixture.parts / 'parts.json').write_text(json.dumps(manifest))
    planpath = fixture.root / 'plan.json'
    planpath.write_text(json.dumps(plan))
    job = manager.create_job({'filename': 'sample.png',
                              'image_base64': base64.b64encode(source.read_bytes()).decode()})
    manager.apply_canvas_layers_job(job['job_id'], {
        'parts_dir': str(fixture.parts), 'plan': str(planpath), 'cleanup': True})
    internal = manager._jobs[job['job_id']]
    # The baked-in version uses the untouched default motion parameters. Seed
    # the baked fingerprint exactly as layer_tweaks_job computes it, so saving
    # those same parameters back is honestly detected as a no-op.
    tweaks = {'modules': {'body': {'motion_ratio': 1}}, 'global_motion_scale': 1.0}
    config = internal.get('canvas_config') or {}
    fingerprint = _canonical_digest({'tweaks': tweaks, 'config': {
        key: config.get(key) for key in ('parts_dir', 'plan', 'cleanup')}})
    internal['tweak_baked_fingerprint'] = fingerprint
    manager._persist_job_meta(internal)
    return internal, fixture


def wait_state(manager, job_id, key, timeout=30.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        state = (manager._jobs[job_id].get(key) or {}).get('status')
        if state not in ('queued', 'running', 'rechecking', None):
            return manager._jobs[job_id].get(key)
        time.sleep(0.02)
    raise AssertionError(f'{key} never finished')


class AsyncTweakSaveTests(unittest.TestCase):
    def setUp(self):
        root = Path('.studio-work') / 'async-tweak-proof'
        root.mkdir(parents=True, exist_ok=True)
        self.work = root / self.id().replace('.', '_')
        if self.work.exists():
            shutil.rmtree(self.work)
        self.manager = StudioJobManager(self.work)
        self.job, self.fixture = build_canvas_job(self.manager, None, self.work)
        self.job_id = self.job['job_id']
        self.addCleanup(self.fixture.doCleanups)

    def tearDown(self):
        # Never leak a running worker into the next test's manager.
        for threads in (self.manager._tweak_threads, self.manager._signoff_threads):
            for thread in list(threads.values()):
                thread.join(timeout=30)

    def wait_tweak(self, timeout=30.0):
        return wait_state(self.manager, self.job_id, 'tweak_state', timeout)

    def wait_signoff(self, timeout=30.0):
        return wait_state(self.manager, self.job_id, 'signoff_state', timeout)

    def tweak_payload(self, **overrides):
        payload = {
            'expected_job_id': self.job_id, 'expected_rig_version': 1,
            'global_motion_scale': 0.5,
            'modules': {'body': {'motion_ratio': 1}},
        }
        payload.update(overrides)
        return payload

    def _baseline_rotate(self):
        output = Path(self.manager._jobs[self.job_id]['job_dir']).resolve() / 'canvas-r1'
        report = json.loads((output / 'rig' / 'rig-build-report.json').read_text(encoding='utf-8'))
        spine = json.loads((output / 'rig' / report['spineFile']).read_text(encoding='utf-8'))
        return spine['animations']['idle']['bones']['module_body']['rotate'][0]['value']

    def test_save_returns_immediately_and_finishes_in_background(self):
        # Capture the synchronous return contract deterministically: the
        # documented instant answer is the queued snapshot. Holding the worker
        # back for the duration of the submit call removes the thread-startup
        # race without weakening the contract under test.
        started = time.perf_counter()
        with mock.patch.object(StudioJobManager, '_ensure_tweak_worker', lambda self_, jid: None):
            view = self.manager.layer_tweaks_job(self.job_id, self.tweak_payload())
        self.manager._ensure_tweak_worker(self.job_id)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0, 'saving must never wait for the bake')
        self.assertEqual((view.get('tweak_state') or {}).get('status'), 'queued')
        baseline_rotate = self._baseline_rotate()
        state = self.wait_tweak()
        self.assertEqual(state['status'], 'done', state.get('error'))
        self.assertEqual(self.manager._jobs[self.job_id]['rig_build_count'], 2)
        self.assertLess(time.perf_counter() - started, 30.0,
                        'a motion-only save finishes fast end to end')
        output = Path(self.manager._jobs[self.job_id]['canvas_output'])
        report = json.loads((output / 'rig' / 'rig-build-report.json').read_text(encoding='utf-8'))
        spine = json.loads((output / 'rig' / report['spineFile']).read_text(encoding='utf-8'))
        baked_rotate = spine['animations']['idle']['bones']['module_body']['rotate'][0]['value']
        # The reuse bake rescales the untouched canvas-r1 keyframe streams:
        # halving the global slider halves the absolute rotation values.
        self.assertAlmostEqual(baked_rotate, baseline_rotate * 0.5, places=4)

    def test_unchanged_parameters_skip_recalculation(self):
        self.manager.layer_tweaks_job(self.job_id, self.tweak_payload(global_motion_scale=1.0))
        first = self.wait_tweak()
        self.assertEqual(first['status'], 'unchanged', first.get('error'))
        self.assertEqual(self.manager._jobs[self.job_id]['rig_build_count'], 1,
                         'unchanged parameters never bump the version')

    def test_identical_resave_after_bake_is_a_noop(self):
        payload = self.tweak_payload()
        self.manager.layer_tweaks_job(self.job_id, payload)
        self.assertEqual(self.wait_tweak()['status'], 'done')
        version = self.manager._jobs[self.job_id]['rig_build_count']
        payload['expected_rig_version'] = version
        self.manager.layer_tweaks_job(self.job_id, payload)
        state = self.wait_tweak()
        self.assertEqual(state['status'], 'unchanged', state.get('error'))
        self.assertEqual(self.manager._jobs[self.job_id]['rig_build_count'], version)

    def test_failure_keeps_previous_version_and_plain_error(self):
        job = self.manager._jobs[self.job_id]
        output_before = job['canvas_output']
        with mock.patch('src.studio.fast_motion_tweak.bake_motion_revision',
                        side_effect=RuntimeError('disk exploded')):
            self.manager.layer_tweaks_job(self.job_id, self.tweak_payload())
            state = self.wait_tweak()
        self.assertEqual(state['status'], 'failed')
        self.assertIn('上一次保存的版本没有受影响', state['error'])
        self.assertEqual(self.manager._jobs[self.job_id]['canvas_output'], output_before)
        self.assertEqual(self.manager._jobs[self.job_id]['rig_build_count'], 1)

    def test_signoff_rejected_while_bake_in_flight(self):
        """While the tweak worker is still busy (here: the post-bake recheck
        phase, when the serial slot is free), any signoff must be rejected
        synchronously with the plain 'still generating' explanation — never
        silently queue behind the bake."""
        recheck_entered = threading.Event()
        recheck_release = threading.Event()

        real_remeasure = signoff_recheck.remeasure_canvas_diagnostics

        def slow_remeasure(canvas_output, base=None):
            recheck_entered.set()
            recheck_release.wait(timeout=10)
            return real_remeasure(canvas_output, base)

        with mock.patch.object(signoff_recheck, 'remeasure_canvas_diagnostics', slow_remeasure):
            self.manager.layer_tweaks_job(self.job_id, self.tweak_payload())
            self.assertTrue(recheck_entered.wait(timeout=10), 'recheck never started')
            state = (self.manager._jobs[self.job_id].get('tweak_state') or {}).get('status')
            self.assertEqual(state, 'rechecking', state)
            with self.assertRaises(InvalidJobStateError) as ctx:
                self.manager.canvas_signoff_job(self.job_id, {
                    'decision': 'pass', 'human_override': True, 'expected_rig_version': 1,
                    'full_loop_observed': True, 'original_and_modules_viewed': True,
                })
            self.assertIn('后台生成', str(ctx.exception))
            recheck_release.set()
        self.wait_tweak()

    def test_missing_checkbox_rejects_before_any_remeasure(self):
        started = time.perf_counter()
        with self.assertRaises(InvalidJobStateError):
            self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'expected_rig_version': 1,
                'full_loop_observed': False, 'original_and_modules_viewed': False,
            })
        self.assertLess(time.perf_counter() - started, 1.0,
                        'form validation never waits for the pixel remeasure')

    def test_signoff_runs_in_background_and_locks_when_done(self):
        started = time.perf_counter()
        # Same determinism as the tweak test: capture the synchronous 'running'
        # snapshot by holding the worker back across the submit call itself.
        with mock.patch.object(StudioJobManager, '_ensure_signoff_worker', lambda self_, jid: None):
            view = self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'expected_rig_version': 1,
                'full_loop_observed': True, 'original_and_modules_viewed': True,
            })
        self.manager._ensure_signoff_worker(self.job_id)
        self.assertLess(time.perf_counter() - started, 2.0,
                        'signoff submission returns before the pixel remeasure')
        self.assertEqual((view.get('signoff_state') or {}).get('status'), 'running')
        state = self.wait_signoff()
        self.assertEqual(state['status'], 'done', state.get('error'))
        job = self.manager._jobs[self.job_id]
        self.assertIsNotNone(job['canvas_signoff'])
        self.assertEqual(job['status'], 'ready')
        # src separates machine sign-off from locking: the explicit lock
        # confirmation completes the chain (and itself reruns the recheck
        # authorization).
        locked = self.manager.lock_job(self.job_id, {
            'expected_rig_version': 1,
            'full_loop_observed': True, 'original_and_modules_viewed': True,
        })
        self.assertTrue(locked['locked'])
        self.assertTrue(self.manager._jobs[self.job_id]['locked'])

    def test_stored_build_red_still_records_the_acceptance_remeasure(self):
        """A build-time red must not skip the acceptance recheck.

        Skipping it leaves remeasured empty, the page never sends a
        documented override, and the initial preview cannot be signed.
        The recheck still records a red result, and that red still blocks
        an ordinary accept.
        """
        job = self.manager._jobs[self.job_id]
        job['remeasured'] = None
        diagnostics = job['canvas_diagnostics']
        diagnostics['canvas_intake_material'] = True
        coverage = diagnostics.setdefault('original_rest_coverage', {}).setdefault(
            'original_rest_composite_diff', {})
        coverage.update(missingContentPx=12, extraContentPx=0, rgbOnlyDeviationPx=0)

        def measured(_canvas_output, base=None):
            return json.loads(json.dumps(base or {}))

        with mock.patch.object(signoff_recheck, 'remeasure_canvas_diagnostics', side_effect=measured) as remeasure:
            self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'expected_rig_version': job['rig_build_count'],
                'full_loop_observed': True, 'original_and_modules_viewed': True,
            })
            state = self.wait_signoff()
        self.assertTrue(remeasure.called)
        self.assertEqual(state['status'], 'failed', state.get('error'))
        self.assertIn('机器检查未通过', state['error'])
        recorded = self.manager._jobs[self.job_id]['remeasured']
        self.assertEqual(recorded['rig_version'], self.manager._jobs[self.job_id]['rig_build_count'])
        self.assertIsNone(recorded.get('error'))
        self.assertFalse(self.manager._jobs[self.job_id].get('locked'))
        self.assertTrue(self.manager._public_view(self.manager._jobs[self.job_id])['recheck_done'])
        # The completed recheck is what makes a documented override reachable.
        # The ordinary accept above stayed blocked; this second step is the
        # user's explicit acceptance of that same red.
        locked = self.manager.canvas_signoff_job(self.job_id, {
            'decision': 'pass', 'human_override': True,
            'expected_rig_version': self.manager._jobs[self.job_id]['rig_build_count'],
            'full_loop_observed': True, 'original_and_modules_viewed': True,
            'user_quote': '按当前机器警告锁定并导出',
        })
        self.assertTrue(locked['locked'])
        self.assertTrue(locked['human_override'])

    def test_yellow_motion_is_not_a_hard_red_override(self):
        job = self.manager._jobs[self.job_id]
        job['canvas_diagnostics']['motion_floor'] = {'status': 'fail'}
        job['canvas_diagnostics']['general_rig_gates'] = {
            'original_rest': True, 'independent_motion': True, 'no_gaps': None,
            'no_deformation': True, 'one_object_per_part': None,
            'no_visible_effect_cut': None,
        }
        job['remeasured'] = {'rig_version': job['rig_build_count'], 'error': None}
        view = self.manager._public_view(job)
        self.assertFalse(view['hard_red'])
        self.assertTrue(view['recheck_done'])
        self.assertFalse(view['human_preview']['passed'])
        with self.assertRaises(InvalidJobStateError) as ctx:
            self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'human_override': True,
                'expected_rig_version': job['rig_build_count'],
                'full_loop_observed': True, 'original_and_modules_viewed': True,
            })
        self.assertIn('没有需要人工确认的红灯', str(ctx.exception))
        self.assertFalse(job.get('locked'))

    def test_green_general_rig_batch_lock_stays_on_the_normal_path(self):
        """A green general rig stays unlocked only if the page sends an override.

        Unmeasured human gates make human_preview.passed false. After a
        recheck that found no canonical hard red, both workbenches must send
        human_override false, and the batch lock must succeed.
        """
        job = self.manager._jobs[self.job_id]
        job['canvas_diagnostics']['general_rig_gates'] = {
            'original_rest': True, 'independent_motion': True, 'no_gaps': None,
            'no_deformation': True, 'one_object_per_part': None,
            'no_visible_effect_cut': None,
        }
        job['remeasured'] = {'rig_version': job['rig_build_count'], 'error': None}
        view = self.manager._public_view(job)
        self.assertTrue(view['recheck_done'])
        self.assertFalse(view['hard_red'])
        self.assertIs(view['human_preview']['passed'], False)
        self.assertFalse(view['hard_red'] is True and view['recheck_done'] is True)

        folder = self.work / 'green-general'
        folder.mkdir()
        source = next(Path(job['job_dir']).rglob('*.png'))
        (folder / 'hero.png').write_bytes(source.read_bytes())
        batch = self.manager.batch_manager.create_or_rescan_batch(folder, name='green')
        item_id = batch['items'][0]['item_id']
        self.manager.batch_manager.update_item(
            batch['batch_id'], item_id, {'job_id': self.job_id, 'status': 'preview_ready'})

        def measured(_canvas_output, base=None):
            return json.loads(json.dumps(base or {}))

        with mock.patch.object(signoff_recheck, 'remeasure_canvas_diagnostics', side_effect=measured) as remeasure:
            locked = self.manager.lock_batch_item(batch['batch_id'], item_id, {
                'expected_job_id': self.job_id,
                'expected_rig_version': job['rig_build_count'],
                'full_loop_observed': True, 'original_and_modules_viewed': True,
                'human_override': False,
            })
        self.assertTrue(remeasure.called)
        item = next(row for row in locked['items'] if row['item_id'] == item_id)
        self.assertTrue(item['locked'])
        self.assertFalse(self.manager._jobs[self.job_id].get('human_override'))

    def test_green_preview_cannot_take_the_override_path(self):
        with self.assertRaises(InvalidJobStateError) as ctx:
            self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'human_override': True, 'expected_rig_version': 1,
                'full_loop_observed': True, 'original_and_modules_viewed': True,
            })
        self.assertIn('没有需要人工确认的红灯', str(ctx.exception))
        self.assertFalse(self.manager._jobs[self.job_id].get('locked'))

    def test_failed_tweak_does_not_drop_a_newer_save(self):
        started = threading.Event()
        release = threading.Event()
        calls = {'n': 0}
        real_bake = __import__('src.studio.fast_motion_tweak', fromlist=['bake_motion_revision']).bake_motion_revision

        def flaky(*args, **kwargs):
            calls['n'] += 1
            if calls['n'] == 1:
                started.set()
                self.assertTrue(release.wait(timeout=10))
                raise RuntimeError('first bake failed')
            return real_bake(*args, **kwargs)

        with mock.patch('src.studio.fast_motion_tweak.bake_motion_revision', side_effect=flaky):
            self.manager.layer_tweaks_job(self.job_id, self.tweak_payload(global_motion_scale=0.5))
            self.assertTrue(started.wait(timeout=10), 'first save never started')
            self.manager.layer_tweaks_job(self.job_id, self.tweak_payload(global_motion_scale=0.4))
            release.set()
            state = self.wait_tweak(timeout=60)
        self.assertEqual(state['status'], 'done', state.get('error'))
        self.assertNotIn('first bake failed', state.get('error') or '')
        self.assertEqual(self.manager._jobs[self.job_id]['canvas_global_motion_scale'], 0.4)
        self.assertEqual(calls['n'], 2)

    def test_signoff_failure_explains_without_locking(self):
        # Force the signoff worker down the actual pixel-remeasure path: with
        # the version already measured, a remeasure failure could never occur.
        self.manager._jobs[self.job_id]['remeasured'] = None
        with mock.patch('src.studio.server.StudioJobManager._remeasure_for_authorization',
                        side_effect=RuntimeError('sensor offline')):
            self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'expected_rig_version': 1,
                'full_loop_observed': True, 'original_and_modules_viewed': True,
            })
            state = self.wait_signoff()
        self.assertEqual(state['status'], 'failed')
        self.assertIn('sensor offline', state['error'])
        self.assertFalse(self.manager._jobs[self.job_id].get('locked'))

    def test_interrupted_states_recover_as_failed_plainly(self):
        job = self.manager._jobs[self.job_id]
        job['tweak_state'] = {'status': 'running', 'error': None}
        job['signoff_state'] = {'status': 'running', 'error': None}
        self.manager._persist_job_meta(job)
        fresh = type(self.manager)(self.work)
        recovered = fresh._jobs[self.job_id]
        self.assertEqual(recovered['tweak_state']['status'], 'failed')
        self.assertIn('重启', recovered['tweak_state']['error'])
        self.assertEqual(recovered['signoff_state']['status'], 'failed')

    def test_motion_only_detection(self):
        """Structural detection compares against what is already baked into
        the current preview rows: only an actual visibility or order change
        counts as structural."""
        manager = self.manager
        job = self.manager._jobs[self.job_id]
        rows = {row['name']: row for row in job['canvas_layers']}
        body = rows['body']
        self.assertTrue(manager._tweak_motion_only(
            {'layers': {'body': {'motion_ratio': 1}}, 'modules': {}, 'global_motion_scale': 1}, job))
        # Repeating the baked order/visibility verbatim is not structural.
        self.assertTrue(manager._tweak_motion_only(
            {'layers': {'body': {'drawOrder': body['drawOrder'], 'enabled': body['enabled']}},
             'modules': {}}, job))
        self.assertFalse(manager._tweak_motion_only(
            {'layers': {'body': {'enabled': not body['enabled']}}, 'modules': {}}, job))
        self.assertFalse(manager._tweak_motion_only(
            {'layers': {'body': {'drawOrder': body['drawOrder'] + 3}}, 'modules': {}}, job))
        # Without job rows (or for a layer absent from the rig) there is no
        # baked value to differ from: visibility changes of unknown layers
        # cannot reuse the bake, but a lone drawOrder key can never prove a
        # reorder either — the bake has nothing to reorder. This mirrors the
        # documented row-comparison semantics of _tweak_motion_only.
        self.assertFalse(manager._tweak_motion_only(
            {'layers': {'x': {'enabled': False}}, 'modules': {}}))
        self.assertTrue(manager._tweak_motion_only(
            {'layers': {'x': {'drawOrder': 3}}, 'modules': {}}, job))
        self.assertFalse(manager._tweak_motion_only(
            {'layers': {'body': {'motion_ratio': 1, 'effect_mode': 'keep', 'unknown_key': 1}},
             'modules': {}}, job))


if __name__ == '__main__':
    unittest.main()
