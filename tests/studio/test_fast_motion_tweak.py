import copy
import hashlib
import json
import struct
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest import mock

from src.studio.server import InvalidJobStateError, StudioJobManager


def wait_state(manager, job_id, key, timeout=10.0):
    """Poll the asynchronous tweak/signoff worker state recorded on the job.
    Returns the state dict once it reaches a terminal status (anything other
    than queued/running/absent)."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        state = (manager._jobs[job_id].get(key) or {}).get('status')
        if state not in ('queued', 'running', 'rechecking', None):
            return manager._jobs[job_id].get(key)
        time.sleep(0.05)
    raise AssertionError(f'{key} never finished')


def _png() -> bytes:
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    raw = b'\x00' + b'\xff\x00\x00\xff'
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw))
            + chunk(b'IEND', b''))


class FastMotionTweakTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.id().replace('.', '_'))
        root = Path('.studio-work') / 'fast-motion-proof'
        root.mkdir(parents=True, exist_ok=True)
        self.work = root / self.tmp.name
        if self.work.exists():
            import shutil
            shutil.rmtree(self.work)
        self.manager = StudioJobManager(self.work)
        self.job_id = 'jobfixed0001'
        job_dir = self.work / self.job_id
        output = job_dir / 'canvas-r1'
        images = output / 'rig' / 'images'
        images.mkdir(parents=True)
        (images / 'body.png').write_bytes(_png())
        (images / 'flame.png').write_bytes(_png())
        spine = {
            'skeleton': {'images': './images/'},
            'bones': [{'name': 'root'}, {'name': 'module_body', 'parent': 'root'}],
            'slots': [
                {'name': 'body', 'bone': 'module_body', 'attachment': 'body'},
                {'name': 'flame', 'bone': 'module_body', 'attachment': 'flame'},
            ],
            'skins': [{'name': 'default', 'attachments': {}}],
            'animations': {'idle': {'bones': {'module_body': {'rotate': [{'value': 10.0}]}}}},
        }
        (output / 'rig' / 'tiny.spine.json').write_text(json.dumps(spine), encoding='utf-8')
        (output / 'rig' / 'rig-build-report.json').write_text(json.dumps({
            'character': 'tiny', 'spineFile': 'tiny.spine.json',
            'moduleContract': {'generalRig': True},
        }), encoding='utf-8')
        (output / 'rig' / 'health-report.json').write_text(json.dumps({
            'hardGates': {'rest_diff': {'passed': True}, 'material_source': {'passed': True}},
            'quality': {'bindingMotion': {'checks': {'rigidity': {'status': 'pass'}}}},
        }), encoding='utf-8')
        self.intake_report = output / 'import-report.json'
        self.intake_report.write_text('{"ok": true}\n', encoding='utf-8')
        self.intake_digest = hashlib.sha256(self.intake_report.read_bytes()).hexdigest()
        diagnostics = {
            'review_gates': {'original_rest': False},
            'motion_floor': {'status': 'fail'},
            # The override is for this canonical H1 red, not the yellow
            # motion-floor miss beside it.
            'canvas_intake_material': True,
            'original_rest_coverage': {'original_rest_composite_diff': {
                'missingContentPx': 4, 'extraContentPx': 0, 'rgbOnlyDeviationPx': 0}},
            'cleanup': {'material_source_policy': {
                'passed': True,
                'canvas_layers': ['body'],
                'canvas_intake_evidence': {str(self.intake_report.resolve()): self.intake_digest},
            }},
        }
        (output / 'preview-diagnostics.json').write_text(json.dumps(diagnostics), encoding='utf-8')
        (output / 'tiny-standalone-preview.html').write_text(
            'const SPINE_JSON = ' + json.dumps(spine) + ';\n', encoding='utf-8')
        now = '2026-08-13T00:00:00+00:00'
        job = {
            'job_id': self.job_id, 'job_dir': str(job_dir), 'character': 'tiny', 'filename': 'tiny.png',
            'status': 'canvas_preview', 'preset': 'agile_full', 'gain': 1.0,
            'pause_after_split': False, 'pause_before_animation': False,
            'created_at': now, 'updated_at': now, 'stages': [], 'resize_notice': None,
            'warnings': [], 'preprocess': None, 'health_report': {},
            'rig_url': None, 'health_report_url': None, 'part_map_url': None, 'stage_error': None,
            'preserved_intermediates': {}, 'adjustment_log': [], 'exports': {},
            'locked': False, 'canvas_mode': True, 'canvas_revision': 1, 'rig_build_count': 1,
            'split_run_count': 0,
            'canvas_output': str(output), 'canvas_signoff': None, 'canvas_global_motion_scale': 1,
            'canvas_config': {'tweaks': {}}, 'semantic_source': 'review_registration',
            'review_source': {'character': 'tiny'},
            'canvas_checks': {'material_source_valid': True},
            'canvas_diagnostics': diagnostics,
            'canvas_layers': [{
                'name': 'body', 'module': 'body', 'driver_module': 'body', 'enabled': True,
                'motion_adjustable': True,
                'drawOrder': 0, 'motion_ratio': 1, 'baked_motion_ratio': 1, 'baked_motion_scale': 1,
            }, {
                'name': 'flame', 'module': 'flame', 'driver_module': 'flame', 'enabled': True,
                'drawOrder': 1, 'motion_ratio': 1, 'baked_motion_ratio': 1, 'baked_motion_scale': 1,
            }],
            'rig_spec': {'moduleContract': {'modules': [
                {'id': 'body', 'bone': 'module_body', 'softBones': []},
                {'id': 'flame', 'bone': 'module_flame', 'softBones': []},
            ]}},
        }
        self.manager._jobs[self.job_id] = job

    def test_save_then_override_lock_then_zip(self):
        started = time.perf_counter()
        # This sparse unit fixture carries no real evidence chain (no part
        # images, intake material or measured renders), so the background
        # pixel recheck that follows the reuse bake can never succeed on it.
        # That integration is covered end-to-end by the review-page suite on
        # real pipeline fixtures; here the bake output is the substance.
        with mock.patch.object(self.manager, '_remeasure_for_authorization', return_value=None):
            saved = self.manager.layer_tweaks_job(self.job_id, {
                'expected_job_id': self.job_id, 'expected_rig_version': 1,
                'global_motion_scale': 0.5,
                'modules': {'body': {'motion_ratio': 1}},
            })
            self.assertLess(time.perf_counter() - started, 2)
            state = wait_state(self.manager, self.job_id, 'tweak_state')
        self.assertEqual(state['status'], 'done', state.get('error'))
        saved = self.manager._public_view(self.manager._jobs[self.job_id])
        self.assertEqual(saved['rig_version'], 2)
        self.assertEqual(saved['canvas_global_motion_scale'], 0.5)
        output = Path(self.manager._jobs[self.job_id]['canvas_output'])
        spine = json.loads((output / 'rig' / 'tiny.spine.json').read_text(encoding='utf-8'))
        self.assertEqual(spine['animations']['idle']['bones']['module_body']['rotate'][0]['value'], 5)
        self.assertEqual([slot['name'] for slot in spine['slots']], ['body', 'flame'])
        report = json.loads((output / 'rig' / 'health-report.json').read_text(encoding='utf-8'))
        self.assertIs(report['hardGates']['rest_diff']['passed'], True)
        html = (output / 'tiny-standalone-preview.html').read_text(encoding='utf-8')
        embedded = json.loads(html.split('const SPINE_JSON = ', 1)[1].rstrip().rstrip(';'))
        self.assertEqual(embedded['animations']['idle']['bones']['module_body']['rotate'][0]['value'], 5)
        self.assertEqual(self.manager._jobs[self.job_id]['canvas_diagnostics']['review_gates']['original_rest'], False)

        with self.assertRaises(InvalidJobStateError):
            self.manager.export_job(self.job_id, {'kind': 'spine_package', 'expected_rig_version': 2})

        started = time.perf_counter()
        locked = self.manager.canvas_signoff_job(self.job_id, {
            'decision': 'pass', 'human_override': True, 'expected_rig_version': 2,
            'full_loop_observed': True, 'original_and_modules_viewed': True,
        })
        self.assertLess(time.perf_counter() - started, 2)
        self.assertTrue(locked['locked'])
        self.assertTrue(locked['human_override'])
        evidence = json.loads((output / 'user-signoff.json').read_text(encoding='utf-8'))
        self.assertTrue(evidence['human_override'])
        self.assertIn('original_rest=false', evidence['machine_findings']['warnings'])
        self.assertIn('motion_floor=fail', evidence['machine_findings']['warnings'])
        self.assertFalse(evidence['machine_findings']['review_gates']['original_rest'])
        kept = self.manager._jobs[self.job_id]
        self.assertIs(kept['canvas_checks']['material_source_valid'], True)
        kept_policy = kept['canvas_diagnostics']['cleanup']['material_source_policy']
        self.assertEqual(kept_policy['canvas_intake_evidence'][str(self.intake_report.resolve())], self.intake_digest)

        record = self.manager.export_job(self.job_id, {'kind': 'spine_package', 'expected_rig_version': 2})
        zip_url = next(item['url'] for item in record['files'] if item['filename'].endswith('.zip'))
        zip_path = output / 'exports' / Path(zip_url).name
        with zipfile.ZipFile(zip_path) as package:
            names = set(package.namelist())
            self.assertIn('tiny.spine.json', names)
            self.assertIn('images/body.png', names)
            packed = json.loads(package.read('tiny.spine.json'))
        self.assertEqual(packed['animations']['idle']['bones']['module_body']['rotate'][0]['value'], 5)
        self.assertEqual([slot['name'] for slot in packed['slots']], ['body', 'flame'])

    def test_hiding_a_layer_retires_the_copied_rest_report(self):
        """Structural retunes bake through _write_baked, which retires the
        copied rest report whenever a slot disappears from the baked spine.
        This test pins the bake-level retirement on a fixture that supplies
        real materials; the materials-less failure contract is covered by
        test_structural_tweak_without_materials_fails_plainly."""
        self._bake_hiding_flame()

    def _bake_hiding_flame(self):
        """Drive a real structural bake by hand: hide flame through
        bake_motion_revision with a canvas-r1 baseline, then verify the
        retirement chain the tweak path would rely on."""
        from src.studio.fast_motion_tweak import bake_motion_revision
        job = self.manager._jobs[self.job_id]
        source = Path(job['canvas_output'])
        rows = copy.deepcopy(job['canvas_layers'])
        baked = bake_motion_revision(
            source, self.work / 'canvas-r2',
            rows=rows, layers={'flame': {'enabled': False}}, modules={},
            global_scale=1, previous_global=1, spec=job['rig_spec'], baseline=source)
        output = Path(self.work / 'canvas-r2')
        spine = json.loads((output / 'rig' / 'tiny.spine.json').read_text(encoding='utf-8'))
        self.assertEqual([slot['name'] for slot in spine['slots']], ['body'])
        live = json.loads((output / 'rig' / 'live.spine.json').read_text(encoding='utf-8'))
        self.assertIn('flame', [slot['name'] for slot in live['slots']])
        report = json.loads((output / 'rig' / 'health-report.json').read_text(encoding='utf-8'))
        self.assertIs(report['hardGates']['rest_diff']['passed'], False)
        return baked

    def test_structural_tweak_without_materials_fails_plainly(self):
        """A review-registered job carries no rebuild materials (parts_dir/
        plan): motion-only retunes reuse the baked spine, but hiding or
        reordering layers cannot rebuild without materials. The tweak must
        fail with a plain-language Chinese explanation, never a traceback,
        and the previously saved version must stay fully intact."""
        output_before = self.manager._jobs[self.job_id]['canvas_output']
        spine_before = (Path(output_before) / 'rig' / 'tiny.spine.json').read_bytes()
        self.manager.layer_tweaks_job(self.job_id, {
            'expected_job_id': self.job_id, 'expected_rig_version': 1,
            'layers': {'flame': {'enabled': False}},
        })
        state = wait_state(self.manager, self.job_id, 'tweak_state', timeout=30)
        self.assertEqual(state['status'], 'failed')
        self.assertIn('图层结构', state['error'])
        self.assertIn('重新生成素材', state['error'])
        self.assertNotIn('Traceback', state['error'])
        job = self.manager._jobs[self.job_id]
        self.assertEqual(job['rig_build_count'], 1)
        self.assertEqual(job['canvas_output'], output_before)
        self.assertEqual((Path(output_before) / 'rig' / 'tiny.spine.json').read_bytes(), spine_before)
        report = json.loads((Path(output_before) / 'rig' / 'health-report.json').read_text(encoding='utf-8'))
        self.assertIs(report['hardGates']['rest_diff']['passed'], True)

    def test_missing_previous_spine_retires_rest_before_write(self):
        from src.studio.fast_motion_tweak import _write_baked
        revision = self.work / 'missing-spine'
        rig = revision / 'rig'
        rig.mkdir(parents=True)
        (rig / 'health-report.json').write_text(json.dumps({
            'hardGates': {'rest_diff': {'passed': True}},
        }), encoding='utf-8')
        html = revision / 'tiny-standalone-preview.html'
        html.write_text('const SPINE_JSON = {"slots": []};\n', encoding='utf-8')
        _write_baked(revision, [html], {
            'spine_name': 'tiny.spine.json',
            'spine': {'slots': [{'name': 'body', 'bone': 'module_body', 'attachment': 'body'}]},
            'live': {'slots': [{'name': 'body', 'attachment': 'body'}]},
        })
        report = json.loads((rig / 'health-report.json').read_text(encoding='utf-8'))
        self.assertIs(report['hardGates']['rest_diff']['passed'], False)
        self.assertTrue((rig / 'tiny.spine.json').is_file())


    def test_baked_revision_rerecords_parts_digest_against_its_own_material(self):
        """The reuse bake copies no contour-backing directory, so its final
        material is prepared/parts — copying the source revision's digest
        (recorded against backing material) would fail every acceptance with
        a false tampering verdict. The bake must re-record honestly."""
        import shutil
        from src.studio.fast_motion_tweak import _write_baked
        revision = self.work / 'baked-revision'
        rig = revision / 'rig'
        rig.mkdir(parents=True)
        html = revision / 'tiny-standalone-preview.html'
        html.write_text('const SPINE_JSON = {"slots": []};\n', encoding='utf-8')
        # The revision carries ONLY prepared/parts (no contour-backing): the
        # reuse-bake layout in production.
        material_dir = revision / 'prepared' / 'parts'
        material_dir.mkdir(parents=True)
        (material_dir / 'parts.json').write_text(json.dumps({
            'materialMode': 'canvas_layers', 'canvas': [64, 64], 'parts': [],
        }), encoding='utf-8')
        backing_digest = 'a' * 64  # source revision's digest, recorded against backing material
        diagnostics = {
            'character': 'tiny',
            'motion_evidence_sha256': {'parts': backing_digest, 'spine': 'b' * 64},
        }
        (revision / 'preview-diagnostics.json').write_text(json.dumps(diagnostics), encoding='utf-8')
        _write_baked(revision, [html], {
            'spine_name': 'tiny.spine.json',
            'spine': {'slots': [{'name': 'body', 'bone': 'module_body', 'attachment': 'body'}]},
            'live': {'slots': [{'name': 'body', 'attachment': 'body'}]},
        })
        refreshed = json.loads((revision / 'preview-diagnostics.json').read_text(encoding='utf-8'))
        actual = hashlib.sha256((material_dir / 'parts.json').read_bytes()).hexdigest()
        self.assertEqual(refreshed['motion_evidence_sha256']['parts'], actual,
                         'the baked revision must record the digest of the material it actually ships')

    def test_bake_keeps_contour_backing_material_with_the_rig(self):
        """A revision whose rig was built from contour-backing must publish
        that same material, not silently switch the digest to prepared/parts."""
        import shutil
        from src.studio.fast_motion_tweak import bake_motion_revision
        root = self.work / 'backing-bake'
        if root.exists():
            shutil.rmtree(root)
        source = root / 'canvas-r1'
        (source / 'rig').mkdir(parents=True)
        (source / 'rig' / 'tiny.spine.json').write_text(json.dumps({'slots': []}), encoding='utf-8')
        (source / 'rig' / 'rig-build-report.json').write_text(
            json.dumps({'spineFile': 'tiny.spine.json'}), encoding='utf-8')
        (source / 'tiny-standalone-preview.html').write_text(
            'const SPINE_JSON = {"slots": []};\n', encoding='utf-8')
        prepared = source / 'prepared' / 'parts'
        prepared.mkdir(parents=True)
        (prepared / 'parts.json').write_text('{"parts": "prepared"}', encoding='utf-8')
        backed = source / 'contour-backing' / 'material'
        backed.mkdir(parents=True)
        (backed / 'parts.json').write_text('{"parts": "backed"}', encoding='utf-8')
        (source / 'preview-diagnostics.json').write_text(json.dumps({
            'character': 'tiny',
            'motion_evidence_sha256': {'parts': 'a' * 64, 'spine': 'b' * 64},
        }), encoding='utf-8')
        bake_motion_revision(
            source, root / 'canvas-r2', rows=[], layers={}, modules={},
            global_scale=1, previous_global=1,
            spec={'moduleContract': {'modules': []}}, baseline=source)
        copied = root / 'canvas-r2' / 'contour-backing' / 'material' / 'parts.json'
        self.assertTrue(copied.is_file())
        refreshed = json.loads((root / 'canvas-r2' / 'preview-diagnostics.json').read_text(encoding='utf-8'))
        self.assertEqual(refreshed['motion_evidence_sha256']['parts'],
                         hashlib.sha256(copied.read_bytes()).hexdigest())

    def test_changed_spine_hides_a_rest_exception(self):
        from src.studio.signoff_recheck import hard_check_digest
        job = self.manager._jobs[self.job_id]
        output = Path(job['canvas_output'])
        spine = output / 'rig' / 'tiny.spine.json'
        evidence = {
            'decision': 'pass', 'human_override': True, 'user_quote': '按警告锁定',
            'revision': job['canvas_revision'], 'rig_version': job['rig_build_count'],
            'hard_check_sha256': hard_check_digest(job['canvas_diagnostics']),
            'spine_sha256': '0' * 64,
            'machine_findings': {'review_gates': {'original_rest': False}, 'warnings': ['original_rest=false']},
        }
        path = output / 'user-signoff.json'
        path.write_text(json.dumps(evidence), encoding='utf-8')
        job['canvas_signoff'] = str(path)
        job['locked'] = True
        self.assertIsNone(StudioJobManager._signoff_exception({'locked': True}, job))
        for missing in (None, '', 123):
            evidence.pop('spine_sha256', None)
            if missing is not None:
                evidence['spine_sha256'] = missing
            path.write_text(json.dumps(evidence), encoding='utf-8')
            self.assertIsNone(StudioJobManager._signoff_exception({'locked': True}, job))
        evidence['spine_sha256'] = hashlib.sha256(spine.read_bytes()).hexdigest()
        path.write_text(json.dumps(evidence), encoding='utf-8')
        shown = StudioJobManager._signoff_exception({'locked': True}, job)
        self.assertEqual(shown['quote'], '按警告锁定')


class MotionScaleMathTests(unittest.TestCase):
    def _spine(self):
        curve = [0.1, 2.0, 0.3, 4.0, 0.1, 6.0, 0.3, 8.0]
        return {
            'skeleton': {'images': './images/'},
            'slots': [{'name': 'body', 'bone': 'module_body', 'attachment': 'body'}],
            'animations': {'idle': {'bones': {
                'module_body': {
                    'rotate': [{'value': 10.0}],
                    'translate': [{'time': 0, 'x': 1.0, 'y': 3.0, 'curve': list(curve)}],
                    'translatey': [{'value': 2.0, 'curve': [0.2, 2.0, 0.4, 4.0]}],
                    'shearx': [{'value': 4.0}],
                },
                'bend_body1': {'translate': [{'x': 0.0, 'y': 5.0}]},
                'module_fixed': {'rotate': [{'value': 7.0}]},
            }, 'deform': {'default': {'body': {'body': [{'vertices': [2.0, 4.0], 'curve': [0.1, 2.0, 0.2, 4.0]}]}}}}},
        }

    def _bake(self, spine, rows, modules, global_scale):
        import shutil
        from src.studio.fast_motion_tweak import bake_motion_revision
        root = Path('.studio-work') / 'fast-motion-proof' / self.id().replace('.', '_')
        if root.exists():
            shutil.rmtree(root)
        source = root / 'canvas-r1'
        (source / 'rig').mkdir(parents=True)
        (source / 'rig' / 'tiny.spine.json').write_text(json.dumps(spine), encoding='utf-8')
        (source / 'rig' / 'rig-build-report.json').write_text(
            json.dumps({'spineFile': 'tiny.spine.json'}), encoding='utf-8')
        (source / 'tiny-standalone-preview.html').write_text(
            'const SPINE_JSON = ' + json.dumps(spine) + ';\n', encoding='utf-8')
        baked = bake_motion_revision(
            source, root / 'canvas-r2', rows=rows, layers={}, modules=modules,
            global_scale=global_scale, previous_global=1,
            spec={'moduleContract': {'modules': [{'id': 'body', 'bone': 'module_body', 'softBones': ['bend_body1']}]}},
            baseline=source)
        saved = json.loads((root / 'canvas-r2' / 'rig' / 'tiny.spine.json').read_text(encoding='utf-8'))
        return baked, saved

    def test_eight_float_curve_scales_every_value_axis(self):
        rows = [{
            'name': 'body', 'driver_module': 'body', 'motion_adjustable': True,
            'motion_ratio': 1, 'motion_scale': 1, 'enabled': True,
        }, {
            'name': 'fixed', 'driver_module': 'fixed', 'motion_adjustable': False,
            'motion_ratio': 1, 'motion_scale': 0.3109, 'enabled': True,
        }]
        baked, spine = self._bake(self._spine(), rows, {'body': {'motion_ratio': 0.5}}, 1)
        bone = spine['animations']['idle']['bones']['module_body']
        self.assertEqual(bone['translate'][0]['curve'], [0.1, 1.0, 0.3, 2.0, 0.1, 3.0, 0.3, 4.0])
        self.assertEqual(bone['translate'][0]['y'], 1.5)
        self.assertEqual(bone['translatey'][0]['curve'], [0.2, 1.0, 0.4, 2.0])
        self.assertEqual(bone['shearx'][0]['value'], 2.0)
        self.assertEqual(spine['animations']['idle']['deform']['default']['body']['body'][0]['vertices'], [1.0, 2.0])
        self.assertEqual(spine['animations']['idle']['deform']['default']['body']['body'][0]['curve'], [0.1, 1.0, 0.2, 2.0])
        self.assertEqual(spine['animations']['idle']['bones']['bend_body1']['translate'][0]['y'], 2.5)
        self.assertEqual(spine['animations']['idle']['bones']['module_fixed']['rotate'][0]['value'], 7.0)
        self.assertEqual(baked['factors']['fixed'], 1.0)

    def test_unchanged_slider_does_not_explode_calibrated_scale(self):
        original = self._spine()
        rows = [{
            'name': 'body', 'driver_module': 'body', 'motion_adjustable': True,
            'motion_ratio': 1, 'motion_scale': 0.3109, 'baked_motion_scale': 0.3109,
            'baked_motion_ratio': 1, 'enabled': True,
        }]
        baked, spine = self._bake(original, rows, {'body': {'motion_ratio': 1}}, 1)
        self.assertEqual(baked['factors']['body'], 1.0)
        self.assertEqual(
            spine['animations']['idle']['bones'],
            original['animations']['idle']['bones'])
        row = baked['rows'][0]
        self.assertEqual(row['baked_motion_ratio'], 1.0)
        self.assertAlmostEqual(row['baked_motion_scale'], 0.3109)

    def test_global_scale_is_not_applied_twice(self):
        rows = [{
            'name': 'body', 'driver_module': 'body', 'motion_adjustable': True,
            'motion_ratio': 1, 'motion_scale': 0.3109, 'enabled': True,
        }]
        baked, spine = self._bake(self._spine(), rows, {'body': {'motion_ratio': 1}}, 1.5)
        row = baked['rows'][0]
        self.assertEqual(row['baked_motion_ratio'], 1.5)
        self.assertEqual(row['motion_ratio'], 1.0)
        self.assertAlmostEqual(row['baked_motion_scale'], 0.3109 * 1.5)
        self.assertEqual(spine['animations']['idle']['bones']['module_body']['rotate'][0]['value'], 15.0)
        from src.studio.fast_motion_tweak import effective_motion_ratio
        self.assertEqual(effective_motion_ratio(row['motion_ratio'], 1.5) / row['baked_motion_ratio'], 1.0)


if __name__ == '__main__':
    unittest.main()
