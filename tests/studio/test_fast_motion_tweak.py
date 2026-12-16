import hashlib
import json
import struct
import time
import unittest
import zipfile
import zlib
from pathlib import Path

from src.studio.server import InvalidJobStateError, StudioJobManager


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
        saved = self.manager.layer_tweaks_job(self.job_id, {
            'expected_job_id': self.job_id, 'expected_rig_version': 1,
            'global_motion_scale': 0.5,
            'modules': {'body': {'motion_ratio': 1}},
        })
        self.assertLess(time.perf_counter() - started, 2)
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
        self.manager.layer_tweaks_job(self.job_id, {
            'expected_job_id': self.job_id, 'expected_rig_version': 1,
            'layers': {'flame': {'enabled': False}},
        })
        output = Path(self.manager._jobs[self.job_id]['canvas_output'])
        spine = json.loads((output / 'rig' / 'tiny.spine.json').read_text(encoding='utf-8'))
        self.assertEqual([slot['name'] for slot in spine['slots']], ['body'])
        live = json.loads((output / 'rig' / 'live.spine.json').read_text(encoding='utf-8'))
        self.assertIn('flame', [slot['name'] for slot in live['slots']])
        report = json.loads((output / 'rig' / 'health-report.json').read_text(encoding='utf-8'))
        self.assertIs(report['hardGates']['rest_diff']['passed'], False)
        with self.assertRaisesRegex(InvalidJobStateError, 'rest_diff'):
            self.manager.canvas_signoff_job(self.job_id, {
                'decision': 'pass', 'human_override': True, 'expected_rig_version': 2,
                'full_loop_observed': True, 'original_and_modules_viewed': True,
            })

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
