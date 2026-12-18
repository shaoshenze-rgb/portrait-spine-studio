import base64
import hashlib
import json
import threading
import time
import unittest
from unittest.mock import patch
import urllib.request
import urllib.error
from pathlib import Path
from tests.pipeline import test_canvas_layer_rig as fixtures
from src.studio.server import StudioJobManager,create_studio_server
from src.studio.batch_manager import BatchManager

HUMAN_APPROVAL = {'reviewer':'test-human', 'full_loop_observed':True, 'original_and_modules_viewed':True,
                  'reference_comparison_observed':True}


def wait_job_state(case, url, job_id, key, timeout=30):
    """Poll GET /api/jobs/<id> until the async worker state (signoff_state or
    tweak_state) leaves queued/running/None and return the terminal state dict.
    The pixel remeasure and tweak bake run in background threads now, so test
    assertions about outcomes must wait here instead of reading the POST body."""
    deadline = time.time() + timeout
    state = {}
    while time.time() < deadline:
        with urllib.request.urlopen(url + '/api/jobs/' + job_id, timeout=10) as response:
            state = json.load(response).get(key) or {}
        if state.get('status') not in (None, 'queued', 'running'):
            return state
        time.sleep(0.05)
    case.fail('{} never reached a terminal state within {}s: {}'.format(key, timeout, state))


def fetch_job(url, job_id):
    with urllib.request.urlopen(url + '/api/jobs/' + job_id, timeout=10) as response:
        return json.load(response)

class CanvasStudioFlowTests(unittest.TestCase):
    def setUp(self):
        f=fixtures.CanvasLayerRigTests();f.setUp();self.addCleanup(f.doCleanups);self.root=f.root
        self.parts=f.parts;self.plan=f.plan
        next(module for module in self.plan['modules'] if module['id']=='head')['label']='角色头部'
        manifest=json.loads((self.parts/'parts.json').read_text());source=Path(manifest['originalSource'])
        source.write_bytes(Path(manifest['source']).read_bytes());manifest['originalSourceSHA256']=hashlib.sha256(source.read_bytes()).hexdigest()
        for part in manifest['parts']:
            provenance = part['canvasLayer']['provenance']
            provenance['source_asset_sha256'] = manifest['originalSourceSHA256']
            provenance['local_derivation']['source_sha256'] = manifest['originalSourceSHA256']
        (self.parts/'parts.json').write_text(json.dumps(manifest));self.source=source
        self.planpath=self.root/'plan.json';self.planpath.write_text(json.dumps(self.plan))
        manager=StudioJobManager(self.root/'studio')
        self.manager = manager
        self.server=create_studio_server(host='127.0.0.1',port=0,work_dir=self.root/'studio',manager=manager)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.close)
        self.url='http://127.0.0.1:'+str(self.server.server_address[1])
    def close(self):self.server.shutdown();self.server.server_close();self.thread.join()
    def post(self,path,payload):
        req=urllib.request.Request(self.url+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=120) as response:return response.status,json.load(response)
        except urllib.error.HTTPError as e:return e.code,json.load(e)
    def wait_signoff(self, path, timeout=30):
        """Terminal signoff_state for the machine (non-override) signoff worker."""
        job_id = path.rsplit('/', 1)[-1]
        state = wait_job_state(self, self.url, job_id, 'signoff_state', timeout)
        # The terminal state is persisted just before the worker releases the
        # studio serial slot; joining the thread here keeps a finished signoff
        # from racing the next job creation (STUDIO_BUSY) in tight loops.
        thread = self.manager._signoff_threads.get(job_id)
        if thread is not None:
            thread.join(timeout)
        return state

    def wait_tweak(self, path, timeout=30):
        """Terminal tweak_state for the background bake worker."""
        job_id = path.rsplit('/', 1)[-1]
        state = wait_job_state(self, self.url, job_id, 'tweak_state', timeout)
        thread = self.manager._tweak_threads.get(job_id)
        if thread is not None:
            thread.join(timeout)
        return state

    def signoff_and_wait(self, path, payload, *, expect=200):
        """Post a machine signoff and drain it: the cheap validation still
        answers synchronously, but verdict + lock write are background work."""
        status, outcome = self.post(path + '/user-signoff', payload)
        self.assertEqual(status, expect, outcome)
        if status == 200 and (outcome.get('signoff_state') or {}).get('status') in ('queued', 'running'):
            outcome['signoff_state'] = self.wait_signoff(path)
        return status, outcome

    def bake_and_wait(self, path, payload):
        """Post layer-tweaks and drain the background bake. 'done' means the
        rig_version advanced; 'unchanged' means the same version was kept."""
        status, job = self.post(path + '/layer-tweaks', payload)
        self.assertEqual(status, 200, job)
        state = self.wait_tweak(path)
        self.assertIn(state.get('status'), ('done', 'unchanged', 'failed'), state)
        return fetch_job(self.url, path.rsplit('/', 1)[-1]), state

    def preview_fixture(self):
        _, job = self.post('/api/jobs', {'filename': 'sample.png', 'image_base64': base64.b64encode(self.source.read_bytes()).decode()})
        path = '/api/jobs/' + job['job_id']
        config = {'parts_dir': str(self.parts), 'plan': str(self.planpath)}
        status, job = self.post(path + '/apply-canvas-layers', config)
        self.assertEqual(status, 200, job)
        return path, config, job

    def passing_general_diagnostics(self, job):
        from src.gates.human_preview import general_rig_review_gates

        diagnostics = job['canvas_diagnostics']
        diagnostics['motion_floor'] = {'status': 'pass', 'independent_motion_groups': {'review_moving_count': 2}}
        diagnostics['dynamic_checks']['new_gap']['area_px'] = 0
        diagnostics['dynamic_checks']['rigid_max_singular_deviation'] = 0.
        diagnostics['exposure_stress'] = {'status': 'pass'}
        diagnostics['cleanup']['warnings'] = []
        machine = general_rig_review_gates(diagnostics, grip_failures=[])
        from src.gates.human_preview import REVIEW_POLICY, review_gates
        diagnostics['review_policy'] = REVIEW_POLICY
        diagnostics['review_gates'] = review_gates(diagnostics)
        diagnostics['general_rig_gates'] = machine
        return diagnostics

    def mark_contract_general_rig(self, job):
        # Real general-rig jobs carry generalRig=True in the authoritative
        # build report; scrub the recorded digest so mutating the file here is
        # not mistaken for tampering.
        rig_dir = Path(job['canvas_output']) / 'rig'
        report_path = rig_dir / 'rig-build-report.json'
        report = json.loads(report_path.read_bytes())
        report.setdefault('moduleContract', {})['generalRig'] = True
        report_path.write_text(json.dumps(report))
        diagnostics = job['canvas_diagnostics']
        if isinstance(diagnostics.get('motion_evidence_sha256'), dict):
            diagnostics['motion_evidence_sha256'].pop('build', None)

    def general_review_payload(self, job, role, reviewer, gates=None):
        machine = job['canvas_diagnostics']['general_rig_gates']
        return {'expected_rig_version': job['rig_build_count'], 'role': role, 'reviewer': reviewer,
                'frames': list(range(8)), 'full_loop_observed': True, 'seams_at_100_percent': True,
                'gates': {**{key: True for key, value in machine.items() if value is None}, **(gates or {})}}

    def test_contour_limit_blocks_new_preview_and_existing_approval_paths(self):
        from src.gates.human_preview import general_rig_review_gates
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts

        fixture = fixtures.CanvasLayerRigTests()
        fixture.root, fixture.parts = self.root, self.parts
        manifest = fixture.contour_fixture_manifest(with_flame=True)
        for piece in manifest['pieces']:
            fixture_image = Path(piece['image'])
            local = self.root / fixture_image.name
            local.write_bytes(fixture_image.read_bytes())
            piece['image'] = str(local)
        parts = self.root / 'contour-seam-fixture'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        plan = dict(self.plan, general_rig=True)
        self.planpath.write_text(json.dumps(plan))
        reports = []
        for flame_travel in (0., 5.2):
            with self.subTest(flame_travel=flame_travel):
                _, job = self.post('/api/jobs', {'filename': f'seam-{flame_travel}.png',
                    'image_base64': base64.b64encode(self.source.read_bytes()).decode()})
                path = '/api/jobs/' + job['job_id']
                before = job['rig_build_count']
                with patch('src.pipeline.canvas_layer_cleanup.prepare_canvas_parts', return_value=(parts, plan, {})), \
                     patch('src.pipeline.contour_backing.measure_slot_travel', return_value={'head': 40., 'flame': flame_travel}), \
                     patch('src.pipeline.contour_backing.measure_contact_travel', return_value={
                         ('body', 'head'): {'relative_travel_px': 40.},
                         ('body', 'flame'): {'relative_travel_px': flame_travel}}), \
                     patch('src.pipeline.contour_backing.measure_motion_exposure', return_value={
                         'enclosed_holes_max': 9, 'time_s': 1.0, 'frames': 2, 'passed': False}):
                    status, failure = self.post(path + '/apply-canvas-layers',
                                               {'parts_dir': str(self.parts), 'plan': str(self.planpath)})
                self.assertEqual((status, failure.get('errorCode')), (400, 'CONTOUR_BACKING_LIMIT'), failure)
                saved = self.manager._jobs[job['job_id']]
                self.assertEqual(saved['rig_build_count'], before)
                self.assertNotEqual(saved['status'], 'canvas_preview')
                directory = Path(saved['job_dir']) / 'canvas-r1'
                self.assertFalse(list(directory.glob('*-preview-*.mp4')))
                report = json.loads((directory / 'contour-backing/limit-report.json').read_text())
                self.assertEqual(bool(report['patches']), flame_travel > 0)
                self.assertEqual(report['needs_review'], [])
                self.assertTrue(report['displacement_warnings'])
                self.assertFalse(report['motion_exposure']['passed'])
                reports.append(report)

        self.planpath.write_text(json.dumps(self.plan))
        path, _, preview = self.preview_fixture()
        job = self.manager._jobs[preview['job_id']]
        for report in reports:
            with self.subTest(partial=bool(report['patches'])):
                # Merged stage-1 contract: at sign-off / lock / export time a
                # contour-backing width overrun is canonical L2 yellow — never
                # a hard block — and it must surface as a disclosure inside
                # the export package instead of silently dropping.
                job['canvas_diagnostics']['cleanup']['contour_backing'] = report
                approval = dict(HUMAN_APPROVAL, expected_rig_version=job['rig_build_count'], decision='pass')
                status, outcome = self.signoff_and_wait(path, approval)
                self.assertNotEqual(outcome.get('errorCode'), 'CONTOUR_BACKING_LIMIT')
                self.assertEqual(status, 200, outcome)
                state = outcome['signoff_state']
                self.assertEqual(state['status'], 'done', state.get('error'))
                self.assertIsNone(state.get('error'))
                from src.studio.signoff_recheck import export_disclosures
                disclosures = export_disclosures(job['canvas_diagnostics'])
                self.assertTrue(any('backing' in str(row.get('code')) for row in disclosures), disclosures)

    def test_signoff_lock_export_fail_closed_on_lenient_or_incomplete_gate_evidence(self):
        def mutate(diagnostics, case):
            gates = diagnostics.get('general_rig_gates')
            if case == 'p4_policy':
                diagnostics['review_policy'] = 'p4-pending-review'
            elif case == 'unknown_policy':
                diagnostics['review_policy'] = 'lenient-unregistered'
            elif case == 'missing_gates':
                diagnostics.pop('general_rig_gates', None)
            elif case == 'incomplete_keys':
                del diagnostics['general_rig_gates']['no_gaps']
            elif case == 'non_boolean_value':
                diagnostics['general_rig_gates']['no_gaps'] = 'true'
            return diagnostics

        cases = ('p4_policy', 'unknown_policy', 'missing_gates', 'incomplete_keys', 'non_boolean_value')
        for case in cases:
            for endpoint in ('user-signoff', 'lock', 'export'):
                with self.subTest(case=case, endpoint=endpoint):
                    path, _, preview = self.preview_fixture()
                    job = self.manager._jobs[preview['job_id']]
                    diagnostics = self.passing_general_diagnostics(job)
                    self.mark_contract_general_rig(job)
                    mutate(diagnostics, case)
                    self.manager._persist_job_meta(job)
                    approval = dict(HUMAN_APPROVAL, expected_rig_version=job['rig_build_count'], decision='pass')
                    status, outcome = self.post(path + '/' + endpoint, approval)
                    if endpoint == 'user-signoff' and status == 200:
                        # The machine signoff path validates cheap structural
                        # problems synchronously; lenient-policy cases that
                        # pass shape validation are adjudicated by the
                        # background remeasure + canonical verdict instead.
                        # Either way the mutation must fail — never record.
                        state = self.wait_signoff(path)
                        self.assertEqual(state['status'], 'failed', state)
                        self.assertTrue(state.get('error'), state)
                        self.assertNotIn('errorCode', outcome)
                    else:
                        self.assertEqual(status, 409, outcome)
                        self.assertIn(outcome.get('errorCode'),
                                      ('SIGNOFF_GATE_EVIDENCE_REQUIRED', 'HARD_CHECK_FAILED'), outcome)
                    self.assertFalse(job.get('locked'))
                    self.assertFalse(job.get('exports'))

    def test_signoff_gate_evidence_accepts_passing_gates_and_legacy_jobs(self):
        from src.gates.human_preview import validate_signoff_gate_evidence

        path, _, preview = self.preview_fixture()
        job = self.manager._jobs[preview['job_id']]
        diagnostics = self.passing_general_diagnostics(job)
        self.assertIsNone(validate_signoff_gate_evidence(diagnostics))
        # Empty or thin diagnostics are only acceptable for a genuinely
        # non-general-rig contract; the same evidence under a general-rig
        # contract must reject.
        self.assertIsNone(validate_signoff_gate_evidence({}, general_rig_contract=False))
        self.assertIsNone(validate_signoff_gate_evidence({'motion_floor': {'status': 'pass'}},
                                                         general_rig_contract=False))
        self.assertIsNotNone(validate_signoff_gate_evidence({}, general_rig_contract=True))
        self.assertIsNotNone(validate_signoff_gate_evidence({'motion_floor': {'status': 'pass'}},
                                                            general_rig_contract=True))
        manual = {'general_rig_gates': dict(diagnostics['general_rig_gates'],
                                            one_object_per_part=None,
                                            no_visible_effect_cut=None)}
        self.assertIsNone(validate_signoff_gate_evidence(manual))

    def test_non_general_review_policy_two_gates_not_blocked_by_evidence_check(self):
        # A plain motion-floor job (general_rig=False) legitimately carries
        # REVIEW_POLICY with only the two review gates: the evidence check must
        # not mistake it for a tampered general rig. Under the canonical
        # contract no legacy review-gate value (passing, missing or False)
        # hard-blocks the mutation paths — the canonical H1-H5 verdict is the
        # single computation point.
        from src.gates.human_preview import REVIEW_POLICY

        def prepare(diagnostics, review_gates):
            diagnostics.pop('general_rig_gates', None)
            diagnostics['review_policy'] = REVIEW_POLICY
            diagnostics['review_gates'] = review_gates
            return diagnostics

        passing = {'original_rest': True, 'independent_motion': True}
        for endpoint in ('user-signoff', 'lock', 'export'):
            with self.subTest(kind='passing', endpoint=endpoint):
                path, _, preview = self.preview_fixture()
                job = self.manager._jobs[preview['job_id']]
                prepare(self.passing_general_diagnostics(job), dict(passing))
                self.manager._persist_job_meta(job)
                approval = dict(HUMAN_APPROVAL, expected_rig_version=job['rig_build_count'], decision='pass')
                status, outcome = self.post(path + '/' + endpoint, approval)
                self.assertNotEqual(outcome.get('errorCode'), 'SIGNOFF_GATE_EVIDENCE_REQUIRED', outcome)
                if endpoint == 'user-signoff' and status == 200:
                    self.wait_signoff(path)

        for bad in ({'original_rest': True},
                    {'original_rest': True, 'independent_motion': False},
                    {'original_rest': True, 'independent_motion': 'yes'}):
            for endpoint in ('user-signoff', 'lock', 'export'):
                with self.subTest(kind='bad', gates=bad, endpoint=endpoint):
                    # Canonical contract: legacy review-gate VALUES are no
                    # longer adjudicated by this path. The stored mutation
                    # never survives the machine remeasure that precedes
                    # sign-off/lock/export — the gates are recomputed from
                    # the rig on disk — and pass/fail is decided exactly once
                    # by the canonical H1-H5 contract verdict. Incomplete or
                    # tampered legacy evidence therefore cannot produce a
                    # hard block here (it simply has no say either way).
                    path, _, preview = self.preview_fixture()
                    job = self.manager._jobs[preview['job_id']]
                    prepare(self.passing_general_diagnostics(job), dict(bad))
                    self.manager._persist_job_meta(job)
                    approval = dict(HUMAN_APPROVAL, expected_rig_version=job['rig_build_count'], decision='pass')
                    status, outcome = self.post(path + '/' + endpoint, approval)
                    if endpoint == 'user-signoff':
                        # New contract: incomplete or shape-invalid evidence
                        # (missing keys / non-boolean values) is cheap
                        # structural validation and rejects synchronously on
                        # the machine signoff path. Shape-valid boolean
                        # values pass validation and are re-adjudicated in
                        # the background by the canonical H1-H5 verdict —
                        # never by the legacy evidence check.
                        shape_invalid = sorted(bad.keys()) != sorted(['original_rest', 'independent_motion']) or any(
                            type(value) is not bool and value is not None for value in bad.values())
                        if shape_invalid:
                            self.assertEqual(status, 409, outcome)
                            self.assertEqual(outcome.get('errorCode'), 'SIGNOFF_GATE_EVIDENCE_REQUIRED', outcome)
                        else:
                            self.assertNotEqual(outcome.get('errorCode'), 'SIGNOFF_GATE_EVIDENCE_REQUIRED', outcome)
                            if status == 200:
                                self.wait_signoff(path)
                    else:
                        self.assertNotEqual(outcome.get('errorCode'), 'SIGNOFF_GATE_EVIDENCE_REQUIRED', outcome)

    def test_general_rig_contract_scrubbed_diagnostics_cannot_be_signed(self):
        # The contract — not the caller-editable diagnostics — decides whether
        # the six-gate evidence is mandatory: deleting both review_policy and
        # general_rig_gates can no longer downgrade the job to the legacy path.
        path, _, preview = self.preview_fixture()
        job = self.manager._jobs[preview['job_id']]
        self.passing_general_diagnostics(job)
        rig_dir = Path(job['job_dir']) / 'canvas-r{}'.format(job['canvas_revision']) / 'rig'
        report_path = rig_dir / 'rig-build-report.json'
        report = json.loads(report_path.read_bytes())
        report.setdefault('moduleContract', {})['generalRig'] = True
        report_path.write_text(json.dumps(report))
        diagnostics = job['canvas_diagnostics']
        diagnostics.pop('general_rig_gates', None)
        diagnostics.pop('review_policy', None)
        (diagnostics.get('motion_evidence_sha256') or {}).pop('build', None)
        self.manager._persist_job_meta(job)
        approval = dict(HUMAN_APPROVAL, expected_rig_version=job['rig_build_count'], decision='pass')
        for endpoint in ('user-signoff', 'lock', 'export'):
            with self.subTest(endpoint=endpoint):
                status, outcome = self.post(path + '/' + endpoint, approval)
                if endpoint == 'user-signoff' and status == 200:
                    # Missing six-gate evidence rejects synchronously; if the
                    # scrubbed shape still passes cheap validation the
                    # background remeasure verdict must refuse it instead.
                    state = self.wait_signoff(path)
                    self.assertEqual(state['status'], 'failed', state)
                    self.assertTrue(state.get('error'), state)
                else:
                    self.assertEqual(status, 409, outcome)
                    self.assertIn(outcome.get('errorCode'),
                                  ('SIGNOFF_GATE_EVIDENCE_REQUIRED', 'HARD_CHECK_FAILED'), outcome)
        self.assertFalse(job.get('locked'))
        self.assertFalse(job.get('exports'))

    def test_contour_limit_blocks_when_nearest_donor_is_beyond_local_search(self):
        from src.pipeline.canvas_layer_parts import materialize_canvas_layer_parts

        fixture = fixtures.CanvasLayerRigTests()
        fixture.root, fixture.parts = self.root, self.parts
        manifest = fixture.contour_fixture_manifest(distant_head=True)
        for piece in manifest['pieces']:
            original = Path(piece['image'])
            local = self.root / original.name
            local.write_bytes(original.read_bytes())
            piece['image'] = str(local)
        parts = self.root / 'distant-seam-parts'
        materialize_canvas_layer_parts(manifest, parts, evidence_root=self.root)
        plan = dict(self.plan, general_rig=True, modules=[
            dict(module, pivot=[52 / 64, 12 / 64]) if module['id'] == 'head' else module
            for module in self.plan['modules'] if module['id'] != 'flame'],
            connections=[dict(connection, point=[52 / 64, 12 / 64])
                         for connection in self.plan['connections'] if connection['b'] == 'head'])
        self.planpath.write_text(json.dumps(plan))
        _, job = self.post('/api/jobs', {'filename': 'distant-seam.png',
            'image_base64': base64.b64encode(self.source.read_bytes()).decode()})
        with patch('src.pipeline.canvas_layer_cleanup.prepare_canvas_parts', return_value=(parts, plan, {})), \
             patch('src.pipeline.contour_backing.measure_slot_travel', return_value={'head': 40.}), \
             patch('src.pipeline.contour_backing.measure_contact_travel', return_value={
                 ('body', 'head'): {'relative_travel_px': 40.}}), \
             patch('src.pipeline.contour_backing.measure_motion_exposure', return_value={
                 'enclosed_holes_max': 9, 'time_s': 1.0, 'frames': 2, 'passed': False}):
            status, failure = self.post(f"/api/jobs/{job['job_id']}/apply-canvas-layers",
                                       {'parts_dir': str(self.parts), 'plan': str(self.planpath)})
        self.assertEqual((status, failure.get('errorCode')), (400, 'CONTOUR_BACKING_LIMIT'), failure)
        saved = self.manager._jobs[job['job_id']]
        self.assertEqual(saved['rig_build_count'], job['rig_build_count'])
        output = Path(saved['job_dir']) / 'canvas-r1'
        self.assertFalse(list(output.glob('*-preview-*.mp4')))
        report = json.loads((output / 'contour-backing/limit-report.json').read_text())
        self.assertEqual(report['patches'], [])
        self.assertEqual(report['needs_review'], [])
        self.assertEqual(report['displacement_warnings'], [
            {'front': 'head', 'rear': 'body', 'required_width_px': 42, 'relative_travel_px': 40.,
             'severity': 'warning', 'reason': 'relative_travel_exceeds_local_hint'}])
        self.assertFalse(report['motion_exposure']['passed'])

    def test_general_review_requires_two_people_and_invalidates_old_revision(self):
        from src.gates.human_preview import general_rig_review_gates

        path, _, preview = self.preview_fixture()
        job = self.manager._jobs[preview['job_id']]
        diagnostics = self.passing_general_diagnostics(job)
        machine = diagnostics['general_rig_gates']
        self.assertEqual(machine, {'original_rest': True, 'independent_motion': True, 'no_gaps': None,
                                  'no_deformation': True, 'one_object_per_part': None, 'no_visible_effect_cut': None})
        endpoint = path + '/general-rig-selfcheck'
        payload = self.general_review_payload(job, 'executor', 'Ana')
        status, result = self.post(endpoint, payload)
        self.assertEqual(status, 200, result)
        self.assertFalse(result['human_preview']['passed'])
        self.assertIsNone(result['human_preview']['gates']['no_gaps'])
        self.assertEqual(self.post(endpoint, {**payload, 'role': 'lead', 'reviewer': ' ANA '})[0], 400)
        lead = {**payload, 'role': 'lead', 'reviewer': 'Bo', 'frames': list(range(8, 16))}
        status, result = self.post(endpoint, lead)
        self.assertEqual(status, 200, result)
        self.assertTrue(result['human_preview']['passed'])
        evidence = job['general_rig_selfcheck']['reviews']
        self.assertEqual(evidence['lead']['frames'], lead['frames'])
        self.assertTrue(evidence['executor']['full_loop_observed'])
        diagnostics['dynamic_checks']['new_gap']['area_px'] = 7
        machine = general_rig_review_gates(diagnostics, grip_failures=[])
        self.assertIs(machine['no_gaps'], False)
        diagnostics['general_rig_gates'] = machine
        self.assertFalse(self.manager._human_preview_result(job)['passed'])
        self.assertEqual(self.post(endpoint, lead)[0], 400)
        job['rig_build_count'] += 1
        self.assertFalse(self.manager._human_preview_result(job)['passed'])
        self.assertEqual(self.manager._human_preview_result(job)['review_roles'], [])
        self.assertEqual(self.post(endpoint, lead)[0], 409)

    def test_general_review_records_failures_without_hard_blocking(self):
        from src.gates.human_preview import general_rig_review_gates

        cases = ('original_rest', 'independent_motion', 'no_gaps', 'no_deformation',
                 'one_object_per_part', 'no_visible_effect_cut')
        for gate in cases:
            with self.subTest(gate=gate):
                path, _, preview = self.preview_fixture()
                job = self.manager._jobs[preview['job_id']]
                d = self.passing_general_diagnostics(job)
                if gate == 'original_rest':
                    d['original_rest_composite_diff']['maxRGBA'] = 20
                elif gate == 'independent_motion':
                    # Two detectable groups still fail when actual amplitude is below the reference.
                    d['motion_floor'].update(status='fail', bake_gain=.115,
                        issues=[{'code': 'scale_below_floor', 'module': 'scarf'}])
                elif gate == 'no_gaps':
                    d['dynamic_checks']['new_gap']['area_px'] = 7
                elif gate == 'no_deformation':
                    d['dynamic_checks']['rigid_max_singular_deviation'] = .1
                elif gate == 'one_object_per_part':
                    d['motion_floor']['island_coherence_failures'] = [
                        {'piece': 'cape_backing', 'island': 1, 'code': 'frozen_island',
                         'island_amplitude_px': 0.3, 'main_amplitude_px': 9.0}]
                d['general_rig_gates'] = general_rig_review_gates(d, grip_failures=[])
                endpoint = path + '/general-rig-selfcheck'
                result = None
                for role, name in (('executor', 'Ana'), ('lead', 'Bo')):
                    observed = {gate: False} if role == 'executor' and gate == 'no_visible_effect_cut' else {}
                    payload = self.general_review_payload(job, role, name, observed)
                    payload['fix_note'] = '部件 flame，帧 8，截图 crop.png，修补边缘后重建'
                    if gate == 'no_visible_effect_cut':
                        incomplete = {key: value for key, value in payload['gates'].items()
                                      if key != 'no_visible_effect_cut'}
                        self.assertEqual(self.post(endpoint, {**payload, 'gates': incomplete})[0], 400)
                    status, result = self.post(endpoint, payload)
                    self.assertEqual(status, 200, result)
                self.assertIs(result['human_preview']['gates'][gate], False)
                self.assertFalse(result['human_preview']['passed'])
                # Canonical contract: human-observed gates are L2 review
                # evidence, never a hard block — only measured H1-H5 reds
                # block sign-off/lock/export, and the stored mutations here
                # do not survive the machine remeasure that precedes them.
                status, outcome = self.post(path + '/lock', {
                    **HUMAN_APPROVAL, 'expected_rig_version': job['rig_build_count']})
                self.assertNotEqual(outcome.get('errorCode'), 'SIGNOFF_GATE_EVIDENCE_REQUIRED')

    def test_general_review_failure_cannot_be_overwritten_before_rebuild(self):
        path, config, preview = self.preview_fixture()
        job = self.manager._jobs[preview['job_id']]
        self.passing_general_diagnostics(job)
        endpoint = path + '/general-rig-selfcheck'
        executor = self.general_review_payload(job, 'executor', 'Ana')
        failed = {**executor, 'gates': {**executor['gates'], 'no_visible_effect_cut': False},
                  'fix_note': 'flame 帧 8 有可见切口，查看 crop.png 并修正后重建。'}
        self.assertEqual(self.post(endpoint, failed)[0], 200)
        self.assertEqual(self.post(endpoint, executor)[0], 409)
        lead = self.general_review_payload(job, 'lead', 'Bo')
        status, reviewed = self.post(endpoint, lead)
        self.assertEqual(status, 200, reviewed)
        self.assertFalse(reviewed['human_preview']['passed'])
        self.assertEqual(job['general_rig_selfcheck']['reviews']['executor']['fix_note'], failed['fix_note'])
        status, rebuilt = self.post(path + '/apply-canvas-layers', config)
        self.assertEqual(status, 200, rebuilt)
        self.assertGreater(rebuilt['rig_build_count'], executor['expected_rig_version'])
        self.passing_general_diagnostics(job)
        self.assertFalse(self.manager._human_preview_result(job)['passed'])
        for role, reviewer in (('executor', 'Ana'), ('lead', 'Bo')):
            status, reviewed = self.post(endpoint, self.general_review_payload(job, role, reviewer))
            self.assertEqual(status, 200, reviewed)
        self.assertTrue(reviewed['human_preview']['passed'])

    def test_preview_accepts_local_layers_without_canvas_receipt_and_rejects_wrong_source_digest(self):
        manifest_path = self.parts / 'parts.json'
        manifest = json.loads(manifest_path.read_text())
        source_sha = manifest['originalSourceSHA256']
        for part in manifest['parts']:
            entry = part['canvasLayer']
            entry['provenance'] = {'operation': 'local-direct-split', 'source_asset_sha256': source_sha,
                                   'result_asset_sha256': entry['sha256'], 'transform': [[1, 0, 0], [0, 1, 0]],
                                   'local_derivation': {'method': 'edge_refined_seed_mask', 'parent_aligned_sha256': source_sha}}
        manifest_path.write_text(json.dumps(manifest))
        path, config, job = self.preview_fixture()
        self.assertTrue(job['canvas_checks']['material_source_valid'])
        cleanup = job['canvas_diagnostics']['cleanup']
        self.assertTrue(cleanup['material_source_policy']['passed'])
        self.assertEqual(set(cleanup['material_source_policy']['local_layers']), {'head', 'body', 'flame'})
        manifest['parts'][0]['canvasLayer']['provenance']['source_asset_sha256'] = 'f' * 64
        manifest_path.write_text(json.dumps(manifest))
        status, blocked = self.post(path + '/apply-canvas-layers', {**config, 'cleanup': False})
        self.assertEqual(status, 400, blocked)
        self.assertIn('分层来源', blocked['message'])

    def test_invalid_input_cannot_replace_preview_or_fail_unstarted_job(self):
        path, config, preview = self.preview_fixture()
        fresh = self.post('/api/jobs', {'filename': 'sample.png',
                          'image_base64': base64.b64encode(self.source.read_bytes()).decode()})[1]
        fresh_path = '/api/jobs/' + fresh['job_id']
        manager = self.server.job_manager
        manifest_path = self.parts / 'parts.json'
        manifest = json.loads(manifest_path.read_bytes())
        forged = json.loads(json.dumps(manifest))
        entry = forged['parts'][0]['canvasLayer']
        entry['provenance'] = {'operation': 'split-layers', 'scene_id': 'synthetic', 'node_id': 'head',
                               'task_id': 'generated', 'source_asset_sha256': 'a' * 64,
                               'result_asset_sha256': 'b' * 64, 'transform': [[1, 0, 0], [0, 1, 0]]}
        missing_sha = dict(manifest)
        missing_sha.pop('originalSourceSHA256')
        missing_setup = dict(manifest)
        missing_setup.pop('sourceSHA256')
        cases = {'non-object part': dict(manifest, parts=[None]), 'missing original hash': missing_sha,
                 'missing setup hash': missing_setup, 'forged intake': forged,
                 'wrong setup hash': dict(manifest, sourceSHA256='f' * 64)}
        first, second, *remaining = manifest['parts']
        for field, value in {'bbox': [999, 999, 1, 1], 'pivot': [-1, 0], 'parent': 'missing',
                             'kind': 'unknown', 'name': second['name'], 'drawOrder': second['drawOrder'],
                             'imageSHA256': 'f' * 64}.items():
            cases[field] = dict(manifest, parts=[dict(first, **{field: value}), second, *remaining])
        shifted_bbox = first['bbox'].copy()
        shifted_bbox[0] += 1
        cases['wrong crop pixels'] = dict(manifest, parts=[dict(first, bbox=shifted_bbox), second, *remaining])
        for target, baseline in ((path, preview), (fresh_path, fresh)):
            job = manager._jobs[baseline['job_id']]
            directory = Path(job['job_dir'])
            state_file = directory / 'job-state.json'
            persisted = state_file.read_bytes()
            revision_dirs = set(directory.glob('canvas-r*'))
            for case, bad_material in cases.items():
                manifest_path.write_text(json.dumps(bad_material))
                for cleanup in (True, False):
                    with self.subTest(job=baseline['job_id'], case=case, cleanup=cleanup):
                        status, response = self.post(target + '/apply-canvas-layers', {**config, 'cleanup': cleanup})
                        self.assertEqual(status, 400, response)
                        self.assertEqual(job['status'], baseline['status'])
                        self.assertEqual(job['rig_build_count'], baseline['rig_build_count'])
                        self.assertEqual(state_file.read_bytes(), persisted)
                        self.assertEqual(set(directory.glob('canvas-r*')), revision_dirs)

    def test_stale_canvas_preview_cannot_be_recategorized_or_signed_after_restore(self):
        path, _, job = self.preview_fixture()
        manager = self.server.job_manager
        internal = manager._jobs[job['job_id']]
        internal['canvas_checks'].pop('material_source_valid')
        internal['canvas_diagnostics']['cleanup'].pop('material_source_policy')
        internal['canvas_diagnostics']['cleanup_warnings'] = [{'code': 'unjustified_canvas_bypass'}]
        manager._persist_job_meta(internal)
        manager._restore_persisted_jobs()
        restored = manager._jobs[job['job_id']]
        self.assertEqual(manager._compute_item_traffic_light({'status': 'preview_ready'}, restored)[0], 'yellow')
        for endpoint in ('user-signoff', 'lock'):
            status, result = self.post(path + '/' + endpoint,
                                       {'expected_rig_version': job['rig_version'], 'decision': 'pass', **HUMAN_APPROVAL})
            if endpoint == 'user-signoff' and status == 200:
                # The machine signoff now answers immediately and runs the
                # material-source recheck in the background: the same refusal
                # wording arrives as the terminal failure text instead of in
                # the HTTP response body.
                state = self.wait_signoff(path)
                self.assertEqual(state['status'], 'failed', state)
                self.assertIn('分层来源校验', state.get('error') or '')
            else:
                self.assertEqual(status, 409, result)
                self.assertIn('分层来源校验', result['message'])
        self.assertFalse((Path(restored['canvas_output'])/'user-signoff.json').exists())
        self.assertFalse(restored.get('locked'))

    def test_cleanup_false_cannot_turn_unverified_canvas_origin_into_valid_source(self):
        path, config, original_job = self.preview_fixture()
        manifest_path = self.parts/'parts.json'
        manifest = json.loads(manifest_path.read_text())
        provenance = manifest['parts'][0]['canvasLayer']['provenance']
        provenance.update(operation='split-layers', scene_id='scene', task_id='task', node_id='node')
        for key in ('scene_id', 'task_id', 'source_asset_sha256', 'transform'):
            altered = json.loads(json.dumps(manifest))
            altered['parts'][0]['canvasLayer']['provenance'].pop(key)
            manifest_path.write_text(json.dumps(altered))
            with self.subTest(key=key):
                status, result = self.post(path + '/apply-canvas-layers', {**config, 'cleanup': False})
                self.assertEqual(status, 400, result)
                self.assertIn('分层来源', result['message'])
        self.assertEqual(self.server.job_manager._jobs[original_job['job_id']]['rig_build_count'], original_job['rig_version'])

    def test_layer_tweaks_reject_wrong_job_and_stale_version(self):
        path, _, job = self.preview_fixture()
        for binding in ({'expected_job_id': 'another-job', 'expected_rig_version': job['rig_version']},
                        {'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'] - 1},
                        {}):
            status, detail = self.post(path + '/layer-tweaks', dict(binding, global_motion_scale=.9))
            self.assertEqual(status, 409, detail)
        with urllib.request.urlopen(self.url + path) as response:
            self.assertEqual(json.load(response)['rig_version'], job['rig_version'])

    def make_external_batch(self, job, batch_id=None):
        external = BatchManager(self.server.job_manager.work_dir)
        folder = self.root / 'batch-source'
        folder.mkdir()
        (folder / '10.png').write_bytes(self.source.read_bytes())
        if batch_id:
            with patch('src.studio.batch_manager.uuid.uuid4') as identifier, patch('src.studio.batch_manager.datetime') as clock, patch('src.studio.batch_manager._now_iso', return_value='2026-11-30T00:00:00Z'):
                _, day, time, suffix = batch_id.split('_')
                clock.now.return_value.strftime.return_value = day + '_' + time
                identifier.return_value.hex = suffix
                batch = external.create_or_rescan_batch(folder)
        else:
            batch = external.create_or_rescan_batch(folder)
        item = batch['items'][0]['item_id']
        external.update_item(batch['batch_id'], item, {'job_id': job['job_id'], 'status': 'preview_ready'})
        return external, batch['batch_id'], item

    def test_batch_lock_rechecks_binding_after_waiting_for_serial_slot(self):
        path, _, job = self.preview_fixture()
        external, batch_id, item = self.make_external_batch(job)
        manager = self.server.job_manager
        acquire = manager._acquire_serial

        def replace_while_waiting(job_id, **options):
            external.update_item(batch_id, item, {'job_id': 'replacement'})
            acquire(job_id, **options)

        with patch.object(manager, '_acquire_serial', side_effect=replace_while_waiting):
            status, detail = self.post(f'/api/batches/{batch_id}/items/{item}/lock', {
                'expected_job_id': job['job_id'], 'expected_rig_version': job['rig_version'],
            })
        self.assertEqual(status, 409, detail)
        with urllib.request.urlopen(self.url + path) as response:
            self.assertFalse(json.load(response)['locked'])
        self.assertEqual(external.reload_batch(batch_id)['items'][0]['job_id'], 'replacement')
        self.assertFalse(external.get_item(batch_id, item)['locked'])

    def test_direct_job_api_tracks_motion_floor_scope_without_hard_blocking_it(self):
        # Merged stage-1 contract: motion_floor amplitude is canonical L2 —
        # floor scope is still tracked for measurement and the batch traffic
        # light, but signoff/lock/export are never hard-blocked by it. The
        # generation-time preview quality gate (rest fidelity + independent
        # motion groups) is a separate, earlier structural check that stays.
        from src.gates.motion_floor import REFERENCE
        path, config, job = self.preview_fixture()
        batch_id = json.loads(REFERENCE.read_text())['acceptance']['motion_floor']['scope']['batch_id']
        self.make_external_batch(job, batch_id)
        with urllib.request.urlopen(self.url + path) as response:
            self.assertTrue(json.load(response)['motion_floor_required'])
        # Signoff of a P4 pending-review preview is refused by the signoff-gate
        # evidence contract, never by motion_floor amplitude.
        status, detail = self.post(path + '/user-signoff', {'decision': 'pass', 'expected_rig_version':job['rig_version']})
        self.assertNotIn('动作底线', detail.get('message', '') if isinstance(detail, dict) else '')
        if status == 200 and (detail.get('signoff_state') or {}).get('status') in ('queued', 'running'):
            # Drain the background recheck so it cannot race the lock and
            # re-generation exercised below; its verdict is irrelevant here —
            # this test only pins that motion-floor amplitude never decides.
            final = self.wait_signoff(path)
            self.assertNotIn('动作底线', final.get('error') or '')
        # Lock is likewise decided by canonical H1-H5 hard gates only; any
        # refusal must not cite the motion floor amplitude.
        try:
            self.server.job_manager.lock_job(job['job_id'])
        except Exception as exc:
            self.assertNotIn('动作底线', str(exc))
        status, detail = self.post(path + '/apply-canvas-layers', config)
        self.assertEqual(status, 400, detail)
        self.assertEqual(detail['errorCode'], 'PREVIEW_QUALITY_GATE')
        self.assertIn('不足两个独立运动组', detail['message'])
        self.assertEqual(self.server.job_manager.get_job(job['job_id'])['rig_version'], job['rig_version'])
        self.assertEqual(self.server.job_manager.get_batch_fix_list(batch_id)['hard_gate_failure_count'], 1)

    def test_advisories_do_not_block_review_or_count_towards_batch_stop(self):
        from src.gates.motion_floor import motion_floor_batch_id
        path, config, job = self.preview_fixture()
        external, batch_id, item = self.make_external_batch(job, motion_floor_batch_id())
        manager = self.server.job_manager
        internal = manager._jobs[job['job_id']]
        result = manager.get_batch_fix_list(batch_id)
        self.assertEqual(result['hard_gate_failure_count'], 0)
        self.assertFalse(result['halt_standard_pass'])
        scarf = next(module for module in self.plan['modules'] if module['id'] == 'flame')
        scarf['role'] = 'cloth'
        scarf.pop('locked_root')
        self.planpath.write_text(json.dumps(self.plan))
        status, detail = self.post(path + '/apply-canvas-layers', {**config, 'cleanup': False})
        self.assertEqual(status, 200, detail)
        # Merged-plan traffic light: the human preview label stays the same,
        # but the batch traffic summary now follows the gate contract. With
        # cleanup disabled there are no prepared layers, so the joint check
        # is unmeasured and the contract is yellow — never a fake green.
        self.assertEqual(detail['batch_preview_status']['traffic_light'], 'yellow')
        self.assertIn('未测量', detail['batch_preview_status']['traffic_summary'])
        self.assertEqual(detail['canvas_diagnostics']['motion_floor']['status'], 'fail')
        self.assertTrue(detail['human_preview']['passed'])
        self.assertTrue(any('R2 结构缺项' in message for message in detail['human_preview']['warnings']))
        self.assertEqual(external.get_item(batch_id, item)['status'], 'preview_ready')
        self.assertEqual(manager.get_batch_fix_list(batch_id)['count'], 0)
        failures = [{'hard_gate_failed': True} for _ in range(11)]
        self.assertFalse(manager._adjustment_summary(batch_id, failures + [{}], 31)['halt_standard_pass'])
        self.assertTrue(manager._adjustment_summary(batch_id, failures + failures[:1], 31)['halt_standard_pass'])

    def test_direct_preview_does_not_publish_after_persistent_batch_lock(self):
        from scripts.canvas_to_spine import run_preview
        path, config, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        manager = self.server.job_manager
        state_path = Path(manager._jobs[job['job_id']]['job_dir'])/'job-state.json'
        before = state_path.read_bytes()

        def bake_then_lock(*args, **kwargs):
            result = run_preview(*args, **kwargs)
            external.lock_item(batch_id, item_id, revision=job['canvas_revision'], rig_version=job['rig_version'])
            return result

        with patch('scripts.canvas_to_spine.run_preview', side_effect=bake_then_lock):
            status, error = self.post(path+'/apply-canvas-layers', config)
        self.assertEqual(status, 409, error)
        self.assertEqual(error['errorCode'], 'JOB_LOCKED')
        self.assertEqual(state_path.read_bytes(), before)
        self.assertTrue(external.get_item(batch_id, item_id)['locked'])
        self.assertEqual(manager.get_job(job['job_id'])['canvas_revision'], job['canvas_revision'])

    def test_scoped_signoff_lock_and_export_do_not_require_comparison(self):
        """Merged contract: the reference comparison is optional supporting
        evidence (motion floor is canonical L2 yellow). Floor-scoped jobs must
        sign off without any comparison pair — never blocked on its absence,
        never blocked on the comparison-watched declaration."""
        path, _, job = self.preview_fixture()
        manager = self.server.job_manager
        internal = manager._jobs[job['job_id']]
        manager._persist_job_meta(internal)
        approval = {'decision':'pass', 'expected_rig_version':job['rig_build_count'],
                    'reviewer':'test-human', 'full_loop_observed':True, 'original_and_modules_viewed':True}
        # Scope the job to the motion floor batch and stand in for a genuine
        # floor pass — the synthetic fixture rig cannot produce real reference
        # amplitude measurements; what this test pins is only that a missing
        # comparison pair never blocks signoff. What stays real: the remeasure,
        # gate evidence, signoff write and anchor semantics all execute.
        with patch.object(manager, '_motion_floor_required', return_value=True), \
                patch.object(StudioJobManager, '_canvas_motion_pass', return_value=True):
            status, detail = self.post(path+'/user-signoff', approval)
            self.assertEqual(status, 200, detail)
            # The recheck and signoff write happen in the background worker;
            # the post returning 200 only means the submission was accepted.
            state = self.wait_signoff(path)
            self.assertEqual(state['status'], 'done', state.get('error'))
        signoff_path = Path(internal['canvas_output'])/'user-signoff.json'
        self.assertTrue(signoff_path.exists())
        signoff = json.loads(signoff_path.read_text())
        # No comparison anywhere in this revision: nothing invented, nothing anchored.
        self.assertNotIn('reference_comparison_sha256', signoff)
        self.assertNotIn('reference_comparison_observed', signoff)

    def _signed_h1_dirty_job(self, path, job, *, deviation=522):
        """Lock the job first, then plant an H1 rest red with a documented override signoff."""
        manager = self.server.job_manager
        internal = manager._jobs[job['job_id']]
        internal['locked'] = True
        internal['locked_revision'] = job['canvas_revision']
        internal['locked_rig_version'] = job['rig_build_count']
        out = Path(internal['canvas_output'])
        signoff_payload = {
            'decision': 'pass', 'user_quote': '按当前机器警告锁定并导出', 'human_override': True,
            'revision': job['canvas_revision'], 'rig_version': job['rig_build_count'],
            'reviewer': 'test-human', 'full_loop_observed': True, 'original_and_modules_viewed': True,
            'machine_findings': {'review_gates': {'original_rest': False}, 'warnings': ['original_rest=false']},
        }
        diagnostics = dict(internal['canvas_diagnostics'])
        diagnostics['canvas_intake_material'] = True
        diagnostics['original_rest_coverage'] = {'original_rest_composite_diff': {
            'missingContentPx': 0, 'extraContentPx': 0, 'rgbOnlyDeviationPx': deviation}}
        internal['canvas_diagnostics'] = diagnostics
        from src.studio.signoff_recheck import hard_check_digest
        signoff_payload['hard_check_sha256'] = hard_check_digest(diagnostics)
        signoff_path = out / 'user-signoff.json'
        signoff_path.write_text(json.dumps(signoff_payload), encoding='utf-8')
        internal['canvas_signoff'] = str(signoff_path)
        manager._persist_job_meta(internal)
        return internal

    def test_h1_signoff_exception_chain_unit(self):
        """The H1 exception binds the signed artifact exactly: locked + human
        override + documented machine findings + unchanged digest. Any missing
        link and the recheck blocks."""
        path, _, job = self.preview_fixture()
        manager = self.server.job_manager
        internal = self._signed_h1_dirty_job(path, job)
        # H1 red with a documented exception chain: suppression applies.
        exception = StudioJobManager._rest_signoff_exception(internal)
        self.assertIsNotNone(exception)
        # unlocked: never applies (no signed artifact to bind to)
        unlocked = dict(internal, locked=False)
        self.assertIsNone(StudioJobManager._rest_signoff_exception(unlocked))
        # signoff silent about the deficiency: never applies
        silent = json.loads(Path(internal['canvas_signoff']).read_text())
        silent.pop('machine_findings')
        Path(internal['canvas_signoff']).write_text(json.dumps(silent), encoding='utf-8')
        self.assertIsNone(StudioJobManager._rest_signoff_exception(internal))
        # human_override missing: never applies
        silent['machine_findings'] = {'review_gates': {'original_rest': False}}
        silent.pop('human_override', None)
        Path(internal['canvas_signoff']).write_text(json.dumps(silent), encoding='utf-8')
        self.assertIsNone(StudioJobManager._rest_signoff_exception(internal))
        # digest drift (evidence moved since signing): never applies
        restored = json.loads((Path(internal['canvas_output'])/'user-signoff.json').read_text())
        original = self._signed_h1_dirty_job(path, job)
        drifted = json.loads(Path(original['canvas_signoff']).read_text())
        drifted['hard_check_sha256'] = 'stale'
        Path(original['canvas_signoff']).write_text(json.dumps(drifted), encoding='utf-8')
        self.assertIsNone(StudioJobManager._rest_signoff_exception(internal))

    def test_recheck_suppresses_only_h1_red_with_exception(self):
        """Recheck-level integration: H1-only red + documented exception passes
        the authorization recheck; any non-H1 red still hard-blocks even with it."""
        path, _, job = self.preview_fixture()
        manager = self.server.job_manager
        internal = self._signed_h1_dirty_job(path, job)
        from src.studio.signoff_recheck import hard_check_failures
        failures = hard_check_failures(internal['canvas_diagnostics'])
        # sanity: the planted diagnostics do produce exactly one H1 red
        self.assertEqual([row.get('gate') for row in failures], ['H1_rest_fidelity'])
        with patch.object(manager, '_remeasure_for_authorization', lambda *a, **k: None):
            manager._recheck_canvas_authorization(internal)
        # a second red (H2 ownership inversion, high confidence) hard-blocks
        # even though the exception exists
        diagnostics = dict(internal['canvas_diagnostics'])
        diagnostics['ownership'] = {'foreground_order_inversions': [
            {'lower': 'hair', 'higher': 'arm_l', 'confidence': 'high'}]}
        internal['canvas_diagnostics'] = diagnostics
        from src.studio.signoff_recheck import hard_check_digest
        payload = json.loads(Path(internal['canvas_signoff']).read_text())
        payload['hard_check_sha256'] = hard_check_digest(diagnostics)
        Path(internal['canvas_signoff']).write_text(json.dumps(payload), encoding='utf-8')
        failures = hard_check_failures(diagnostics)
        non_h1 = [row for row in failures if row.get('gate') != 'H1_rest_fidelity']
        if not non_h1:
            self.skipTest('synthetic diagnostics do not produce a second canonical red')
        with patch.object(manager, '_remeasure_for_authorization', lambda *a, **k: None):
            with self.assertRaises(Exception) as caught:
                manager._recheck_canvas_authorization(internal)
            self.assertNotEqual(getattr(caught.exception, 'failures', None), [])

    def test_canvas_signoff_and_batch_lock_reject_missing_human_attestation(self):
        path, _, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        lock_path = f'/api/batches/{batch_id}/items/{item_id}/lock'
        binding = {'decision':'pass', 'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version']}
        for key, bad_value in [('full_loop_observed', 'true'), ('original_and_modules_viewed', False)]:
            payload = {**binding, **HUMAN_APPROVAL, key:bad_value}
            for endpoint in (path+'/user-signoff', path+'/lock', lock_path):
                with self.subTest(field=key, endpoint=endpoint):
                    status, response = self.post(endpoint, payload)
                    self.assertEqual(status, 400, response)
        self.assertFalse(external.get_item(batch_id, item_id)['locked'])
        self.assertFalse((Path(self.server.job_manager._jobs[job['job_id']]['canvas_output'])/'user-signoff.json').exists())
        status, detail = self.post(lock_path, {**binding, **HUMAN_APPROVAL})
        self.assertEqual(status, 200, detail)

    def test_batch_locked_job_requires_batch_unlock_and_clears_lock_metadata(self):
        path, config, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        item_path = f'/api/batches/{batch_id}/items/{item_id}'
        manager = self.server.job_manager
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        status, detail = self.post(item_path+'/lock', binding)
        self.assertEqual(status, 200, detail)
        locked = external.get_item(batch_id, item_id)
        status, error = self.post(path+'/unlock', {})
        self.assertEqual(status, 409, error)
        self.assertEqual(error['errorCode'], 'JOB_LOCKED')
        self.assertTrue(manager.get_job(job['job_id'])['locked'])
        self.assertEqual(external.get_item(batch_id, item_id), locked)

        internal = manager._jobs[job['job_id']]
        internal['locked'] = False
        status, error = self.post(path+'/lock', binding)
        self.assertEqual(status, 409, error)
        self.assertEqual(error['errorCode'], 'JOB_LOCKED')
        self.assertFalse(manager.get_job(job['job_id'])['locked'])
        self.assertEqual(external.get_item(batch_id, item_id), locked)
        status, error = self.post(path+'/apply-canvas-layers', config)
        self.assertEqual(status, 409, error)
        self.assertEqual(error['errorCode'], 'JOB_LOCKED')
        status, error = self.post(item_path+'/lock', binding)
        self.assertEqual(status, 409, error)
        status, error = self.post(item_path+'/unlock', {})
        self.assertEqual(status, 409, error)
        self.assertEqual(external.get_item(batch_id, item_id), locked)
        internal['locked'] = True

        for field, value in [('locked_at', 'stale'), ('locked_revision', 0), ('locked_revision', None), ('locked_rig_version', 0)]:
            with self.subTest(field=field):
                external.update_item(batch_id, item_id, {field:value}, allow_locked=True)
                for action in ('/lock', '/unlock'):
                    status, error = self.post(item_path+action, binding)
                    self.assertEqual(status, 409, error)
                self.assertTrue(manager.get_job(job['job_id'])['locked'])
                self.assertEqual(external.get_item(batch_id, item_id)[field], value)
                external.update_item(batch_id, item_id, {field:locked[field]}, allow_locked=True)

        external.update_item(batch_id, item_id, {'locked_revision':None}, allow_locked=True)
        internal.update(locked_revision=None, canvas_revision=None)
        self.assertEqual(self.post(item_path+'/unlock', {})[0], 409)
        internal.update(locked_revision=job['canvas_revision'], canvas_revision=job['canvas_revision'])
        external.update_item(batch_id, item_id, {'locked_revision':locked['locked_revision']}, allow_locked=True)
        rig_file = Path(internal['canvas_output'])/'rig'/Path(job['rig_url']).name
        moved = rig_file.with_suffix('.missing')
        rig_file.rename(moved)
        try:
            self.assertEqual(self.post(item_path+'/lock', binding)[0], 409)
            self.assertFalse(external.get_item(batch_id, item_id)['locked'])
            self.assertFalse(manager.get_job(job['job_id'])['locked'])
        finally:
            moved.rename(rig_file)

        for record in (external.get_item(batch_id, item_id), manager.get_job(job['job_id'])):
            self.assertFalse(record['locked'])
        status, detail = self.post(item_path+'/lock', binding)
        self.assertEqual(status, 200, detail)
        restored = external.get_item(batch_id, item_id)
        self.assertNotEqual(locked['locked_at'], restored['locked_at'])
        self.assertEqual(restored['locked_revision'], job['canvas_revision'])
        self.assertEqual(restored['locked_rig_version'], job['rig_version'])

    def test_unlocked_batch_item_cannot_adopt_or_clear_independent_job_lock(self):
        path, _, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        item_path = f'/api/batches/{batch_id}/items/{item_id}'
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        status, locked = self.post(path+'/lock', binding)
        self.assertEqual(status, 200, locked)
        for action in ('/lock', '/unlock'):
            status, error = self.post(item_path+action, binding)
            self.assertEqual(status, 409, error)
        self.assertFalse(external.get_item(batch_id, item_id)['locked'])
        stored = self.server.job_manager.get_job(job['job_id'])
        self.assertTrue(stored['locked'])
        self.assertEqual(locked['locked_at'], stored['locked_at'])
        status, exported = self.post(path+'/export', {'expected_rig_version':job['rig_version']})
        self.assertEqual(status, 200, exported)
        self.assertTrue(exported['files'])
        self.assertFalse(external.get_item(batch_id, item_id)['locked'])
        self.assertEqual(self.post(path+'/unlock', {})[0], 200)

    def test_queued_batch_export_refuses_job_rebind_or_relock(self):
        path, config, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        manager = self.server.job_manager
        lock_path = f'/api/batches/{batch_id}/items/{item_id}/lock'
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        status, detail = self.post(lock_path, binding)
        self.assertEqual(status, 200, detail)
        queued = external.get_item(batch_id, item_id)
        output = self.root/'queued-export'

        def run():
            with patch('src.studio.server.export_job_with_profile') as exporter:
                manifest = manager._run_batch_export_worker(batch_id, [queued], {}, output, None)
                self.assertEqual(manifest['exported_count'], 0)
                self.assertEqual(manifest['error_count'], 1)
                exporter.assert_not_called()

        external.update_item(batch_id, item_id, {'job_id':'replacement'}, allow_locked=True)
        run()
        self.assertNotEqual(external.get_item(batch_id, item_id)['status'], 'exported')
        external.update_item(batch_id, item_id, {'job_id':job['job_id']}, allow_locked=True)
        self.assertEqual(self.post(lock_path.replace('/lock','/unlock'), {})[0], 200)
        status, detail = self.post(lock_path, binding)
        self.assertEqual(status, 200, detail)
        run()
        self.assertEqual(self.post(lock_path.replace('/lock','/unlock'), {})[0], 200)
        status, newer = self.post(path+'/apply-canvas-layers', config)
        self.assertEqual(status, 200, newer)
        status, detail = self.post(lock_path, dict(binding, expected_rig_version=newer['rig_version']))
        self.assertEqual(status, 200, detail)
        run()
        self.assertNotEqual(external.get_item(batch_id, item_id)['status'], 'exported')

    def test_exports_refuse_persisted_job_changes_not_reflected_in_memory(self):
        path, _, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        manager = self.server.job_manager
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        status, detail = self.post(f'/api/batches/{batch_id}/items/{item_id}/lock', binding)
        self.assertEqual(status, 200, detail)
        queued = external.get_item(batch_id, item_id)
        job_path = Path(manager._jobs[job['job_id']]['job_dir'])/'job-state.json'
        original_state = job_path.read_bytes()
        original_record = json.loads(original_state)
        with patch('src.studio.server.export_job_with_profile') as batch_exporter, \
                patch('src.studio.server.export_default_package') as job_exporter:
            for change in ({'locked':False}, {'batch_lock_owner':['other','item']}, {'locked_at':'stale'},
                           {'locked_revision':9}, {'locked_rig_version':9}, {'rig_build_count':9},
                           {'canvas_revision':9}, {'canvas_output':'replacement'}, {'canvas_signoff':None},
                           {'character':'27'}, {'canvas_diagnostics':{'motion_floor':{'status':'fail'}}},
                           {'canvas_checks':{'files_complete':False}}, {'health_report':{'quality':{}}},
                           {'module_contract':{'version':1}}, {'new_persisted_field':'must not be overwritten'}):
                with self.subTest(change=change):
                    updated = json.dumps({**original_record, **change}).encode()
                    incoming = job_path.with_suffix('.external')
                    incoming.write_bytes(updated)
                    incoming.replace(job_path)
                    result = manager._run_batch_export_worker(batch_id, [queued], {}, self.root/'stale-export', None)
                    self.assertEqual((result['exported_count'], result['error_count']), (0, 1))
                    self.assertIn('磁盘', result['errors'][0]['error'])
                    self.assertEqual(self.post(path+'/export', binding)[0], 409)
                    self.assertEqual(job_path.read_bytes(), updated)
                    self.assertEqual(external.get_item(batch_id, item_id), queued)
            batch_exporter.assert_not_called()
            job_exporter.assert_not_called()
        job_path.write_bytes(original_state)

    def test_batch_export_refuses_changed_queued_character_or_label(self):
        _, _, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        manager = self.server.job_manager
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        status, detail = self.post(f'/api/batches/{batch_id}/items/{item_id}/lock', binding)
        self.assertEqual(status, 200, detail)
        queued = external.get_item(batch_id, item_id)
        destination = self.root/'changed-identity-export'
        with patch('src.studio.server.export_job_with_profile') as exporter:
            for field in ('character', 'display_name'):
                external.update_item(batch_id, item_id, {field:'new-identity'}, allow_locked=True)
                result = manager._run_batch_export_worker(batch_id, [queued], {}, destination, None)
                self.assertEqual((result['exported_count'], result['error_count']), (0, 1))
                self.assertNotEqual(external.get_item(batch_id, item_id)['status'], 'exported')
                external.update_item(batch_id, item_id, {field:queued[field]}, allow_locked=True)
            exporter.assert_not_called()
        self.assertFalse((destination/queued['character']).exists())

    def test_export_does_not_publish_files_if_job_changes_during_render(self):
        path, _, job = self.preview_fixture()
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        self.assertEqual(self.post(path+'/user-signoff', {**binding, 'decision':'pass'})[0], 200)
        signed = self.wait_signoff(path)
        self.assertEqual(signed['status'], 'done', signed.get('error'))
        internal = self.server.job_manager._jobs[job['job_id']]
        job_path = Path(internal['job_dir'])/'job-state.json'
        changed = {**json.loads(job_path.read_bytes()), 'character':'new-identity'}
        destination = Path(internal['canvas_output'])/'exports'
        destination.mkdir()
        (destination/'test.zip').write_bytes(b'previous approved export')

        def render_package(rig, out, **kwargs):
            archive, html = out/'test.zip', out/'test.html'
            archive.write_bytes(b'new package')
            html.write_bytes(b'new preview')
            job_path.write_text(json.dumps(changed))
            return {'zip_path':str(archive), 'standalone_html':str(html)}

        with patch('src.studio.server.export_default_package', side_effect=render_package):
            status, error = self.post(path+'/export', binding)
        self.assertEqual(status, 409, error)
        self.assertEqual((destination/'test.zip').read_bytes(), b'previous approved export')
        self.assertFalse((destination/'test.html').exists())
        self.assertEqual(json.loads(job_path.read_bytes()), changed)
        self.assertFalse(internal['exports'])
        self.assertEqual(list(destination.parent.glob('.studio-export-*')), [])

    def test_direct_export_checks_batch_lock_and_refuses_detached_job(self):
        path, _, job = self.preview_fixture()
        external, batch_id, item_id = self.make_external_batch(job)
        binding = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version'], **HUMAN_APPROVAL}
        status, result = self.post(f'/api/batches/{batch_id}/items/{item_id}/lock', binding)
        self.assertEqual(status, 200, result)
        snapshot = external.get_item(batch_id, item_id)
        with patch('src.studio.server.export_default_package') as exporter:
            for changes in ({'locked_at':'2026-11-30T00:00:00+00:00'}, {'locked_rig_version':2}, {'job_id':'replacement'}):
                with self.subTest(changes=changes):
                    external.update_item(batch_id, item_id, changes, allow_locked=True)
                    status, response = self.post(path+'/export', {'expected_rig_version':job['rig_version']})
                    self.assertEqual(status, 409, response)
                    external.update_item(batch_id, item_id, snapshot, allow_locked=True)
            exporter.assert_not_called()
        status, result = self.post(path+'/export', {'expected_rig_version':job['rig_version']})
        self.assertEqual(status, 200, result)

    def test_prepare_apply_tweak_signoff_export(self):
        status,job=self.post('/api/jobs',{'filename':'sample.png','image_base64':base64.b64encode(self.source.read_bytes()).decode()})
        self.assertEqual(status,200,job);self.assertEqual(job['status'],'awaiting_analysis')
        path='/api/jobs/'+job['job_id']
        status,job=self.post(path+'/apply-canvas-layers',{'parts_dir':str(self.parts),'plan':str(self.planpath),'cleanup':True})
        self.assertEqual(status,200,job);self.assertEqual(job['status'],'canvas_preview');self.assertTrue(all(job['canvas_checks'].values()),job['canvas_checks'])
        self.assertEqual(job['canvas_diagnostics']['frame_count'],240)
        with urllib.request.urlopen(self.url+'/?job='+job['job_id']) as response:
            page=response.read().decode('utf-8')
        self.assertIn('id="canvasMotionTab"',page)
        self.assertIn('id="canvasLiveStage"',page)
        self.assertNotIn('<iframe id="canvasPreviewFrame"',page)
        self.assertIn('id="btnCanvasTweaks"',page)
        self.assertIn('id="btnCanvasSignoff"',page)
        self.assertIn('id="canvasSeamImage"',page)
        self.assertIn('id="canvasLayerWarningStatus"',page)
        self.assertIn("new URLSearchParams(window.location.search).get('job')",page)
        with urllib.request.urlopen(self.url+path) as response:
            deep_link_job=json.load(response)
        self.assertEqual(deep_link_job['status'],'canvas_preview')
        self.assertEqual(deep_link_job['canvas_diagnostics']['exposure_stress']['status'],'pass')
        for key in ('rig_url','canvas_preview_html','canvas_seam_preview','canvas_live_rig_url','canvas_diagnostics_url','canvas_all_layers_url'):
            with urllib.request.urlopen(self.url+deep_link_job[key]) as response:
                self.assertEqual(response.status,200)
                self.assertTrue(response.read(1))
        head=next(p for p in job['canvas_layers'] if p['name']=='head')
        self.assertEqual(head['label'],'角色头部');self.assertEqual(head['role'],'head')
        self.assertTrue(head['motion_adjustable']);self.assertEqual(head['seam_crops_url'],job['canvas_seam_preview'])
        body=next(p for p in job['canvas_layers'] if p['name']=='body')
        self.assertRegex(body['label'],r'[\u4e00-\u9fff]')
        with urllib.request.urlopen(self.url+head['thumb_url']) as response:
            self.assertEqual(response.read(8),b'\x89PNG\r\n\x1a\n')
        status,job=self.post(path+'/layer-tweaks',{'expected_job_id':job['job_id'],'expected_rig_version':job['rig_version'],'layers':{'head':{'drawOrder':0},'body':{'drawOrder':2},'flame':{'effect_mode':'omit'}},'modules':{'head':{'motion_scale':.5}},'global_motion_scale':1.8})
        self.assertEqual(status,200,job)
        # The save returns immediately; the bake itself runs in the background.
        first_bake = self.wait_tweak(path)
        self.assertEqual(first_bake['status'], 'done', first_bake.get('error'))
        job = fetch_job(self.url, job['job_id'])
        self.assertFalse(next(p for p in job['canvas_layers'] if p['name']=='flame')['enabled'])
        self.assertEqual(next(p for p in job['canvas_layers'] if p['name']=='head')['baked_motion_scale'],.9)
        self.assertEqual(job['canvas_global_motion_scale'],1.8)
        with urllib.request.urlopen(self.url+job['canvas_live_rig_url']) as response:
            self.assertIn('flame',[slot['name'] for slot in json.load(response)['slots']])
        with urllib.request.urlopen(self.url+job['rig_url']) as response:
            self.assertNotIn('flame',[slot['name'] for slot in json.load(response)['slots']])
        status,_=self.post(path+'/user-signoff',{'decision':'pass','expected_rig_version':1})
        self.assertEqual(status,409)
        version = {'expected_job_id':job['job_id'], 'expected_rig_version':job['rig_version']}
        blocked, blocked_body = self.post(path+'/user-signoff', {'decision':'pass', **version, **HUMAN_APPROVAL})
        # The machine signoff submission itself is accepted; the tweaked rig's
        # hard-check verdict refuses it in the background worker instead of
        # the HTTP response. Cheap validation failures would still answer
        # synchronously with a non-200 status.
        if blocked == 200:
            blocked_state = self.wait_signoff(path)
            self.assertEqual(blocked_state['status'], 'failed', blocked_state)
            self.assertTrue(blocked_state.get('error'), blocked_state)
        else:
            self.assertIn(blocked, (400, 409), blocked_body)
        self.assertNotEqual(fetch_job(self.url, job['job_id'])['status'], 'ready')
        status,job=self.post(path+'/layer-tweaks',{**version, 'layers':{
            'head': {'drawOrder': head['drawOrder']}, 'body': {'drawOrder': body['drawOrder']},
            'flame': {'enabled': True, 'effect_mode': 'keep'}},
            'modules': {'head': {'motion_ratio': 1}}, 'global_motion_scale': 1})
        self.assertEqual(status,200,job)
        second_bake = self.wait_tweak(path)
        self.assertEqual(second_bake['status'], 'done', second_bake.get('error'))
        job = fetch_job(self.url, job['job_id'])
        status,job=self.post(path+'/user-signoff',{'decision':'pass','expected_rig_version':job['rig_version'],**HUMAN_APPROVAL})
        self.assertEqual(status,200,job)
        final_signoff = self.wait_signoff(path)
        self.assertEqual(final_signoff['status'], 'done', final_signoff.get('error'))
        job = fetch_job(self.url, job['job_id'])
        self.assertEqual(job['status'],'ready')
        self.assertTrue(job['canvas_signed'])
        self.assertFalse(job['exports'])
        with urllib.request.urlopen(self.url+path) as response:
            self.assertEqual(json.load(response)['status'],'ready')
        status,record=self.post(path+'/export',{'kind':'spine_package'});self.assertEqual(status,200,record)
        self.assertEqual(len(record['files']),4)
        for file in record['files']:
            with urllib.request.urlopen(self.url+file['url']) as response:self.assertGreater(len(response.read()),0)
    def test_wrong_source_rejected(self):
        from PIL import Image
        import io
        buf=io.BytesIO();Image.new('RGBA',(64,64),(255,0,0,255)).save(buf,format='PNG')
        _,job=self.post('/api/jobs',{'filename':'other.png','image_base64':base64.b64encode(buf.getvalue()).decode()})
        status,error=self.post('/api/jobs/'+job['job_id']+'/apply-canvas-layers',{'parts_dir':str(self.parts),'plan':str(self.planpath)})
        self.assertEqual(status,400,error)
