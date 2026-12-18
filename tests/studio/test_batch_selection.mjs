import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createBatchWorkbench} from '../../src/studio/web/batch-workbench.js';
import {batchStopLabels, gateStatusLabel, motionFloorLines, signoffBlockReason, visibleReviewNotes} from '../../src/studio/web/motion-floor.js';

test('human review shows motion and structure failures only as advisories', () => {
  const report = {status: 'fail', independent_motion_groups: {count: 2, credited_count: 2, required_count: 5},
    issues: [{code: 'required_motion_structure_missing', part: 'arm_L'}]};
  assert.equal(motionFloorLines(report)[0], '动作幅度检查未达标（提醒项，不影响验收，仅供参考）');
  const human = motionFloorLines(report, {passed: true, warnings: ['软层断岛']});
  assert.deepEqual(human, ['提示：软层断岛', '提示：独立运动组 2，必要模块独立覆盖 2/5', '提示：必需动作结构未齐：arm_L']);
});

test('P4 preview notes stay visible when the human warning list is empty', () => {
  const diagnostics = {review_policy: 'p4-pending-review', review_warnings: ['软层断岛', '四肢／鱼尾动作低于官网基准']};
  assert.deepEqual(visibleReviewNotes({warnings: []}, diagnostics), diagnostics.review_warnings);
  assert.deepEqual(visibleReviewNotes({warnings: ['软层断岛', '露底待看']}, diagnostics),
    ['软层断岛', '露底待看', '四肢／鱼尾动作低于官网基准']);
  assert.deepEqual(visibleReviewNotes({warnings: []}, {review_policy: 'other', review_warnings: ['不该出现']}), []);
});

test('a watched sign-off is not blocked by light color, gates, or unsaved tweaks', () => {
  assert.equal(signoffBlockReason({dirty: true, locked: false, watched: true}), '');
  assert.equal(signoffBlockReason({dirty: false, locked: false, watched: true, failedGates: ['全程无透明洞或裂缝']}), '');
  assert.equal(signoffBlockReason({dirty: false, locked: false, watched: true, needsComparison: true, comparisonWatched: false}), '');
  assert.equal(signoffBlockReason({dirty: false, locked: false, watched: false}), '请先确认已观看完整循环');
  assert.equal(signoffBlockReason({locked: true, watched: true}), '已锁定');
});

test('only gates marked unmeasured use the remeasure label', () => {
  const pending = ['no_gaps', 'no_deformation', 'one_object_per_part'];
  assert.equal(gateStatusLabel('no_gaps', null, pending), '尚未测量，验收时复测');
  assert.equal(gateStatusLabel('no_visible_effect_cut', null, pending), '待人工复核');
  assert.equal(gateStatusLabel('original_rest', true, pending), '通过');
  assert.equal(gateStatusLabel('independent_motion', false, pending), '未通过');
});

test('a saved preview replaces the cached P4 notes', async () => {
  const elements = new Map();
  const node = () => ({
    options: [], value: '', checked: false, hidden: false, children: [], dataset: {},
    classList: {add() {}, remove() {}, toggle() {}},
    set innerHTML(_content) { this.children = []; },
    appendChild(child) { this.children.push(child); },
    querySelector() { return node(); },
    replaceChildren() {},
  });
  const getElementById = id => {
    if (!elements.has(id)) elements.set(id, node());
    return elements.get(id);
  };
  globalThis.document = {getElementById, createElement: node, querySelectorAll: () => [], body: node()};
  globalThis.window = {location: {href: 'http://localhost/'}, history: {replaceState() {}}};
  const item = {
    item_id: '001_10', job_id: 'job10', character: '10', rig_build_count: 1,
    canvas_diagnostics: {review_policy: 'p4-pending-review', review_warnings: ['旧的软层断岛']},
  };
  const workbench = createBatchWorkbench({
    request: () => Promise.resolve({batch_id: 'fixture', items: [item]}),
    onSelectJob() {}, onClearJob() {}, loadedPreview: () => null,
  });
  await workbench.openBatch('fixture');
  workbench.acceptSavedPreview({
    job_id: 'job10', rig_build_count: 2, canvas_revision: 2,
    canvas_diagnostics: {review_policy: 'p4-pending-review', review_warnings: ['新的动态新洞']},
  });
  assert.deepEqual(item.canvas_diagnostics, {
    review_policy: 'p4-pending-review', review_warnings: ['新的动态新洞'],
  });
});

test('P4 stop display distinguishes 11 from 12 actual hard failures', () => {
  const summary = {count: 20, hard_gate_failure_limit: 11};
  assert.deepEqual(batchStopLabels({...summary, hard_gate_failure_count: 11, halt_standard_pass: false}),
    {count: '硬问题未通过 11 张（上限 11 张）', pause: ''});
  assert.deepEqual(batchStopLabels({...summary, hard_gate_failure_count: 12, halt_standard_pass: true}),
    {count: '硬问题未通过 12 张（上限 11 张）', pause: '硬问题未通过超过 11 张，本批流程已暂停'});
  assert.equal(batchStopLabels({halt_standard_pass: true}).pause, '超过半数，标准流程暂停');
});

test('late preview replies cannot overwrite the current batch selection', async () => {
  const elements = new Map();
  const node = () => ({options: [], value: '', children: [], classList: {add() {}, remove() {}},
    set innerHTML(_content) { this.children = []; },
    appendChild(child) { this.children.push(child); }, replaceChildren() {}});
  const getElementById = id => {
    if (!elements.has(id)) elements.set(id, node());
    return elements.get(id);
  };
  globalThis.document = {getElementById, createElement: node, querySelectorAll: () => [], body: node()};
  globalThis.window = {location: {href: 'http://localhost/'}, history: {replaceState() {}}};

  const items = ['a', 'b'].map(id => ({item_id: id, job_id: id, display_name: id}));
  const pending = new Map();
  const shown = [];
  const workbench = createBatchWorkbench({
    request: path => path.startsWith('/api/batches/')
      ? Promise.resolve({batch_id: 'fixture', items})
      : new Promise((resolve, reject) => pending.set(path.split('/').at(-1), {resolve, reject})),
    onSelectJob: job => shown.push(job.job_id),
    onClearJob() {},
  });
  const job = id => ({job_id: id, canvas_mode: true, canvas_preview_html: '/fixture', status: 'canvas_preview'});
  const open = workbench.openBatch('fixture');
  await Promise.resolve();
  const select = index => getElementById('bwItemList').children[index].onclick();
  const second = select(1);
  pending.get('b').resolve(job('b'));
  await second;
  pending.get('a').resolve(job('a'));
  await open;
  assert.deepEqual(shown, ['b']);

  const first = select(0);
  const back = select(1);
  pending.get('b').resolve(job('b'));
  await back;
  pending.get('a').reject(new Error('late failure'));
  await first;
  assert.deepEqual(shown, ['b', 'b']);
  assert.equal(getElementById('bwEmptyStage').hidden, true);
});
