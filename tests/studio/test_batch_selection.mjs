import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createBatchWorkbench} from '../../src/studio/web/batch-workbench.js';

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
