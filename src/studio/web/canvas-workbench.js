import { PortraitSpinePlayer, effectiveCanvasMotionRatio } from '/player/player-widget.js';
import { gateStatusLabel, motionFloorLines, signoffBlockReason, visibleReviewNotes } from './motion-floor.js';

const stageChecks = {
  files_complete: '文件完整', loop_seam: '8 秒无缝循环',
  original_coverage: '原图完整覆盖', rigid_no_stretch: '刚体无变形',
};
const partClasses = {hardware:'硬件', regular:'常规部件', soft:'软组织', effect:'特效'};
const generalChecks = {
  original_rest:'静帧保留原画', independent_motion:'存在独立动作',
  no_gaps:'全程无透明洞或裂缝', no_deformation:'硬件和常规部件保形',
  one_object_per_part:'部件独立且无碎片', no_visible_effect_cut:'画面内无特效切口',
};
const core = new Set(['torso', 'body', 'pelvis', 'head', 'face']);
const lower = new Set(['leg', 'upper_leg', 'lower_leg', 'foot']);
const props = new Set(['weapon', 'prop']);
const eyes = [
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Z"/><circle cx="12" cy="12" r="2.7"/></svg>',
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m3 3 18 18M10 6.2a11 11 0 0 1 12 5.8 14 14 0 0 1-3.1 3.5M6.4 7.8A16 16 0 0 0 2 12s3.5 6 10 6a10 10 0 0 0 4.3-.9"/></svg>',
];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function description(row) {
  if (row.motion_type === 'static') return '站立固定';
  if (!row.motion_adjustable) return '跟随姿势与支撑约束';
  if (['torso', 'body', 'pelvis'].includes(row.role)) return row.label + '呼吸幅度';
  if (row.motion_type === 'soft') return row.label + '飘动幅度';
  return row.label + '摆动幅度';
}

export function createCanvasWorkbench({ request, onJob, onStatus, captureSelection = () => ({isCurrent: () => true}) }) {
  const get = name => document.getElementById(name);
  const tabs = ['Motion', 'Order', 'Review'];
  const stage = get('canvasLiveStage');
  let player, observer, revision, job, controller, initial;
  let rows = [], scales = new Map(), baked = new Map(), overall = 1, bakedOverall = 1;
  let tab = 'Motion', busy = false, ready = false, lowerOpen = false;
  let reference = '', editingMessage = '';

  const serialize = () => JSON.stringify([rows.map(row => [row.name, row.enabled]), [...scales], overall]);
  const isDirty = () => serialize() !== reference;
  const isLocked = () => busy || !ready || job?.status === 'running' || Boolean(job?.locked);
  const requiresActivation = () => [...scales].some(([driver, value]) => baked.get(driver) === 0 && effectiveCanvasMotionRatio(value,overall) > 0);
  const message = text => { editingMessage = text; get('canvasWorkbenchMessage').textContent = text; };

  function frameState() {
    if (!player) return;
    player.setLiveSlotOrder(rows.map(row => row.name).reverse());
    player.setLiveHiddenSlots(new Set(rows.filter(row => !row.enabled).map(row => row.name)));
    player.setLiveMotionScales(new Map([...scales].map(([id,value]) => [id,effectiveCanvasMotionRatio(value, overall)])), baked);
  }

  function needsAgentReview(current) {
    const diagnostics = current?.canvas_diagnostics || {};
    return diagnostics.review_policy === 'p4-pending-review' || Boolean(diagnostics.general_rig_gates);
  }

  function agentReviewLabel(current) {
    if (!needsAgentReview(current)) return '';
    if (current.agent_review_status === 'reviewed') return '已复核';
    if (current.agent_review_status === 'awaiting_lead') return '待 lead 复核';
    return '待执行方复核';
  }

  function agentReviewGap(current) {
    const label = agentReviewLabel(current);
    return label === '已复核' ? '' : label;
  }

  function drawActionState() {
    const dirty = isDirty();
    const locked = isLocked();
    get('btnCanvasTweaks').disabled = locked || !dirty;
    get('btnCanvasTweaks').classList.toggle('cw-dirty', dirty && !locked);
    const motion = job?.canvas_diagnostics?.motion_floor;
    const motionFailed = job?.human_preview ? !job.human_preview.passed
      : job?.motion_floor_required && (motion?.status !== 'pass' || !motion.structure_checked);
    const failedGates = Object.entries(job?.human_preview?.gates || {})
      .filter(([, value]) => value === false).map(([key]) => generalChecks[key] || key);
    const humanOverride = failedGates.length > 0 || Boolean(motionFailed);
    const signoffReason = signoffBlockReason({
      dirty, locked, watched: get('canvasWatched').checked,
      // The reference comparison is optional supporting evidence (motion
      // floor is L2 yellow) — never a signoff or export precondition.
      needsComparison: false,
      comparisonWatched: get('canvasReferenceWatched').checked,
      failedGates, humanOverride,
    });
    get('btnCanvasSignoff').disabled = Boolean(signoffReason);
    get('btnCanvasSignoff').title = signoffReason === '先保存烘焙' || signoffReason.startsWith('未通过') ? signoffReason : '';
    get('canvasReviewExport').disabled = busy || !job?.canvas_signed || dirty || (!job?.human_override && motionFailed);
    get('canvasMakeComparison').disabled = locked || dirty;
    get('canvasGlobal').disabled = locked;
    get('canvasReset').disabled = locked || !initial;
    for (const control of get('canvasControlScroll').querySelectorAll('[data-local-control]')) {
      control.disabled = locked || control.dataset.inactive === 'true';
    }
    get('canvasLiveBadge').textContent = job?.locked ? '已锁定 🔒' : busy || job?.status === 'running' ? '保存烘焙中'
      : ready ? (job?.human_preview?.label || '实时预览') : '载入中';
    if (!editingMessage) {
      const reviewLabel = agentReviewLabel(job);
      get('canvasWorkbenchMessage').textContent = job?.locked
        ? '该角色已确认锁定防误改；如需继续调参请先点上方「解锁」。'
        : dirty ? '先保存烘焙，再确认锁定。'
        : reviewLabel ? '自查提示：' + reviewLabel + '。不影响你直接签收。' : get('canvasWorkbenchMessage').textContent;
    }
    onStatus({ busy: busy || job?.status === 'running', ready });
  }

  function selectTab(name, focus = false) {
    tab = name;
    for (const id of tabs) {
      const selected = id === name;
      const button = get('canvas' + id + 'Tab');
      button.setAttribute('aria-selected', String(selected)); button.tabIndex = selected ? 0 : -1;
      get('canvas' + id + 'Panel').hidden = !selected;
      if (selected && focus) button.focus();
    }
    get('canvasControlScroll').scrollTop = 0;
  }

  function highlight(row) {
    if (player?.highlightSlot !== (row?.name ?? null)) player?.setHighlightSlot(row?.name ?? null);
    const label = get('canvasFocusLabel');
    label.textContent = row?.label || '';
    label.hidden = !row;
  }

  function availabilityChanged() {
    get('canvasWatched').checked = false;
    get('canvasReferenceWatched').checked = false;
    frameState();
    message(isDirty() ? '实时预览已更新 · 尚未保存' : '当前与已保存版本一致');
    drawActionState();
  }

  function updateEyes() {
    for (const button of get('canvasControlScroll').querySelectorAll('[data-eye]')) {
      const row = rows.find(item => item.name === button.dataset.eye);
      const action = (row.enabled ? '隐藏' : '显示') + row.label;
      button.innerHTML = eyes[row.enabled ? 0 : 1];
      button.setAttribute('aria-label', action); button.title = action;
      button.setAttribute('aria-pressed', String(row.enabled));
    }
  }

  function updateRanges() {
    for (const range of get('canvasLayerRows').querySelectorAll('[data-driver]')) {
      const value = Math.round(100 * (scales.get(range.dataset.driver) ?? 1));
      range.value = String(value);
      range.nextElementSibling.textContent = value ? value + '%' : '静止';
      range.setAttribute('aria-valuetext', value ? value + '%' : '0%，静止');
    }
    const value = Math.round(overall * 100);
    get('canvasGlobal').value = String(value);
    get('canvasGlobalValue').textContent = value + '%';
    get('canvasZeroNotice').hidden = bakedOverall > 0;
  }

  function makeRow(row, mode, index = 0) {
    const part = element('article', 'cw-part');
    part.dataset.slot = row.name;
    const thumb = element('img', 'cw-thumb'); thumb.src = row.thumb_url; thumb.alt = ''; thumb.loading = 'lazy';
    const copy = element('div');
    copy.append(element('strong', '', row.label));
    if (mode === 'motion') {
      copy.append(element('small', '', description(row)));
      if (row.driver_module !== row.module) copy.append(element('small', '', '与持握部位联动'));
      if (row.part_class) {
        const select = element('select');
        select.dataset.localControl = '';
        select.setAttribute('aria-label', row.label + '分类');
        for (const [value, text] of Object.entries(partClasses)) {
          const option = element('option', '', text); option.value = value; select.append(option);
        }
        select.dataset.partClass = row.module;
        select.value = currentClass(row);
        select.onchange = () => savePartClass(row, select.value);
        copy.append(select);
      }
    }
    const actions = element('div', 'cw-move-buttons');
    const eye = element('button', 'cw-icon'); eye.type = 'button'; eye.dataset.eye = row.name; eye.dataset.localControl = '';
    eye.onclick = () => { row.enabled = !row.enabled; updateEyes(); availabilityChanged(); };
    actions.append(eye);
    if (mode === 'order') {
      for (const [step, name, arrow] of [[-1, '置前', '↑'], [1, '置后', '↓']]) {
        const move = element('button', 'cw-icon', arrow); move.type = 'button'; move.dataset.localControl = '';
        move.dataset.inactive = String(index + step < 0 || index + step >= rows.length);
        move.setAttribute('aria-label', name + '：' + row.label); move.title = name;
        move.onclick = () => {
          const destination = index + step;
          if (destination < 0 || destination >= rows.length) return;
          [rows[index], rows[destination]] = [rows[destination], rows[index]];
          drawOrder(); updateEyes(); availabilityChanged();
          Array.from(get('canvasOrderRows').querySelectorAll('button')).find(button => button.title === name
            && button.closest('[data-slot]')?.dataset.slot === row.name && !button.disabled)?.focus();
        };
        actions.append(move);
      }
    }
    part.append(thumb, copy, actions);
    if (mode === 'motion' && row.motion_adjustable) {
      const input = element('input'); input.type = 'range'; input.min = '0'; input.max = '150'; input.step = '1';
      input.dataset.driver = row.driver_module; input.dataset.localControl = '';
      input.setAttribute('aria-label', description(row));
      input.oninput = () => { scales.set(row.driver_module, Number(input.value) / 100); highlight(row); updateRanges(); availabilityChanged(); };
      const line = element('div', 'cw-range'); line.append(input, element('output')); part.append(line);
      if (row.baked_motion_ratio === 0) {
        const note = element('small', 'cw-range', '当前为静止态，调高后点一次「保存实时微调」即可激活。');
        part.append(note);
      }
    }
    part.addEventListener('pointerenter', () => highlight(row));
    part.addEventListener('pointerleave', () => { if (!part.contains(document.activeElement)) highlight(null); });
    part.addEventListener('focusin', () => highlight(row));
    part.addEventListener('focusout', event => { if (!part.contains(event.relatedTarget)) highlight(null); });
    return part;
  }

  function drawMotion() {
    const container = get('canvasLayerRows'); container.replaceChildren();
    const groups = [
      ['核心动态', rows.filter(row => core.has(row.role)).sort((a, b) => Number(a.role !== 'torso') - Number(b.role !== 'torso'))],
      ['武器与道具', rows.filter(row => props.has(row.role)).sort((a, b) => Number(a.role !== 'weapon') - Number(b.role !== 'weapon'))],
      ['头发 / 围巾 / 衣摆飘动', rows.filter(row => row.motion_type === 'soft' && !core.has(row.role) && !props.has(row.role) && !lower.has(row.role))],
      ['四肢与其他部位', rows.filter(row => row.motion_type !== 'soft' && !core.has(row.role) && !props.has(row.role) && !lower.has(row.role))],
    ];
    for (const [title, parts] of groups) {
      if (!parts.length) continue;
      const section = element('section', 'cw-group'); section.append(element('h3', '', title));
      section.append(...parts.map(row => makeRow(row, 'motion'))); container.append(section);
    }
    const legs = rows.filter(row => lower.has(row.role));
    if (legs.length) {
      const details = element('details', 'cw-lower'); details.open = lowerOpen;
      details.ontoggle = () => { lowerOpen = details.open; };
      details.append(element('summary', '', '下肢与脚部支撑'), ...legs.map(row => makeRow(row, 'motion')));
      container.append(details);
    }
  }

  function drawOrder() { get('canvasOrderRows').replaceChildren(...rows.map((row, index) => makeRow(row, 'order', index))); }

  function drawChecks() {
    get('canvasReferenceComparison').hidden = !job.motion_floor_required;
    get('canvasReferenceAttestation').hidden = !job.motion_floor_required;
    const comparison = get('canvasComparisonLink');
    comparison.hidden = !job.reference_comparison_url;
    if (job.reference_comparison_url) comparison.href = job.reference_comparison_url;
    const motion = job.canvas_diagnostics?.motion_floor;
    get('canvasMotionFloor').hidden = !job.motion_floor_required && !motion;
    get('canvasMotionFloor').replaceChildren(...motionFloorLines(motion, job.human_preview)
      .map(line => element('li', '', line)));
    const general = job.canvas_diagnostics?.general_rig_gates;
    const pendingReview = job.canvas_diagnostics?.review_policy === 'p4-pending-review' && !general;
    const reviewChecks = (general || pendingReview) ? generalChecks
      : job.human_preview ? { original_rest: '静帧保留原画', independent_motion: '至少两个独立运动组' } : stageChecks;
    const results = job.human_preview?.gates || general || job.canvas_checks;
    const v2 = job.v2_gates;
    if (v2?.lights && get('canvasAdjustNote')) get('canvasAdjustNote').textContent = v2.note || get('canvasAdjustNote').textContent;
    for (const listId of ['canvasHardChecks', 'canvasReviewChecks']) {
      if (listId === 'canvasHardChecks' && v2?.lights) {
        get(listId).replaceChildren(...v2.lights.map(light => {
          const prefix = light.pass === true ? '✓ ' : light.pass === false ? '！' : '· ';
          return element('li', light.pass === false ? 'cw-check-fail' : '', prefix + light.label);
        }));
        continue;
      }
      get(listId).replaceChildren(...Object.entries(reviewChecks).map(([key, text]) => {
        const pass = results?.[key];
        const label = gateStatusLabel(key, pass, job.human_preview?.unmeasured_gates);
        const prefix = pass === true ? '✓ ' : pass === false ? '！' : label + ' · ';
        return element('li', pass === false ? 'cw-check-fail' : '', prefix + text);
      }));
    }
    const warnings = [...(job.canvas_diagnostics?.cleanup?.warnings ?? []), ...(job.canvas_diagnostics?.exposure_stress?.warnings ?? [])];
    const reviewNotes = visibleReviewNotes(job.human_preview, job.canvas_diagnostics);
    const pressure = job.canvas_diagnostics?.exposure_stress;
    const result = get('canvasStressResult');
    if (pressure?.levels?.['1.5x']) {
      const [base,high] = ['1.0x','1.5x'].map(key=>pressure.levels[key].peak_exposure_px);
      const primaryFailed = pressure.levels['1.0x'].largest_region_px > pressure.threshold_px;
      const ghost = job.canvas_diagnostics?.dynamic_silhouette_ghost?.levels?.['1.5x']?.largest_region_px;
      result.textContent = '全身露底压力：100% '+base+' px'+(job.human_preview?'（提示）':primaryFailed?' · 待修':' · 通过')+
        '；150% '+high+' px（仅提示）'+(ghost == null ? '' : '；150% 重影 '+ghost+' px（仅提示）');
    } else { result.textContent = '当前版本未生成压力体检，请重新保存预览。'; }
    const labels = new Map(rows.map(row => [row.name, row.label]));
    const banner = get('canvasLayerWarningStatus'); banner.hidden = !warnings.length && !reviewNotes.length && motion?.status !== 'fail';
    banner.textContent = [motion?.status === 'fail' ? (job.human_preview ? '动作提示 · 查看「检查与导出」' : '动作底线未过 · 查看「检查与导出」') : '',
      reviewNotes.length ? '提示：' + reviewNotes.join('；') : '',
      warnings.length ? warnings.length + ' 条分层提醒 · 建议查看接缝特写' : ''].filter(Boolean).join('；');
    get('canvasLayerWarnings').replaceChildren(...reviewNotes.map(line => element('li', '', '提示：' + line)), ...warnings.map(warning => {
      const name = labels.get(warning.layer) ?? '局部';
      const text = warning.code === 'max_slider_exposure'
        ? Math.round(warning.gain*100)+'% 动作压力下发现露底，最大单处 '+warning.largest_region_px+' px'
        : warning.code === 'local_layer_pixel_bleed'
        ? '贴图串层：' + warning.layers.map(layer => labels.get(layer) ?? '相邻部位').join('与')
        : warning.code === 'separated_soft_islands' ? name + '有分离的布片，请核对遮挡与摆动' : name + '需检查贴图边缘';
      return element('li', '', text);
    }));
    const links = { canvasSeamLink: job.canvas_seam_preview, canvasLayerSheet: job.canvas_all_layers_url, canvasOpenStandalone: job.canvas_preview_html,
      canvasOpenRig: job.rig_url, canvasOpenDiagnostics: job.canvas_diagnostics_url };
    for (const [id, url] of Object.entries(links)) {
      get(id).hidden = !url;
      if (url) get(id).href = url;
    }
    get('canvasSeamButton').hidden = !job.canvas_seam_preview;
    if (job.canvas_seam_preview && get('canvasSeamImage').getAttribute('src') !== job.canvas_seam_preview) {
      get('canvasSeamImage').src = job.canvas_seam_preview;
    }
    const downloads = [];
    for (const bundle of Object.values(job.exports || {})) {
      for (const file of bundle.files || []) {
        const title = file.filename.endsWith('.zip') ? '下载正式包' : file.filename.endsWith('.html') ? '下载单文件 HTML'
          : file.filename.includes('light') ? '下载浅底视频' : '下载深底视频';
        const link = element('a', 'cw-button', title); link.href = file.url; link.download = file.filename;
        downloads.push(link);
      }
    }
    get('canvasDownloads').replaceChildren(...downloads);
  }

  function getPlayer() {
    if (!player) {
      player = new PortraitSpinePlayer({canvas: stage, webglSurface: stage.parentElement,
        onTimeUpdate(time, duration) {
          const output = get('canvasTimeText');
          const text = time.toFixed(1) + ' / ' + duration.toFixed(1) + ' 秒';
          if (output.textContent === text) return;
          get('canvasTime').max = duration; get('canvasTime').value = time;
          output.textContent = text;
        },
        onStateChange(state) {
          get('canvasPlay').textContent = state.playing ? '暂停' : '播放';
          get('canvasBones').checked = state.showBones;
          stage.dataset.bones = state.showBones ? 'on' : 'off';
          stage.dataset.backend = state.backend;
        },
      });
      observer = new ResizeObserver(() => { if (!get('canvasWorkbench').hidden) player.resize(); });
      observer.observe(stage);
    }
    return player;
  }

  async function render(next) {
    const nextRevision = next.job_id + ':' + next.rig_version;
    const sameJob = job?.job_id === next.job_id;
    job = next;
    get('canvasWorkbench').hidden = false;
    get('canvasJobTitle').textContent = next.character + ' · 待机预览';
    if (revision === nextRevision && ready) { drawChecks(); drawActionState(); return; }
    revision = nextRevision;
    if (!sameJob) { initial = null; lowerOpen = false; selectTab('Motion'); }
    const current = getPlayer();
    const previousTime = sameJob ? current.currentTime : 0;
    const autoplay = !sameJob ? !matchMedia('(prefers-reduced-motion: reduce)').matches : current.playing;
    current.pause();
    ready = false;
    if (!sameJob) current.setShowBones(false);
    rows = next.canvas_layers.map(row => ({...row})).sort((a,b) => b.drawOrder - a.drawOrder);
    baked = new Map(rows.filter(row => row.motion_adjustable).map(row => [row.driver_module, row.baked_motion_ratio ?? row.baked_motion_scale]));
    scales = new Map(rows.filter(row => row.motion_adjustable).map(row => [row.driver_module, row.motion_ratio ?? row.baked_motion_scale]));
    bakedOverall = next.canvas_global_motion_scale ?? 1; overall = bakedOverall;
    reference = serialize();
    if (!initial) initial = { rows: rows.map(row => ({...row})), scales: new Map(scales), overall };
    get('canvasWatched').checked = false;
    get('canvasReferenceWatched').checked = false;
    highlight(null); drawMotion(); drawOrder(); updateEyes(); updateRanges(); drawActionState(); drawChecks();
    controller?.abort();
    const pending = new AbortController(); controller = pending;
    try {
      const url = next.canvas_live_rig_url ?? next.rig_url;
      await current.loadFromUrl(url, { signal:pending.signal, healthReportUrl:null, autoPlay:false,
        live:{slotOrder:rows.map(row => row.name).reverse(), hiddenSlots:new Set(rows.filter(row=>!row.enabled).map(row=>row.name))} });
      if (pending.signal.aborted) return;
      current.setTime(previousTime);
      if (autoplay) current.play();
      ready = true;
      if (!busy) message('拖动滑块即可看到变化，不必等待保存。');
    } catch (error) {
      if (pending.signal.aborted) return;
      message('预览载入失败：' + error.message);
    } finally { if (!pending.signal.aborted) drawActionState(); }
  }

  function tweakPayload() {
    return {
      layers: Object.fromEntries(rows.map((row, index) => [row.name, {drawOrder:rows.length - 1 - index, enabled:row.enabled}])),
      modules: Object.fromEntries([...scales].map(([driver, value]) => [driver, {motion_ratio:value}])),
      global_motion_scale: overall,
    };
  }

  async function post(action, data, target, selection, {apply = true} = {}) {
    const binding = selection.batchId ? {expected_batch_id:selection.batchId, expected_item_id:selection.itemId} : {};
    const next = await request('/api/jobs/' + encodeURIComponent(target.job_id) + '/' + action,
      {method:'POST',body:JSON.stringify({...data, ...binding, expected_job_id:target.job_id, expected_rig_version:target.rig_version})});
    if (!selection.isCurrent() || next.job_id !== target.job_id) return null;
    if (apply) await onJob(next);
    else job = next;
    return next;
  }

  function currentClass(row) {
    const feedback = job.part_class_feedback?.[row.module];
    return feedback?.rig_version === job.rig_version ? feedback.corrected : row.part_class;
  }

  async function savePartClass(row, value) {
    if (isLocked()) return;
    const target = job, selection = captureSelection(target.job_id);
    busy = true; drawActionState();
    try {
      const next = await post('part-classification', {module:row.module, part_class:value}, target, selection);
      if (next) message('分类已记录。打回时会附上这次修正。');
    } catch (error) {
      if (selection.isCurrent()) message(error.message);
    } finally {
      if (selection.isCurrent()) {
        for (const select of get('canvasLayerRows').querySelectorAll('[data-part-class]')) {
          if (select.dataset.partClass === row.module) select.value = currentClass(row);
        }
      }
      busy = false; drawActionState();
    }
  }

  function showFailure(text) {
    message(text);
    const alert = document.getElementById('bwLockAlert');
    if (!alert) return;
    alert.hidden = !text;
    alert.textContent = text || '';
  }

  async function save(signAfter = false) {
    if (!job) { showFailure('预览还没准备好，请等画面出来后再操作。'); return; }
    if (job.locked || job.status === 'running') { showFailure('这个角色已经锁定或正在处理。'); return; }
    const watched = get('canvasWatched').checked;
    const compared = get('canvasReferenceWatched').checked;
    if (signAfter && !watched) { showFailure('请先确认已观看完整循环并对照原画和拆层。'); return; }
    const target = job;
    const selection = captureSelection(target.job_id);
    if (!selection.isCurrent()) { showFailure('当前角色已经切换，请重新勾选后再试。'); return; }
    busy = true; drawActionState();
    try {
      let current = target;
      if (isDirty()) {
        message('保存烘焙中，仍可观看左侧预览。');
        current = await post('layer-tweaks', tweakPayload(), target, selection, {apply:false});
        if (!current) throw new Error('保存未完成，因为页面已切换到其他角色。');
      }
      if (!selection.isCurrent()) throw new Error('当前角色已经切换，操作没有提交。');
      if (!signAfter) {
        if (current !== target) void onJob(current);
        showFailure('');
        message('已保存。请核对本版的实际动作。');
        return;
      }
      message('正在保存验收记录…');
      const signed = await post('user-signoff', {decision:'pass', human_override:true,
        full_loop_observed:watched, original_and_modules_viewed:watched,
        reference_comparison_observed:compared}, current, selection, {apply:false});
      if (!signed) throw new Error('验收没有提交，因为页面已切换到其他角色。');
      await onJob(signed);
      const exportPath = '/api/jobs/' + encodeURIComponent(signed.job_id);
      await request(exportPath + '/export', {method:'POST', body:JSON.stringify({kind:'spine_package', expected_rig_version:signed.rig_version})});
      const exported = await request(exportPath);
      if (selection.isCurrent()) await onJob(exported);
      selectTab('Review');
      showFailure('');
      message('已确认通过，正式包已生成。');
    } catch (error) { showFailure(error.message || '操作失败'); }
    finally { busy = false; drawActionState(); }
  }

  get('canvasMakeComparison').onclick = async () => {
    if (isLocked() || isDirty() || !job) return;
    const target = job, selection = captureSelection(target.job_id);
    if (!selection.isCurrent()) return;
    busy = true; drawActionState();
    try {
      const next = await post('reference-comparison', {reference: get('canvasReferenceProfile').value}, target, selection);
      if (next && selection.isCurrent()) {
        get('canvasWatched').checked = false;
        get('canvasReferenceWatched').checked = false;
        message('并排视频已就绪，请在确认前观看。');
      }
    } catch (error) { if (selection.isCurrent()) message(error.message); }
    finally { busy = false; drawActionState(); }
  };

  for (const id of tabs) {
    const button = get('canvas' + id + 'Tab');
    button.onclick = () => selectTab(id);
    button.onkeydown = event => {
      const index = tabs.indexOf(tab);
      const next = {ArrowRight:(index+1)%tabs.length, ArrowLeft:(index+tabs.length-1)%tabs.length,
        Home:0, End:tabs.length-1}[event.key];
      if (next !== undefined) { event.preventDefault(); selectTab(tabs[next], true); }
    };
  }
  get('canvasPlay').onclick = () => player?.togglePlay();
  get('canvasRestart').onclick = () => player?.setTime(0);
  get('canvasTime').oninput = event => player?.setTime(event.target.value);
  get('canvasSpeed').onchange = event => player?.setSpeed(event.target.value);
  get('canvasBackground').onchange = event => player?.setBackground(event.target.value);
  get('canvasBones').onchange = event => player?.setShowBones(event.target.checked);
  get('canvasGlobal').oninput = event => { overall = Number(event.target.value) / 100; updateRanges(); availabilityChanged(); };
  const groupOf = (row) => {
    if (row.motion_type === 'soft') return 'soft';
    if (['arm', 'weapon', 'hand', 'upper_arm', 'forearm'].includes(row.role)) return 'arms';
    if (['torso', 'body', 'chest', 'hips', 'head', 'face', 'pelvis'].includes(row.role)) return 'breath';
    return '';
  };
  function applyGroup(kind, percent) {
    const value = Number(percent) / 100;
    for (const row of rows) {
      if (groupOf(row) === kind && row.driver_module) scales.set(row.driver_module, value);
    }
    const output = get('canvas' + kind[0].toUpperCase() + kind.slice(1) + 'Value');
    if (output) output.textContent = Math.round(value * 100) + '%';
    updateRanges(); availabilityChanged();
  }
  const moods = {
    heavy: {breath: 70, soft: 50, arms: 55, overall: 80},
    agile: {breath: 100, soft: 100, arms: 100, overall: 100},
    mage: {breath: 90, soft: 140, arms: 70, overall: 100},
  };
  for (const [kind, id] of [['breath', 'canvasBreath'], ['soft', 'canvasSoft'], ['arms', 'canvasArms']]) {
    const input = get(id);
    if (!input) continue;
    input.oninput = () => applyGroup(kind, input.value);
  }
  const tempo = get('canvasTempo');
  if (tempo) tempo.oninput = () => { player?.setSpeed(Number(tempo.value) / 100); get('canvasTempoValue').textContent = tempo.value + '%'; };
  const temperament = get('canvasTemperament');
  if (temperament) temperament.onchange = () => {
    const mood = moods[temperament.value] || moods.agile;
    overall = mood.overall / 100;
    applyGroup('breath', mood.breath); applyGroup('soft', mood.soft); applyGroup('arms', mood.arms);
    updateRanges();
  };
  get('canvasReset').onclick = () => {
    if (!initial) return;
    const latest = new Map(rows.map(row => [row.name,row]));
    rows = initial.rows.map(row => ({...latest.get(row.name), enabled:row.enabled}));
    scales = new Map(initial.scales); overall = initial.overall;
    drawMotion(); drawOrder(); updateEyes(); updateRanges(); availabilityChanged();
  };
  get('btnCanvasTweaks').onclick = () => save();
  get('btnCanvasSignoff').onclick = () => save(true);
  get('canvasReviewExport').onclick = async () => {
    if (!job?.canvas_signed || isDirty() || busy) return;
    const target = job, selection = captureSelection(target.job_id);
    if (!selection.isCurrent()) return;
    busy = true; drawActionState();
    try {
      const path = '/api/jobs/' + encodeURIComponent(target.job_id);
      await request(path + '/export', {method:'POST', body:JSON.stringify({kind:'spine_package', expected_rig_version:target.rig_version})});
      const next = await request(path);
      if (selection.isCurrent() && job === target && next.rig_version === target.rig_version) {
        await onJob(next);
        message('正式包已生成，可在检查页下载。');
      }
    } catch (error) { if (selection.isCurrent()) message(error.message); }
    finally { busy = false; drawActionState(); }
  };
  get('canvasWatched').onchange = drawActionState;
  get('canvasReferenceWatched').onchange = drawActionState;
  get('canvasSeamButton').onclick = () => {
    selectTab('Review'); get('canvasSeamLink').focus({preventScroll:true});
    get('canvasSeamLink').scrollIntoView({block:'nearest'});
  };

  return {
    render,
    loadedPreview() {
      return ready && job && !isDirty() ? { jobId: job.job_id, version: job.rig_build_count } : null;
    },
    previewFacts() {
      return {
        jobId: job?.job_id ?? null,
        version: job?.rig_build_count ?? null,
        ready: Boolean(ready && job),
        dirty: Boolean(job) && isDirty(),
        busy,
      };
    },
    isBusy: () => busy,
    async saveIfDirty() {
      if (!job) throw new Error('预览还没准备好，请等画面出来后再锁定。');
      if (!isDirty()) return job;
      if (job.locked) throw new Error('这个角色已经锁定。');
      const target = job;
      const selection = captureSelection(target.job_id);
      if (!selection.isCurrent()) throw new Error('当前角色已经切换，请重新勾选后再锁定。');
      busy = true; drawActionState();
      try {
        const next = await post('layer-tweaks', tweakPayload(), target, selection, {apply:false});
        if (!next) throw new Error('保存未完成，因为页面已切换到其他角色。请重新勾选后再锁定。');
        void onJob(next);
        return next;
      } finally {
        busy = false; drawActionState();
      }
    },
    hide() {
      if (!job) return;
      controller?.abort(); player?.dispose(); observer?.disconnect(); player = null; observer = null;
      job = null; revision = null; ready = false;
      get('canvasWorkbench').hidden = true;
      onStatus({ busy: false, ready: false });
    },
  };
}
