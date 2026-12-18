/** Batch review, hard-lock approval, fix-note rejection, and 4K unified export workbench. */

import { batchStopLabels, motionFloorLines, visibleReviewNotes } from './motion-floor.js';

export function createBatchWorkbench({ request, onSelectJob, onClearJob, loadedPreview = () => null, prepareLock = null, previewFacts = () => ({}) }) {
  const $ = (id) => document.getElementById(id);
  const shell = $('batchWorkbench');
  const mainSlot = $('batchMainSlot');
  const canvasWorkbenchEl = $('canvasWorkbench');
  const originalParent = canvasWorkbenchEl ? canvasWorkbenchEl.parentNode : null;
  const originalNext = canvasWorkbenchEl ? canvasWorkbenchEl.nextSibling : null;

  let batch = null;
  let activeItemId = null;
  let selectionEpoch = 0;
  let preserveWatch = false;
  let filterKey = 'all';
  let exportPollTimer = null;
  let busyAction = false;
  let pendingNotice = '';
  let noteIdentity = null;
  let savedNote = '';

  const esc = (s) =>
    String(s ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;');

  function stopPoll() {
    if (exportPollTimer) {
      window.clearInterval(exportPollTimer);
      exportPollTimer = null;
    }
  }

  function statusLabel(item) {
    if (item.status === 'exported') return '已导出';
    if (item.locked || item.status === 'approved_locked') return '已锁定 🔒';
    if (item.status === 'needs_fix') return '待修改';
    if (item.status === 'failed') return '失败';
    if (item.status === 'preview_ready') return item.human_preview?.passed ? item.human_preview.label : '待过目';
    if (item.status === 'prepared' || item.status === 'matted') return '待分层';
    return '待处理';
  }

  function matchesFilter(item) {
    if (filterKey === 'all') return true;
    if (filterKey === 'unreviewed') return !item.locked && item.status !== 'needs_fix' && item.status !== 'failed';
    if (filterKey === 'locked') return !!item.locked;
    if (filterKey === 'needs_fix') return item.status === 'needs_fix';
    if (filterKey === 'issues') return item.traffic_light === 'red' || item.traffic_light === 'yellow' || !!item.human_preview?.warnings?.length;
    return true;
  }

  function currentItem() {
    if (!batch || !activeItemId) return null;
    return (batch.items || []).find((it) => it.item_id === activeItemId) || null;
  }

  function captureSelection(jobId) {
    const batchId = batch?.batch_id;
    const itemId = activeItemId;
    const epoch = selectionEpoch;
    return {
      batchId, itemId,
      isCurrent: () => epoch === selectionEpoch && batch?.batch_id === batchId && activeItemId === itemId
        && (!batchId || currentItem()?.job_id === jobId),
    };
  }

  function readExportForm() {
    const sizePreset = $('bwSizePreset').value;
    const formats = Array.from(document.querySelectorAll('input[name="bwFormat"]:checked')).map((el) => el.value);
    const payload = {
      size_preset: sizePreset,
      align: $('bwAlign').value,
      upscale_policy: $('bwUpscalePolicy').value,
      fps: Number($('bwFps').value),
      formats,
      output_dir: $('bwOutputDir').value.trim() || null,
    };
    if (sizePreset === 'custom') {
      payload.width = Number($('bwCustomW').value) || 2160;
      payload.height = Number($('bwCustomH').value) || 3840;
    }
    return payload;
  }

  function hydrateExportForm() {
    if (!batch) return;
    const prof = batch.export_profile || {};
    const catalog = batch.export_catalog || {};
    const presets = catalog.size_presets || {};
    const presetSel = $('bwSizePreset');
    if (!presetSel.options.length && Object.keys(presets).length) {
      for (const [key, info] of Object.entries(presets)) {
        const opt = document.createElement('option');
        opt.value = key;
        opt.textContent = info.label || key;
        presetSel.appendChild(opt);
      }
    }
    presetSel.value = prof.size_preset || 'torchlight_web_60';
    $('bwCustomSizeWrap').hidden = presetSel.value !== 'custom';
    $('bwCustomW').value = prof.width || 2160;
    $('bwCustomH').value = prof.height || 3840;
    $('bwAlign').value = prof.align || 'bottom_center';
    $('bwUpscalePolicy').value = prof.upscale_policy || 'no_upscale';
    $('bwFps').value = String(prof.fps || 60);
    $('bwOutputDir').value = prof.output_dir || '';

    const selected = new Set(prof.formats || ['torchlight_web']);
    for (const cb of document.querySelectorAll('input[name="bwFormat"]')) {
      cb.checked = selected.has(cb.value);
    }
  }

  function renderExportStatus() {
    if (!batch) return;
    const c = batch.counts || {};
    const lockedCount = c.locked || 0;
    const btn = $('bwRunExport');
    const prog = batch.export_progress;
    const last = batch.last_batch_export;
    const statusEl = $('bwExportStatus');

    if (prog && prog.running) {
      btn.disabled = true;
      btn.textContent = `批量导出中 (${prog.completed}/${prog.total})…`;
      statusEl.innerHTML = `正在按统一规格导出：<strong>${esc(prog.current_character || '')}</strong>（${prog.completed}/${prog.total}）`;
      return;
    }
    btn.disabled = busyAction || lockedCount === 0;
    btn.textContent = `一键批量导出已锁定角色 (${lockedCount} 张)`;
    if (last) {
      const errNote = last.error_count ? `，失败 ${last.error_count} 张` : '';
      statusEl.innerHTML = `最近导出：<strong>${last.exported_count} 张成功</strong>${errNote} · 输出目录：<code>${esc(last.output_dir || '')}</code>`;
    } else {
      statusEl.textContent = lockedCount
        ? `已锁定 ${lockedCount} 张，确认规格后点击右侧按钮即可统一批量导出。`
        : '请先逐张过目并点击「通过验收」。全部验收后，点右侧按钮即可一键统一导出。';
    }
  }

  function renderHeader() {
    if (!batch) return;
    const c = batch.counts || {};
    const needsFix = batch.single_adjustment?.count ?? (batch.items || []).filter(item => item.status === 'needs_fix').length;
    const stop = batchStopLabels(batch.single_adjustment);
    $('bwBatchTitle').textContent = batch.name || batch.batch_id;
    $('bwBatchIdBadge').textContent = batch.batch_id;
    $('bwSourceDir').textContent = batch.source_dir || '';
    $('bwStats').innerHTML = [
      `<span class="bw-stat-pill">共 ${c.total || 0} 张</span>`,
      `<span class="bw-stat-pill is-locked">已锁定 ${c.locked || 0}</span>`,
      `<span class="bw-stat-pill is-fix">单独调整 ${needsFix}</span>`,
      stop.count ? '<span class="bw-stat-pill">' + esc(stop.count) + '</span>' : '',
      stop.pause ? '<span class="bw-stat-pill is-err">' + esc(stop.pause) + '</span>' : '',
      c.exported ? `<span class="bw-stat-pill">已导出 ${c.exported}</span>` : '',
      c.failed ? `<span class="bw-stat-pill is-err">失败 ${c.failed}</span>` : '',
    ].join('');

    const ovLink = $('bwOverviewLink');
    if (batch.matte_overview_url) {
      ovLink.href = batch.matte_overview_url;
      ovLink.hidden = false;
    } else {
      ovLink.hidden = true;
    }
    renderExportStatus();
  }

  function renderSidebar() {
    if (!batch) return;
    const list = $('bwItemList');
    list.innerHTML = '';
    const items = (batch.items || []).filter(matchesFilter);
    if (!items.length) {
      list.innerHTML = '<div style="padding:16px;color:#8c919e;text-align:center;">当前筛选下暂无角色</div>';
      return;
    }
    for (const item of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'bw-item' + (item.item_id === activeItemId ? ' active' : '');
      const tagClass = item.status === 'exported'
        ? 'exported'
        : item.locked
        ? 'locked'
        : item.status === 'needs_fix'
        ? 'fix'
        : '';
      const sizeStr = Array.isArray(item.source_size) ? `${item.source_size[0]}×${item.source_size[1]}` : '';
      btn.innerHTML = `
        <img class="bw-thumb" src="${esc(item.thumb_url || '')}" alt="" loading="lazy" />
        <div class="bw-item-meta">
          <div class="bw-item-name">
            <span class="bw-dot ${esc(item.traffic_light || 'pending')}"></span>
            <span>${esc(item.display_name || item.character)}</span>
          </div>
          <div class="bw-item-sub">
            <span class="bw-tag ${tagClass}">${esc(statusLabel(item))}</span>
            ${sizeStr ? `<span>${esc(sizeStr)}</span>` : ''}
          </div>
        </div>`;
      const warnings = visibleReviewNotes(item.human_preview, item.canvas_diagnostics);
      if (warnings.length) {
        const note = document.createElement('span');
        note.textContent = '提示：' + warnings.join('；');
        btn.querySelector('.bw-item-meta').appendChild(note);
      }
      btn.onclick = () => selectItem(item.item_id);
      list.appendChild(btn);
    }
  }

  function selectionSummary(item) {
    const facts = previewFacts() || {};
    const unsaved = item && !item.locked && facts.dirty && facts.jobId === item.job_id;
    return pendingNotice || (item.locked
      ? '已通过验收 🔒：已受保护，重扫文件夹或集中重修绝不会改动这一张。'
      : unsaved
      ? '有未保存的微调。点「通过验收」会先自动保存，再验收。'
      : item.status === 'needs_fix'
      ? `已打回待修：${item.fix_note || ''}。下一步：把整批都过目完后，回到对话说「修这一批里打回的」即可集中重修；修好后回到本页重新预览，满意再点「通过验收」。`
      : item.traffic_summary || '请在下方观看完整循环与微调，满意后点「通过验收」。');
  }

  function tweakInFlight(item) {
    return ['queued', 'running', 'rechecking'].includes(item?.tweak_state?.status);
  }

  function machineRed(item) {
    // Server hard_red is the canonical H1–H5 result. human_preview.passed
    // is also false for unmeasured gates, and motion_floor is only yellow.
    return item?.hard_red === true;
  }

  function updateLockAvailability() {
    const item = currentItem();
    const baking = tweakInFlight(item) || item?.signoff_state?.status === 'running';
    $('bwBtnLock').disabled = !item || busyAction || baking || !item.job_id || item.traffic_light === 'pending' ||
      (item.canvas_revision && previewVersion(item) == null) ||
      !$('bwReviewWatched').checked;
    const lockBtn = $('bwBtnLock');
    lockBtn.title = !item ? ''
      : busyAction ? '正在处理上一项操作，请稍等。'
      : tweakInFlight(item) ? '新预览正在后台生成，完成后请重新观看再验收。'
      : item?.signoff_state?.status === 'running' ? '验收复核正在进行中，完成后会自动更新。'
      : !item.job_id ? '这个角色还没有生成预览，暂时不能验收。'
      : item.traffic_light === 'pending' ? '机器还在处理中，等左侧圆点变色后再验收。'
      : (item.canvas_revision && previewVersion(item) == null) ? '预览还没保存或还没载入完成：先看画面出来，有改动时先点「保存实时微调」。'
      : !$('bwReviewWatched').checked ? '请先勾选「已观看完整循环并对照原画和拆层」。'
      : '';
    // A red machine result does not by itself disable the button. The
    // first accept starts the background recheck; a documented override is
    // sent only after that recheck has finished and the gates are actually
    // red. The reference comparison is optional supporting evidence
    // (motion floor is L2 yellow) — never a lock or signoff precondition.
    if (item) $('bwActiveSummary').textContent = selectionSummary(item);
  }

  function renderReviewBar() {
    const bar = $('bwReviewBar');
    const item = currentItem();
    if (!item) {
      bar.hidden = true;
      return;
    }
    bar.hidden = false;
    bar.className = 'bw-review-bar' + (item.locked ? ' is-locked' : item.status === 'needs_fix' ? ' is-fix' : '');

    const sizeTxt = Array.isArray(item.source_size) ? ` · 输入 ${item.source_size[0]}×${item.source_size[1]}` : '';
    $('bwActiveTitle').textContent = `${item.display_name || item.character}${sizeTxt}`;
    // A red item with a documented sign-off exception keeps its exception
    // visible even after locking — the lock label alone must never silently
    // hide that the artifact shipped with a known deficiency.
    const lockedLabel = item.traffic_light === 'red' && (item.traffic_summary || '').includes('已签收例外')
      ? '已通过验收 🔒：' + item.traffic_summary
      : '已通过验收 🔒：已受保护，重扫文件夹或集中重修绝不会改动这一张。';
    const inFlight = !item.locked && tweakInFlight(item)
      ? '新预览正在后台生成（画面仍可观看），完成后这里会刷新。'
      : !item.locked && item.signoff_state?.status === 'running'
      ? '验收复核正在后台进行，一般需要几分钟，完成后这里会自动更新。'
      : !item.locked && item.tweak_state?.status === 'failed'
      ? '生成新预览失败：' + (item.tweak_state.error || '未知原因')
      : !item.locked && item.signoff_state?.status === 'failed'
      ? '验收复核未通过：' + (item.signoff_state.error || '未知原因')
      : null;
    $('bwActiveSummary').textContent = item.locked ? lockedLabel : inFlight || selectionSummary(item);

    $('bwBtnLock').hidden = !!item.locked;
    $('bwAttestation').hidden = !!item.locked;
    $('bwReferenceAttestation').hidden = !item.motion_floor_required;
    updateLockAvailability();
    const motion = $('bwMotionFloor');
    motion.hidden = !item.motion_floor_required && !item.motion_floor;
    const pressure = item.exposure_stress?.levels?.['1.5x']?.largest_region_px;
    const ghost = item.dynamic_silhouette_ghost?.levels?.['1.5x']?.largest_region_px;
    const advisory = [pressure == null ? null : '150% 露底 '+pressure+' px（仅提示）',
      ghost == null ? null : '150% 动态重影 '+ghost+' px（仅提示）'].filter(Boolean);
    const floorLines = motionFloorLines(item.motion_floor, item.human_preview);
    const reviewNotes = visibleReviewNotes(item.human_preview, item.canvas_diagnostics)
      .map(line => '提示：' + line).filter(line => !floorLines.includes(line));
    motion.replaceChildren(...[...floorLines, ...reviewNotes, ...advisory].map(line => {
      const entry = document.createElement('li');
      entry.textContent = line;
      return entry;
    }));
    $('bwBtnUnlock').hidden = !item.locked;
    $('bwBtnUnlock').disabled = busyAction;
    const note = $('bwFixNoteInput');
    const identity = batch.batch_id + ':' + item.item_id;
    note.hidden = !!item.locked;
    if (noteIdentity !== identity || note.value === savedNote || item.locked) note.value = item.fix_note || '';
    noteIdentity = identity;
    savedNote = item.fix_note || '';
    $('bwBtnReject').hidden = !!item.locked;
    $('bwBtnReject').disabled = busyAction;
  }

  function previewVersion(item) {
    const shown = loadedPreview();
    return shown?.jobId === item.job_id && shown.version === item.rig_build_count ? shown.version : null;
  }

  function acceptSavedPreview(job) {
    const item = (batch?.items || []).find(row => row.job_id === job.job_id);
    if (!item || Number(item.rig_build_count || 0) > Number(job.rig_build_count || 0)) return;
    Object.assign(item, {
      rig_build_count: job.rig_build_count, canvas_revision: job.canvas_revision,
      motion_floor_required: job.motion_floor_required,
      human_preview: job.human_preview,
      reference_comparison_url: job.reference_comparison_url,
      exposure_stress: job.canvas_diagnostics?.exposure_stress,
      dynamic_silhouette_ghost: job.canvas_diagnostics?.dynamic_silhouette_ghost,
      motion_floor: job.canvas_diagnostics?.motion_floor,
      canvas_diagnostics: {
        review_policy: job.canvas_diagnostics?.review_policy ?? null,
        review_warnings: [...(job.canvas_diagnostics?.review_warnings || [])],
      },
      ...(job.batch_preview_status || {}),
    });
    renderHeader();
    renderSidebar();
    if (item.item_id === activeItemId && !preserveWatch) {
      $('bwReviewWatched').checked = false;
      $('bwReferenceWatched').checked = false;
      renderReviewBar();
    }
  }

  async function selectItem(itemId) {
    pendingNotice = '';
    ++selectionEpoch;
    activeItemId = itemId;
    $('bwReviewWatched').checked = false;
    $('bwReferenceWatched').checked = false;
    onClearJob();
    renderSidebar();
    renderReviewBar();
    const item = currentItem();
    if (!item) return;

    const url = new URL(window.location.href);
    url.searchParams.set('batch', batch.batch_id);
    if (item.job_id) url.searchParams.set('job', item.job_id);
    else url.searchParams.delete('job');
    window.history.replaceState({}, '', url.toString());

    const emptyEl = $('bwEmptyStage');
    if (!item.job_id) {
      emptyEl.hidden = false;
      emptyEl.textContent = item.error
        ? `这个角色处理失败了：${item.error}\n下一步：回到对话说明这一情况，重新处理后，再回到这里点「刷新进度」查看。`
        : '该角色尚未完成分层预览，请稍候，或回对话继续推进本批次。';
      return;
    }
    const selection = captureSelection(item.job_id);
    emptyEl.hidden = false;
    emptyEl.textContent = '正在载入角色预览…';
    try {
      const job = await request(`/api/jobs/${encodeURIComponent(item.job_id)}`);
      if (!selection.isCurrent() || job.job_id !== item.job_id) return;
      if (job.canvas_mode && job.canvas_preview_html) {
        emptyEl.hidden = true;
        await onSelectJob(job);
      } else {
        emptyEl.hidden = false;
        emptyEl.textContent = `当前任务状态：${job.status}（尚未生成实时分层预览，等待分层完成后自动可用）`;
        onClearJob();
      }
    } catch (err) {
      if (!selection.isCurrent()) return;
      emptyEl.hidden = false;
      emptyEl.textContent = `加载角色预览失败：${err.message}\n下一步：点上方「刷新进度」重试；仍不行就回对话反馈这条错误。`;
      onClearJob();
    } finally {
      if (selection.isCurrent()) renderReviewBar();
    }
  }

  function jumpNextUnreviewed() {
    if (!batch || !batch.items?.length) return;
    const items = batch.items;
    const curIdx = items.findIndex((it) => it.item_id === activeItemId);
    for (let step = 1; step <= items.length; step++) {
      const cand = items[(curIdx + step) % items.length];
      if (!cand.locked && cand.status !== 'needs_fix' && cand.job_id) {
        selectItem(cand.item_id);
        return;
      }
    }
  }

  async function refreshBatch(preserveSelection = true) {
    if (!batch) return;
    const batchId = batch.batch_id;
    const next = await request(`/api/batches/${encodeURIComponent(batchId)}`);
    if (batch?.batch_id !== batchId) return;
    const prevJobId = currentItem()?.job_id;
    batch = next;
    renderHeader();
    hydrateExportForm();
    renderSidebar();
    if (preserveSelection && activeItemId) {
      if (prevJobId !== currentItem()?.job_id) await selectItem(activeItemId);
      renderReviewBar();
    }
    if (batch.export_progress && batch.export_progress.running && !exportPollTimer) {
      exportPollTimer = window.setInterval(async () => {
        try {
          await refreshBatch(true);
          if (!batch.export_progress || !batch.export_progress.running) {
            stopPoll();
          }
        } catch (_e) {
          stopPoll();
        }
      }, 1200);
    }
  }

  async function openBatch(batchId, initialJobId = null) {
    stopPoll();
    const epoch = ++selectionEpoch;
    activeItemId = null;
    onClearJob();
    const next = await request(`/api/batches/${encodeURIComponent(batchId)}`);
    if (epoch !== selectionEpoch) return;
    batch = next;
    document.body.classList.add('batch-mode');
    shell.hidden = false;
    if (canvasWorkbenchEl && canvasWorkbenchEl.parentNode !== mainSlot) {
      mainSlot.appendChild(canvasWorkbenchEl);
    }
    renderHeader();
    hydrateExportForm();
    renderSidebar();

    const items = batch.items || [];
    let chosen = null;
    if (initialJobId) {
      chosen = items.find((it) => it.job_id === initialJobId);
    }
    if (!chosen) {
      chosen = items.find((it) => !it.locked && it.job_id) || items[0] || null;
    }
    if (chosen) {
      await selectItem(chosen.item_id);
    } else {
      renderReviewBar();
    }
    if (batch?.batch_id === batchId && batch.export_progress?.running) {
      await refreshBatch(true);
    }
  }

  function closeBatch() {
    stopPoll();
    ++selectionEpoch;
    onClearJob();
    batch = null;
    activeItemId = null;
    document.body.classList.remove('batch-mode');
    shell.hidden = true;
    if (canvasWorkbenchEl && originalParent && canvasWorkbenchEl.parentNode !== originalParent) {
      originalParent.insertBefore(canvasWorkbenchEl, originalNext);
    }
  }

  // Bind UI events once
  for (const btn of document.querySelectorAll('.bw-filter-btn')) {
    btn.onclick = () => {
      filterKey = btn.dataset.filter || 'all';
      for (const b of document.querySelectorAll('.bw-filter-btn')) {
        b.classList.toggle('active', b === btn);
      }
      renderSidebar();
    };
  }

  $('bwToggleExportPanel').onclick = () => {
    const panel = $('bwExportPanel');
    panel.hidden = !panel.hidden;
  };

  $('bwSizePreset').onchange = () => {
    $('bwCustomSizeWrap').hidden = $('bwSizePreset').value !== 'custom';
  };

  $('bwSaveProfile').onclick = async () => {
    if (!batch) return;
    try {
      busyAction = true;
      renderExportStatus();
      batch = await request(`/api/batches/${encodeURIComponent(batch.batch_id)}/profile`, {
        method: 'POST',
        body: JSON.stringify(readExportForm()),
      });
      renderHeader();
      hydrateExportForm();
      $('bwExportStatus').textContent = '统一导出规格已保存（后续导出自动沿用）。';
    } catch (err) {
      $('bwExportStatus').textContent = `保存规格失败：${err.message}。下一步：检查填写后重试，仍不行就把这条错误发回对话处理。`;
      showActionFailure(`保存规格失败：${err.message}`);
    } finally {
      busyAction = false;
      renderExportStatus();
    }
  };

  $('bwRunExport').onclick = async () => {
    if (!batch) return;
    try {
      busyAction = true;
      renderExportStatus();
      const prof = readExportForm();
      await request(`/api/batches/${encodeURIComponent(batch.batch_id)}/profile`, {
        method: 'POST',
        body: JSON.stringify(prof),
      });
      await request(`/api/batches/${encodeURIComponent(batch.batch_id)}/export`, {
        method: 'POST',
        body: JSON.stringify({ async: true, export_profile: prof, output_dir: prof.output_dir }),
      });
      await refreshBatch(true);
    } catch (err) {
      $('bwExportStatus').textContent = `启动批量导出失败：${err.message}。下一步：确认导出规格填写无误后重试，仍不行就把这条错误发回对话处理。`;
      showActionFailure(`启动批量导出失败：${err.message}`);
    } finally {
      busyAction = false;
      renderExportStatus();
    }
  };

  function showActionFailure(text) {
    const alert = $('bwLockAlert');
    if (!alert) return;
    alert.hidden = !text;
    alert.textContent = text || '';
  }

  $('bwReviewWatched').onchange = $('bwReferenceWatched').onchange = updateLockAvailability;

  $('bwBtnLock').onclick = async () => {
    const item = currentItem();
    if (!batch || !item || $('bwBtnLock').disabled) return;
    const selection = captureSelection(item.job_id);
    const watched = $('bwReviewWatched').checked;
    const compared = $('bwReferenceWatched').checked;
    let failure = null;
    const alert = $('bwLockAlert');
    if (alert) alert.hidden = true;
    try {
      pendingNotice = '正在保存并记录验收…';
      busyAction = true;
      preserveWatch = true;
      renderReviewBar();
      const saved = prepareLock ? await prepareLock() : null;
      if (!selection.isCurrent()) {
        failure = new Error('当前角色已经切换，验收没有提交。请重新勾选后再试。');
        return;
      }
      $('bwReviewWatched').checked = watched;
      $('bwReferenceWatched').checked = compared;
      const current = currentItem() || item;
      const version = Number.isInteger(saved?.rig_build_count) ? saved.rig_build_count : current.rig_build_count;
      if (!Number.isInteger(version)) {
        failure = new Error('预览还没准备好：等画面出来并看过之后，再点「通过验收」。');
        return;
      }
      const next = await request(
        `/api/batches/${encodeURIComponent(batch.batch_id)}/items/${encodeURIComponent(current.item_id)}/lock`,
        { method: 'POST', body: JSON.stringify({
          full_loop_observed: watched, original_and_modules_viewed: watched,
          reference_comparison_observed: compared, expected_job_id: current.job_id,
          expected_rig_version: version,
          human_override: machineRed(current) && current.recheck_done === true }) }
      );
      if (batch?.batch_id !== selection.batchId) return;
      batch = next;
      renderHeader();
      renderSidebar();
      renderReviewBar();
      if (selection.isCurrent()) await selectItem(item.item_id);
    } catch (err) {
      failure = err;
    } finally {
      busyAction = false;
      preserveWatch = false;
      pendingNotice = failure ? `验收失败：${failure.message}` : '';
      renderReviewBar();
      renderExportStatus();
      if (alert) {
        alert.hidden = !failure;
        alert.textContent = failure ? `验收失败：${failure.message}` : '';
      }
      if (failure && selection.isCurrent()) {
        $('bwActiveSummary').textContent = `验收失败：${failure.message}`;
      }
    }
  };

  $('bwBtnUnlock').onclick = async () => {
    const item = currentItem();
    if (!batch || !item) return;
    const selection = captureSelection(item.job_id);
    let failure = null;
    try {
      busyAction = true;
      renderReviewBar();
      const next = await request(
        `/api/batches/${encodeURIComponent(batch.batch_id)}/items/${encodeURIComponent(item.item_id)}/unlock`,
        { method: 'POST', body: '{}' }
      );
      if (batch?.batch_id !== selection.batchId) return;
      batch = next;
      renderHeader();
      renderSidebar();
      renderReviewBar();
      if (selection.isCurrent()) await selectItem(item.item_id);
    } catch (err) {
      failure = err;
    } finally {
      busyAction = false;
      renderReviewBar();
      renderExportStatus();
      if (failure && selection.isCurrent()) {
        $('bwActiveSummary').textContent = `解锁失败：${failure.message}`;
        showActionFailure(`解锁失败：${failure.message}`);
      } else showActionFailure('');
    }
  };

  $('bwBtnReject').onclick = async () => {
    const item = currentItem();
    if (!batch || !item) return;
    const note = $('bwFixNoteInput').value.trim();
    if (!note) {
      $('bwActiveSummary').textContent = '请先输入一句修改说明（例如：右脚底有灰边 / 后衣摆露底），再点「打回待修」。';
      $('bwFixNoteInput').focus();
      return;
    }
    try {
      busyAction = true;
      renderReviewBar();
      batch = await request(
        `/api/batches/${encodeURIComponent(batch.batch_id)}/items/${encodeURIComponent(item.item_id)}/reject`,
        { method: 'POST', body: JSON.stringify({ fix_note: note }) }
      );
      renderHeader();
      renderSidebar();
      renderReviewBar();
    } catch (err) {
      $('bwActiveSummary').textContent = `打回失败：${err.message}`;
      showActionFailure(`打回失败：${err.message}`);
    } finally {
      busyAction = false;
      renderReviewBar();
      renderExportStatus();
    }
  };

  $('bwBtnNext').onclick = jumpNextUnreviewed;
  $('bwBtnRefresh').onclick = () => refreshBatch(true);

  return {
    openBatch,
    closeBatch,
    isActive: () => !!batch,
    isSelectedJob: jobId => currentItem()?.job_id === jobId,
    captureSelection,
    acceptSavedPreview,
    refreshBatch,
    refreshPreviewState: updateLockAvailability,
    debugState() {
      const item = currentItem();
      return {
        loadedPreview: loadedPreview(),
        previewVersion: item ? previewVersion(item) : null,
        item: item ? {
          job_id: item.job_id,
          rig_build_count: item.rig_build_count,
          canvas_revision: item.canvas_revision,
          traffic_light: item.traffic_light,
        } : null,
      };
    },
  };
}
