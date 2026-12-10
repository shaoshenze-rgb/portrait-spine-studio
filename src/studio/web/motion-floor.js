export function motionFloorLines(report, humanPreview) {
  if (humanPreview) {
    const details = report ? motionFloorLines(report).slice(1) : [];
    return [...new Set([...(humanPreview.warnings || []), ...details])].map(line => '提示：' + line);
  }
  if (!report) return ['本版尚无动作底线体检记录'];
  const lines = [report.status === 'pass' ? '动作底线通过，待用户审核' : '动作底线未通过'];
  if (report.independent_motion_groups) {
    const groups = report.independent_motion_groups;
    lines.push(`独立运动组 ${groups.count}，必要模块独立覆盖 ${groups.credited_count}/${groups.required_count}`);
  }
  for (const [key, item] of Object.entries(report.categories ?? {})) {
    if (item.status === 'not_applicable') {
      lines.push(item.label + '：不适用 · ' + item.reason);
      continue;
    }
    const modules = (report.modules ?? []).filter(module => module.category === key);
    const measure = modules.map(module => {
      const suffix = module.angle_peak_to_peak_deg == null ? '未测到' : module.angle_peak_to_peak_deg + '° / ' + module.tip_peak_from_rest_height_pct + '% 身高';
      return module.id + ' ' + suffix;
    });
    const limits = item.angle_floor_deg == null ? '实际在动，健康幅度至少 80%' : '下限 ' + item.angle_floor_deg + '° / ' + item.displacement_floor_height_pct + '% 身高';
    lines.push(item.label + '：在动 ' + item.moving_modules + '，达标 ' + item.qualified_modules + '/' + item.minimum_moving_modules + ' · ' + limits + (measure.length ? ' · ' + measure.join('；') : '') + (item.reason ? ' · ' + item.reason : ''));
  }
  for (const item of report.substitutions ?? []) lines.push(item.part + '：' + item.reason + ' · ' + (item.status === 'pass' ? '达标' : '未达标'));
  for (const issue of report.issues ?? []) {
    if (issue.code === 'required_motion_structure_missing') lines.push('必需动作结构未齐：' + issue.part);
    if (issue.code === 'original_rest_composite_changed') lines.push('静帧与原画不同：最大差 ' + issue.maxRGBA);
    if (issue.code === 'two_hand_grip_separated') lines.push('双手和武器未能保持同一刚体运动');
    if (issue.code === 'invalid_grip_contract') lines.push(issue.detail);
  }
  return lines;
}

export function signoffBlockReason({dirty, locked, watched, needsComparison, comparisonWatched, failedGates = []}) {
  if (locked) return '已锁定';
  if (dirty) return '先保存烘焙';
  if (!watched) return '请先确认已观看完整循环';
  if (needsComparison && !comparisonWatched) return '请先确认已观看官网并排视频';
  if (failedGates.length) return '未通过：' + failedGates.join('、');
  return '';
}

export function gateStatusLabel(key, value, unmeasuredGates) {
  if (value === true) return '通过';
  if (value === false) return '未通过';
  return (unmeasuredGates || []).includes(key) ? '尚未测量，签收时复测' : '待人工复核';
}

export function visibleReviewNotes(humanPreview, diagnostics) {
  const lines = [];
  const add = (line) => {
    const text = typeof line === 'string' ? line.trim() : '';
    if (text && !lines.includes(text)) lines.push(text);
  };
  for (const line of humanPreview?.warnings || []) add(line);
  if (diagnostics?.review_policy === 'p4-pending-review') {
    for (const line of diagnostics.review_warnings || []) add(line);
  }
  return lines;
}

export function batchStopLabels(summary) {
  if (!summary) return { count: '', pause: '' };
  const { hard_gate_failure_count: count, hard_gate_failure_limit: limit } = summary;
  if (Number.isInteger(count) && Number.isInteger(limit)) {
    return { count: '硬门失败 ' + count + ' 张（上限 ' + limit + ' 张）',
      pause: summary.halt_standard_pass ? '硬门失败超过 ' + limit + ' 张，流程暂停' : '' };
  }
  return { count: '', pause: summary.halt_standard_pass ? '超过半数，标准流程暂停' : '' };
}
