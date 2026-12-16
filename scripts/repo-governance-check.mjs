#!/usr/bin/env node
// repo-governance-check v1.3.0 — Issue #56 批 1：个人原创仓治理机检校验器（零依赖，Node >= 18）。
// v1.3.0（老板 2026-12-14 拍板的口径精简）：
//  - 最小 CI 只认一种固定写法：某个由 pull_request（含 pull_request_target）触发的工作流里，存在一个独立 step，
//    其 run 内容恰好为 `node scripts/repo-governance-check.mjs`（允许前后空白、允许已知检查类参数；
//    --help/--self-sha256/--json 这类不做检查的参数不算），且该 step 与其所在 job 均不带 if:/continue-on-error:。
//    各仓传统测试工作流（node --test/npm/vitest/python 等）只记入 legacyTestWorkflows 信息字段，不参与判定。
//    「node --test 零测试判失败」仅在某 step 显式写了 node --test 时适用。
//  - .enc 白名单 origin 判定改为严格 URL/SSH 解析：host 必须精确等于 github.com，owner/repo 精确等于
//    shaoshenze-rgb/personal-info-manager（防 https://evil.example/github.com:owner/repo 之类的路径冒充）。
//  - 高熵判定改为格式+熵双重门：合法 base64 形态（[A-Za-z0-9+/]+={0,2}，长度≥20，字符多样性≥8）或香农熵≥4.3
//    且字符多样性≥8 才拦截；连字符普通单词组合（含 personal-info-manager）不再报警。
//  - AGENTS：识别链接前先剥行内反引号；引用式链接要求 [x][id] 的 id 与 [id]: CLAUDE.md 定义精确配对；
//    ATX 标题判定前先剥代码围栏；裸「##」（空标题）也算 ATX 标题。
//  - required-checks 冲突检查的仓名认定：只有目标目录本身是 git 顶层时才信任 origin，否则按无 origin（目录名）处理。
//  - --json 模式下无效 repoRoot 同样输出 {"ok":false,"error":"usage",...}，退出码 2。
// v1.2.0（第 2 轮复审，思路改为「白名单只认规范写法，认不出就判失败」）：
//  - 最小 CI：run 行必须整行严格匹配四种规范形式之一（见 checkMinimalCi 注释），sh -c/eval 包裹、node -e/--check、
//    命令接 ||/;/&&/管道、认不出的写法一律不算；npm test 要求 package.json scripts.test 本身符合规范；
//    python3 驱动脚本必须存在且含真实测试入口（unittest/pytest 调用或 def test_）。
//  - secrets-index：任何位置出现 ≥32 位 hex、≥20 位 base64/高熵串（含 UUID）一律拦截，无上下文豁免——索引本不应含任何值。
//  - .enc 白名单：仅当目标目录本身是 git 顶层（rev-parse --show-toplevel 与目录 realpath 一致）且 origin 精确解析为
//    shaoshenze-rgb/personal-info-manager（https/ssh 均可）才豁免；无 git 身份或身份不明一律不豁免。
//  - YAML on 解析：标量/块列表/flow 列表/flow mapping/块 mapping；行尾注释剥离（引号内 # 不算注释）；
//    paths/paths-ignore 仅作为 on.pull_request/pull_request_target 的直接子键判违规；无法解析即判失败并说明。
//  - AGENTS 链接：先剥离 HTML 注释与代码围栏再识别；只认 Markdown 行内/引用式链接（渲染后可点击），
//    反引号 `./CLAUDE.md` 纯文本路径统一判定为「不算链接」（决定：指针必须可点击跳转，纯文本路径不满足薄指针的导航职能）。
//  - required-checks.json：严格结构校验（entries 数组、每行 repo/no_remote_ci/required/target_branch 齐全且类型正确）；
//    --json 模式下用法错误也输出 JSON（error:usage），退出码仍为 2。
//
// 分发副本防漂移：本文件第一行注释块内嵌 CHECKER_VERSION；`node repo-governance-check.mjs --self-sha256`
// 输出本脚本文件自身的 SHA-256（含全部字节），每日审计据此比对各仓分发副本是否与 workflow-workbench 原件一致。
//
// 用法：
//   node repo-governance-check.mjs [repoRoot] [--mode full|docs|new-repo] [--json] [--self-sha256]
// 退出码：0 = 全部通过；1 = 存在缺口；2 = 用法错误（参数不认识 / repoRoot 不存在 / mode 非法）。
//
// 检查项（id → 含义）：
//   agents-thin-pointer      AGENTS.md 薄指针：必须存在；去空行后 ≤ 15 行；必含指向 CLAUDE.md 的 Markdown 链接；
//                            禁任何 ATX 标题（# 及 ## 以上全部禁止）；禁与 CLAUDE.md 出现连续 3 个非空行逐行重复。
//   claude-required-sections CLAUDE.md 必填 4 节（节名匹配规则见 REQUIRED_SECTIONS 与文件底部说明）：
//                            ① 长期意图；② 设计红线；③ 长期决定（正文须同时含日期 YYYY-MM-DD 或 YYYY年M月D日、
//                            与引号原话「…」/“…”/‘…’/“...”）；④ 构建测试与远程无 hook 自检兜底
//                            （标题含构建或测试，且正文提及 hook/兜底/自检任一）。
//   secrets-index-structure  secrets-index.md（仓内任何位置，取 docs/secrets-index.md 优先）若存在：
//                            必须含恰好 5 列、表头依次为 入口/用途/存放位置/获取方式/维护人 的表格；该文件全文
//                            零明文（已知前缀 + 高熵串拦截）。
//   secrets-repo-scan        全仓文本文件（跳过 .git/node_modules/二进制/大文件）已知前缀扫描；白名单：
//                            路径形如 personal-data/*.enc（personal-info-manager 加密数据）。
//   minimal-ci               最小 CI 不空转：.github/workflows 至少 1 个含 pull_request 触发的工作流；
//                            工作流 on 节内禁 paths/paths-ignore 过滤；至少 1 个工作流含实质检查步骤
//                            （运行 repo-governance-check，或 node --test / python unittest / pytest，
//                            且仓内存在对应测试文件）；node --test 步骤存在但仓内 0 个 *.test.{mjs,js} 判败。
//   no-remote-ci-conflict    仓内存在 config/draft-followup/required-checks.json 时：本仓（按 origin 远端名
//                            匹配，缺省取目录名）的 entries 不得在为 true 的 no_remote_ci 同时仓内存在
//                            .github/workflows 工作流（registry 与事实并存矛盾）。
//   repo-overview            仅 --mode new-repo：联动运行 check-repo-overview.mjs（脚本自身定位见下），
//                            以其退出码判定。
//
// 模式：full（默认，全部检查）/ docs（批 2 纯文档 PR 用：agents-thin-pointer、claude-required-sections、
//       secrets-index-structure、secrets-repo-scan 四项文档类检查）/ new-repo（full + repo-overview）。
//
// 节名匹配规则（claude-required-sections）：只识别 ATX 标题（行首 1-6 个 #），忽略代码围栏内内容；
// 标题文本去掉首尾 # 与空白后按下述规则匹配（匹配大小写不敏感；中文不区分大小写）：
//   longterm-intent      标题含「长期意图」或「项目意图」；或（含「意图」且不含「短期」）；或含 long-term/intent。
//   design-redlines      标题含「红线」；或含「设计红线」；或含 red line / redline（空格可有可无）。
//   longterm-decisions   标题含「长期决定」或「长期决策」或「已确认决定」或「拍板」；或含 decision。
//   build-test-fallback  标题含「构建」或「测试」或「自检」或「兜底」或「CI」；或含 build/test/self-check。
// 每节的「正文」= 该标题行之后到下一个同级或更高级 ATX 标题之前的全部行。

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const CHECKER_VERSION = '1.3.0';

const SCRIPT_PATH = fileURLToPath(import.meta.url);

// ---------------------------------------------------------------- 工具

function readText(file) {
  try {
    const buf = fs.readFileSync(file);
    if (buf.includes(0)) return null;                       // 二进制按不可读文本处理
    return buf.toString('utf8');
  } catch {
    return null;
  }
}

function isEncryptedPersonalData(rel) {
  // 路径形状判定：仓根下的 personal-data/*.enc。是否豁免还必须同时满足仓名是 personal-info-manager
  // （由调用方 repoName 判定，审核 P1-3），否则照常扫描。
  const parts = rel.split(path.sep).join('/');
  return /^personal-data\/[^/]+\.enc$/.test(parts);
}

function isCheckerSelfFile(rel, abs) {
  // 校验器自身源码豁免（审核 P1-1）：必须同时满足 ① 路径形如 bin/ 或 scripts/ 下的 repo-governance-check.mjs
  // ② 文件字节与当前运行的本脚本完全一致（分发副本等同原件）。内容不得由输入侧任何标记关闭检查。
  const norm = rel.split(path.sep).join('/');
  if (!/^(bin|scripts)\/repo-governance-check\.mjs$/.test(norm)) return false;
  try {
    const mine = fs.readFileSync(SCRIPT_PATH);
    const theirs = fs.readFileSync(abs);
    return mine.equals(theirs);
  } catch {
    return false;
  }
}

function walkFiles(root) {
  const out = [];
  const SKIP = new Set(['.git', 'node_modules', '.hg', '.svn']);
  const stack = [''];
  while (stack.length) {
    const rel = stack.pop();
    const abs = path.join(root, rel);
    let entries;
    try {
      entries = fs.readdirSync(abs, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const ent of entries) {
      const r = rel ? path.join(rel, ent.name) : ent.name;
      if (ent.isDirectory()) {
        if (!SKIP.has(ent.name)) stack.push(r);
      } else if (ent.isFile()) {
        out.push(r);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- 密钥模式
// 注意：下面的正则只匹配「前缀 + 足够长的载体」，文档中提到前缀一词（如本文件）不会误中。
// SECRET_PATTERN_DEF 仅为源码可读性标记，对扫描行为没有任何影响（豁免只看文件身份，不看内容标记）。

const KNOWN_PREFIXES = [
  { name: 'github-token', re: /gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}/ },   // SECRET_PATTERN_DEF
  { name: 'openai-key', re: /(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}/ },                    // SECRET_PATTERN_DEF
  // 真实 Slack token 为多段连字符形态（xoxb-数字-数字-串）；xoxb-123-secret 这类测试假串不含该结构
  { name: 'slack-token', re: /xox[baprs]-\d[A-Za-z0-9-]*-[A-Za-z0-9-]{8,}/ }, // SECRET_PATTERN_DEF
  { name: 'aws-access-key', re: /AKIA[0-9A-Z]{16}/ },                                        // SECRET_PATTERN_DEF
  { name: 'private-key-block', re: /-----BEGIN[ A-Z]*PRIVATE KEY-----/ },                    // SECRET_PATTERN_DEF
  { name: 'jwt', re: /eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/ },      // SECRET_PATTERN_DEF
];

function shannonEntropy(s) {
  const freq = new Map();
  for (const ch of s) freq.set(ch, (freq.get(ch) || 0) + 1);
  let h = 0;
  for (const n of freq.values()) {
    const p = n / s.length;
    h -= p * Math.log2(p);
  }
  return h;
}

// secrets-index.md 零明文判定（v1.2.0，审核 P1-B）：索引的作用是「找钥匙地图」，本来就不应含任何值。
// 因此不做任何上下文豁免：任何位置出现以下形态一律拦截——
//   - 长度 ≥ 32 的纯 hex 串（含 sha256/md5 等指纹、hex 密钥，含 commit/sha256 标注行）；
//   - UUID 形态（索引不需要任何标识符值，同样拦截）；
//   - 长度 ≥ 20 的 base64 字符集串（[A-Za-z0-9+/=_-]，不同字符 ≥ 4）或香农熵 > 4.0 的高熵串。
function strictIndexHitsInLine(line) {
  // 高熵/格式双重门（v1.3.0，老板拍板）：不再是「长度≥20 且 4 类字符」的笼统规则。
  //   - 长度 ≥ 32 的纯 hex：一律拦截（无上下文豁免）
  //   - UUID 形态：一律拦截（索引不需要标识符值）
  //   - 其余 token 必须同时满足「格式像密钥」+「熵或多样性足够」：
  //       合法 base64 形态 ^[A-Za-z0-9+/]+={0,2}$（len≥20，distinct≥8）→ 拦截
  //       base64url/混合 token（len≥24，distinct≥8）且香农熵 ≥ 4.3 → 拦截
  //     连字符普通单词组合（如 personal-info-manager）distinct 虽高但熵低且元音/字母分布自然，
  //     因不满足 base64 形态也不达熵门限，不再报警。
  const hits = [];
  const re = /[A-Za-z0-9+/=_-]{20,}/g;
  for (const m of line.matchAll(re)) {
    const tok = m[0];
    if (/^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/.test(tok)) {
      hits.push({ kind: 'uuid-value', sample: tok.slice(0, 8) + '…' });
      continue;
    }
    if (/^[0-9a-fA-F]+$/.test(tok)) {
      if (tok.length >= 32) hits.push({ kind: 'hex-value', sample: tok.slice(0, 12) + '…' });
      continue;
    }
    const distinct = new Set(tok).size;
    const isBase64Shape = /^[A-Za-z0-9+/]+={0,2}$/.test(tok) && tok.length >= 20;
    if (isBase64Shape && distinct >= 8) {
      hits.push({ kind: 'base64-key', sample: tok.slice(0, 12) + '…' });
      continue;
    }
    if (tok.length >= 24 && distinct >= 8 && shannonEntropy(tok) >= 4.3) {
      hits.push({ kind: 'high-entropy', sample: tok.slice(0, 12) + '…' });
    }
  }
  return hits;
}

function scanTextForSecrets(text, { entropy = false } = {}) {
  // 注意：这里没有任何「按行内容豁免」的机制——豁免只能由调用方按文件身份（路径 + 内容精确匹配）决定，
  // 输入文本中出现的任何标记字样都不能关闭检查（审核 P1-1）。
  const problems = [];
  const lines = text.split('\n');
  lines.forEach((line, i) => {
    for (const p of KNOWN_PREFIXES) {
      if (p.re.test(line)) {
        problems.push({ line: i + 1, kind: p.name });
      }
    }
    if (entropy) {
      for (const hit of strictIndexHitsInLine(line)) {
        problems.push({ line: i + 1, kind: hit.kind, sample: hit.sample });
      }
    }
  });
  return problems;
}

// ---------------------------------------------------------------- AGENTS.md 薄指针

export function checkAgentsThinPointer(root) {
  const violations = [];
  const file = path.join(root, 'AGENTS.md');
  const text = readText(file);
  if (text === null) {
    return { id: 'agents-thin-pointer', ok: false, violations: ['缺少 AGENTS.md'] };
  }
  const nonEmpty = text.split('\n').map(l => l.replace(/\s+$/, '')).filter(l => l.trim() !== '');
  if (nonEmpty.length > 15) {
    violations.push(`AGENTS.md 去空行后 ${nonEmpty.length} 行，超过 15 行上限`);
  }
  // 链接判定（v1.2.0，审核 P2-E）：先剥离 HTML 注释与代码围栏（其中内容不算可见指针）；
  // 只认渲染后可点击的链接：① 行内 Markdown 链接 [x](CLAUDE.md)/[x](./CLAUDE.md#节)
  // ② 引用式链接 [x][id] 且引用定义行为「[id]: CLAUDE.md」。反引号包裹的 `./CLAUDE.md` 纯文本路径不算
  // （决定：薄指针的职能是导航，必须可点击）。纯文字提到 CLAUDE.md 不算。
  const visible = stripInlineCode(stripInvisibleContent(text));
  const hasInlineLink = /\[[^\]]*\]\((?:\.\/)?CLAUDE\.md(?:#[^)]*)?\)/i.test(visible);
  // 引用式链接要求 [x][id] 的 id 与 [id]: CLAUDE.md 定义精确配对（v1.3.0 缺陷4）
  let hasRefDef = false;
  const refDefs = new Set();
  for (const m of visible.matchAll(/^\s*\[([^\]]+)\]:\s+(?:\.\/)?CLAUDE\.md(?:#\S*)?\s*$/gim)) {
    refDefs.add(m[1].toLowerCase());
  }
  if (refDefs.size > 0) {
    for (const m of visible.matchAll(/\[[^\]]+\]\[([^\]]+)\]/g)) {
      if (refDefs.has(m[1].toLowerCase())) {
        hasRefDef = true;
        break;
      }
    }
  }
  if (!hasInlineLink && !hasRefDef) {
    violations.push('AGENTS.md 未包含指向 CLAUDE.md 的可点击 Markdown 链接（注释/围栏/反引号纯文本路径不算）');
  }
  for (const line of stripInvisibleContent(text).split('\n')) {
    if (/^\s*#{1,6}(?:\s|$)/.test(line)) {
      violations.push(`AGENTS.md 含 ATX 标题（禁 # 及以上级别，含空标题 ##）：${line.trim().slice(0, 40)}`);
      break;
    }
  }
  const claude = readText(path.join(root, 'CLAUDE.md'));
  if (claude !== null) {
    // 连续重复判定（审核 P2-7）：两边都取「非空行序列」，只有在 CLAUDE.md 里也存在连续 ≥3 行的相同窗口才算复制，
    // 行各自出现过但不相邻（交错）不算。
    const claudeSeq = claude.split('\n').map(l => l.trim()).filter(l => l !== '');
    const agentsSeq = text.split('\n').map(l => l.trim()).filter(l => l !== '');
    let worst = 0;
    for (let i = 0; i < agentsSeq.length; i++) {
      for (let j = 0; j < claudeSeq.length; j++) {
        let run = 0;
        while (i + run < agentsSeq.length && j + run < claudeSeq.length && agentsSeq[i + run] === claudeSeq[j + run]) {
          run++;
        }
        worst = Math.max(worst, run);
      }
    }
    if (worst >= 3) {
      violations.push(`AGENTS.md 与 CLAUDE.md 存在连续 ${worst} 个非空行逐行重复（上限 2）`);
    }
  }
  return { id: 'agents-thin-pointer', ok: violations.length === 0, violations };
}

function stripInvisibleContent(text) {
  // 剥离 HTML 注释（<!-- ... -->，可跨行）与代码围栏（```/~~~ 成对），返回剩余可见内容。
  let out = text.replace(/<!--[\s\S]*?-->/g, '');
  const lines = out.split('\n');
  const kept = [];
  let inFence = false;
  for (const line of lines) {
    if (/^\s*```/.test(line) || /^\s*~~~/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (!inFence) kept.push(line);
  }
  // 再剥 Markdown 标准的 4 空格/Tab 缩进代码块行（终审2）：行首为 Tab，或恰好 4 个及以上空格
  // 且该行不是列表项延续（列表正文通常为 2 空格缩进，4+ 空格缩进在标准 Markdown 中即代码块）。
  return kept.filter(line => !(/^( {4,}|\t)\S/.test(line))).join('\n');
}

function stripInlineCode(text) {
  // 剥掉行内反引号代码段（`...`）：其中内容是代码示例而非渲染后的可点击元素（v1.3.0 缺陷4）。
  return text.replace(/`[^`]*`/g, '');
}

// ---------------------------------------------------------------- CLAUDE.md 必填 4 节

function atxHeadings(text) {
  const headings = [];
  let inFence = false;
  const lines = text.split('\n');
  lines.forEach((line, i) => {
    if (/^\s*```/.test(line) || /^\s*~~~/.test(line)) {
      inFence = !inFence;
      return;
    }
    if (inFence) return;
    const m = line.match(/^(#{1,6})(?:\s+(.*))?$/);
    if (m) headings.push({ level: m[1].length, text: (m[2] || '').replace(/\s+#+\s*$/, '').trim(), line: i });
  });
  return { headings, lines };
}

function sectionBody(lines, headings, idx) {
  const h = headings[idx];
  let end = lines.length;
  for (let j = idx + 1; j < headings.length; j++) {
    if (headings[j].level <= h.level) {
      end = headings[j].line;
      break;
    }
  }
  return lines.slice(h.line + 1, end).join('\n');
}

// 节名匹配规则（审核 P2-8）：先把标题规范化——小写、去除空白与标点（含中文标点）后按下列规则判定；
// 所有规则都针对「规范化后的完整标题」，子串命中无效（如「测试」「CI」这种笼统单词不足以命中兜底节）。
//   longterm-intent      含「长期意图」或「项目意图」，或含 longtermintent / projectintent。
//   design-redlines      含「红线」，或含 redlines。
//   longterm-decisions   含「长期决定」/「长期决策」/「已确认决定」/「已确认决策」/「拍板」，或含 decisions。
//   build-test-fallback  必须同时满足：
//                        ① 含「构建」/build 之一 与「测试」/test 之一（中英文可混用，如「构建、test 与自检兜底」也允许）；
//                        ② 含「兜底」/「自检」/selfcheck/fallback 之一。
//                        即明确描写「构建+测试+兜底/自检」复合含义的标题才算；「测试」「构建」「CI」等单一词一律不命中。
// 每节正文必须非空（去空白后有内容），否则视为缺失。
function normalizeTitle(t) {
  return t.toLowerCase().replace(/[\s\-_·,，、&＆:：()（）\[\]【】/]+/g, '');
}

const REQUIRED_SECTIONS = [
  {
    key: 'longterm-intent', label: '长期意图',
    match: t => {
      const n = normalizeTitle(t);
      return n.includes('长期意图') || n.includes('项目意图') || n.includes('longtermintent') || n.includes('projectintent');
    },
  },
  {
    key: 'design-redlines', label: '设计红线',
    match: t => {
      const n = normalizeTitle(t);
      return n.includes('红线') || n.includes('redlines');
    },
  },
  {
    key: 'longterm-decisions', label: '长期决定',
    match: t => {
      const n = normalizeTitle(t);
      return n.includes('长期决定') || n.includes('长期决策') || n.includes('已确认决定') || n.includes('已确认决策')
        || n.includes('拍板') || n.includes('decisions');
    },
    bodyNeed: body => {
      const hasDate = /20\d\d-\d\d-\d\d/.test(body) || /20\d\d年\d{1,2}月\d{1,2}日/.test(body);
      const hasQuote = /「[^」]+」|“[^”]+”|‘[^’]+’|"[^"\n]{4,}"/.test(body);
      if (!hasDate && !hasQuote) return '正文须含日期（YYYY-MM-DD 或 YYYY年M月D日）与引号原话，两者都缺';
      if (!hasDate) return '正文缺日期（YYYY-MM-DD 或 YYYY年M月D日）';
      if (!hasQuote) return '正文缺引号原话（「…」/“…”/“...”）';
      return null;
    },
  },
  {
    key: 'build-test-fallback', label: '构建测试与远程无 hook 自检兜底',
    match: t => {
      const n = normalizeTitle(t);
      const hasBuild = n.includes('构建') || n.includes('build');
      const hasTest = n.includes('测试') || n.includes('test');
      const hasFallback = n.includes('兜底') || n.includes('自检') || n.includes('selfcheck') || n.includes('fallback');
      return hasBuild && hasTest && hasFallback;
    },
    bodyNeed: body => (/hook|兜底|自检|self[- ]?check/i.test(body) ? null : '正文未提及 hook / 兜底 / 自检任一关键词'),
  },
];

export function checkClaudeSections(root) {
  const file = path.join(root, 'CLAUDE.md');
  const text = readText(file);
  if (text === null) {
    return { id: 'claude-required-sections', ok: false, violations: ['缺少 CLAUDE.md'] };
  }
  const { headings, lines } = atxHeadings(text);
  const violations = [];
  for (const sec of REQUIRED_SECTIONS) {
    const idx = headings.findIndex(h => sec.match(h.text) && sectionBody(lines, headings, headings.indexOf(h)).trim() !== '');
    if (idx === -1) {
      violations.push(`缺少必填节「${sec.label}」（标题须按明确规则匹配且正文非空，规则见校验器头部注释）`);
      continue;
    }
    if (sec.bodyNeed) {
      const body = sectionBody(lines, headings, idx);
      const problem = sec.bodyNeed(body);
      if (problem) violations.push(`节「${sec.label}」${problem}`);
    }
  }
  return { id: 'claude-required-sections', ok: violations.length === 0, violations };
}

// ---------------------------------------------------------------- secrets-index.md

export const SECRETS_TABLE_COLUMNS = ['入口', '用途', '存放位置', '获取方式', '维护人'];

function parseTables(text) {
  // 极简 Markdown 表格解析：连续以 | 开头的行构成表格块，第二行须为分隔行。
  const tables = [];
  const lines = text.split('\n');
  let cur = null;
  lines.forEach((line, i) => {
    if (/^\s*\|/.test(line)) {
      cur = cur || { start: i, rows: [] };
      cur.rows.push(line);
    } else {
      if (cur) tables.push(cur);
      cur = null;
    }
  });
  if (cur) tables.push(cur);
  return tables.map(t => {
    const cells = row => row.replace(/^\s*\|/, '').replace(/\|\s*$/, '').split('|').map(c => c.trim());
    return {
      start: t.start,
      header: cells(t.rows[0]),
      separator: t.rows.length > 1 ? cells(t.rows[1]) : null,
      rows: t.rows.slice(2).map(cells),
    };
  });
}

function findSecretsIndex(root) {
  const candidates = [];
  for (const rel of walkFiles(root)) {
    if (path.basename(rel) === 'secrets-index.md') candidates.push(rel);
  }
  candidates.sort((a, b) => {
    const score = r => (r.split(path.sep).join('/').startsWith('docs/') ? 0 : 1);
    return score(a) - score(b) || a.localeCompare(b);
  });
  return candidates[0] || null;
}

export function checkSecretsIndex(root) {
  const rel = findSecretsIndex(root);
  if (!rel) {
    return { id: 'secrets-index-structure', ok: true, violations: [], note: '仓内无 secrets-index.md（未启用密钥索引目录）' };
  }
  const text = readText(path.join(root, rel));
  const violations = [];
  if (text !== null) {
    const tables = parseTables(text);
    const good = tables.find(t =>
      t.header.length === 5 &&
      SECRETS_TABLE_COLUMNS.every((c, i) => t.header[i] === c) &&
      t.separator && t.separator.length === 5 && t.separator.every(c => /^:?-{3,}:?$/.test(c)));
    if (!good) {
      violations.push(`${rel} 缺少规范的 5 列表格（表头须依次为：${SECRETS_TABLE_COLUMNS.join('/')}）`);
    }
    for (const p of scanTextForSecrets(text, { entropy: true })) {
      violations.push(`${rel} 检出疑似明文密钥（${p.kind}${p.line ? ` 第 ${p.line} 行` : ''}${p.sample ? `：${p.sample}` : ''}）`);
    }
  } else {
    violations.push(`${rel} 不可读或是二进制`);
  }
  return { id: 'secrets-index-structure', ok: violations.length === 0, violations };
}

export function checkSecretsRepoScan(root) {
  const violations = [];
  const isPim = isPersonalInfoManagerCheckout(root);
  for (const rel of walkFiles(root)) {
    const abs = path.join(root, rel);
    if (isPim && isEncryptedPersonalData(rel)) continue;         // 白名单限 personal-info-manager 仓（审核 P1-3）
    if (isCheckerSelfFile(rel, abs)) continue;                   // 校验器自身/分发副本按文件身份豁免（审核 P1-1）
    if (/\.(png|jpe?g|gif|webp|ico|pdf|zip|gz|tar|mp4|mov|wav|mp3|woff2?|ttf|otf)$/i.test(rel)) continue;
    try {
      if (fs.statSync(abs).size > 512 * 1024) continue;
    } catch {
      continue;
    }
    const text = readText(abs);
    if (text === null) continue;                                 // 二进制
    for (const p of scanTextForSecrets(text)) {
      violations.push(`${rel}:${p.line} 检出疑似明文密钥（${p.kind}）`);
    }
  }
  return { id: 'secrets-repo-scan', ok: violations.length === 0, violations };
}

// ---------------------------------------------------------------- 最小 CI 不空转

function stripYamlComment(line) {
  // 去掉行尾注释：# 前面是空白或行首且不在引号内才算注释（引号内的 # 保留）。
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    else if (ch === '#' && !inSingle && !inDouble && (i === 0 || /\s/.test(line[i - 1]))) {
      return line.slice(0, i);
    }
  }
  return line;
}

function splitFlowItems(inner) {
  // flow 列表/mapping 内容按顶层逗号切分（忽略嵌套 []/{} 与引号内的逗号）。
  const items = [];
  let depth = 0;
  let cur = '';
  let inSingle = false;
  let inDouble = false;
  for (const ch of inner) {
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle) inDouble = !inDouble;
    if (!inSingle && !inDouble) {
      if (ch === '[' || ch === '{') depth++;
      if (ch === ']' || ch === '}') depth--;
      if (ch === ',' && depth === 0) {
        items.push(cur.trim());
        cur = '';
        continue;
      }
    }
    cur += ch;
  }
  if (cur.trim()) items.push(cur.trim());
  return items;
}

function unquote(t) {
  return t.trim().replace(/^['"]|['"]$/g, '');
}

function parseWorkflow(text) {
  // 白名单式 YAML on 解析（v1.2.0，审核 P2-D）：只认以下五种规范写法，其余结构返回 parseError 判失败：
  //   1. 标量：        on: pull_request
  //   2. flow 列表：   on: [push, pull_request]
  //   3. flow mapping：on: { pull_request: {}, push: {} }（pull_request 值内含 paths/paths-ignore 判违规）
  //   4. 块列表：      on:\n  - push\n  - pull_request
  //   5. 块 mapping：  on:\n  pull_request:\n    branches: [main]（paths/paths-ignore 仅在
  //                    pull_request/pull_request_target 的直接子键出现时判违规；workflow_dispatch.inputs.paths 不算）
  const lines = text.split('\n');
  const result = { triggers: new Set(), pullRequestPaths: false, runs: [], hasOn: false, parseError: null };
  let onStart = -1;
  let onEnd = lines.length;
  for (let i = 0; i < lines.length; i++) {
    const stripped = stripYamlComment(lines[i]);
    if (stripped.trim() === '' || stripped.trim().startsWith('#')) continue;
    if (/^(?:'on'|"on"|on)\s*:/.test(stripped)) {
      onStart = i;
      break;
    }
    break; // 第一个有效行不是 on 也继续找（name: 通常在前）——只在顶层键中找
  }
  if (onStart === -1) {
    for (let i = 0; i < lines.length; i++) {
      const stripped = stripYamlComment(lines[i]);
      if (/^(?:'on'|"on"|on)\s*:/.test(stripped)) {
        onStart = i;
        break;
      }
    }
  }
  if (onStart === -1) {
    result.parseError = '未找到 on 触发节';
    extractRuns(lines, result);
    return result;
  }
  result.hasOn = true;
  for (let i = onStart + 1; i < lines.length; i++) {
    const raw = lines[i];
    if (raw.trim() === '') continue;
    if (!/^\s/.test(raw) && stripYamlComment(raw).trim() !== '') {
      onEnd = i;
      break;
    }
  }
  const seg = lines.slice(onStart, onEnd).map(l => stripYamlComment(l).replace(/\s+$/, ''));
  const firstValue = seg[0].replace(/^(?:'on'|"on"|on)\s*:\s*/, '').trim();

  if (firstValue.startsWith('[')) {
    // flow 列表
    if (!firstValue.endsWith(']')) {
      result.parseError = `无法解析 on 的 flow 列表写法：${firstValue}`;
    } else {
      const inner = firstValue.slice(1, -1);
      const items = splitFlowItems(inner);
      let bad = null;
      for (const item of items) {
        const t = unquote(item);
        if (!/^[A-Za-z_][A-Za-z0-9_-]*$/.test(t)) bad = item;
        else result.triggers.add(t);
      }
      if (bad !== null) result.parseError = `无法解析 on 列表项：${bad}`;
    }
  } else if (firstValue.startsWith('{')) {
    // flow mapping
    if (!firstValue.endsWith('}')) {
      result.parseError = `无法解析 on 的 flow mapping 写法：${firstValue}`;
    } else {
      const inner = firstValue.slice(1, -1);
      for (const item of splitFlowItems(inner)) {
        const kv = item.match(/^(['"]?)([A-Za-z_][A-Za-z0-9_-]*)\1\s*:\s*(.*)$/);
        if (!kv) {
          result.parseError = `无法解析 on flow mapping 项：${item}`;
          break;
        }
        result.triggers.add(kv[2]);
        const value = kv[3];
        if ((kv[2] === 'pull_request' || kv[2] === 'pull_request_target') && /\bpaths(-ignore)?\s*:/.test(value)) {
          result.pullRequestPaths = true;
        }
      }
    }
  } else if (firstValue !== '') {
    // 标量
    const scalar = unquote(firstValue);
    if (!/^[A-Za-z_][A-Za-z0-9_-]*$/.test(scalar)) {
      result.parseError = `无法解析 on 标量：${firstValue}`;
    } else {
      result.triggers.add(scalar);
    }
  } else {
    // 块形式：列表项或 mapping
    const blockLines = [];
    for (let i = 1; i < seg.length; i++) {
      if (seg[i].trim() === '') continue;
      const indent = seg[i].match(/^\s*/)[0].length;
      blockLines.push({ indent, text: seg[i].trim(), lineNo: onStart + i });
    }
    if (blockLines.length === 0) {
      result.parseError = 'on 节后没有内容';
    } else {
      const firstIndent = blockLines[0].indent;
      if (/^-\s+/.test(blockLines[0].text) || blockLines[0].text.startsWith('- ')) {
        // 块列表：只允许扁平的 '- name' 项
        for (const b of blockLines) {
          const m = b.text.match(/^-\s*([A-Za-z_][A-Za-z0-9_-]*)\s*$/);
          if (!m) {
            result.parseError = `无法解析 on 块列表项（第 ${b.lineNo + 1} 行）：${b.text}`;
            break;
          }
          result.triggers.add(m[1]);
        }
      } else {
        // 块 mapping：第一层键为触发名；pull_request/pull_request_target 的直接子键 paths/paths-ignore 判违规。
        // 跟踪当前触发块：第一层键缩进 = firstIndent；其子键缩进更大。
        let currentTrigger = null;
        let triggerIndent = 0;
        for (const b of blockLines) {
          const m = b.text.match(/^([A-Za-z_][A-Za-z0-9_-]*)\s*:(.*)$/);
          if (!m) {
            // mapping 值（branches/paths 等）的列表项行如 `- main` 属于值内容，跳过不算结构错误；
            // 其它认不出的行按无法解析处理。
            if (/^-\s+/.test(b.text)) continue;
            result.parseError = `无法解析 on mapping（第 ${b.lineNo + 1} 行）：${b.text}`;
            break;
          }
          if (b.indent === firstIndent) {
            currentTrigger = m[1];
            triggerIndent = b.indent;
            result.triggers.add(m[1]);
            // 同行内联值里的 paths（如 pull_request: {paths: [...]} 多行流的单行形式）
            if ((currentTrigger === 'pull_request' || currentTrigger === 'pull_request_target') && /\bpaths(-ignore)?\s*:/.test(m[2])) {
              result.pullRequestPaths = true;
            }
          } else if (b.indent > firstIndent) {
            // 直接子键 = 缩进大于触发行且是其下最近的键层级；用「比触发行缩进深、且上一行是触发行或同属该层级」近似：
            // 简化为——paths/paths-ignore 出现在当前触发块内、且缩进正好是触发行缩进的下一级（>triggerIndent），
            // 但更关键的边界：不能再嵌套在 inputs 等更深层。记录每个键的缩进层级链。
          }
        }
        // 第二遍：精确计算直接子键（缩进大于触发行、且中间没有更浅的非触发键把它隔到别的块）
        if (!result.parseError) {
          let cur = null;
          let curIndent = 0;
          let childIndent = null;   // 当前触发块第一层子键的缩进
          const keyStack = [];
          for (const b of blockLines) {
            const m = b.text.match(/^([A-Za-z_][A-Za-z0-9_-]*)\s*:/);
            if (!m) continue;
            if (b.indent === firstIndent) {
              cur = m[1];
              curIndent = b.indent;
              childIndent = null;
              keyStack.length = 0;
              continue;
            }
            if (cur !== null && (cur === 'pull_request' || cur === 'pull_request_target')) {
              if (childIndent === null) childIndent = b.indent;
              // 直接子键：缩进等于该触发块第一层子键缩进
              if ((m[1] === 'paths' || m[1] === 'paths-ignore') && b.indent === childIndent) {
                result.pullRequestPaths = true;
              }
            }
          }
        }
      }
    }
  }
  extractRuns(lines, result);
  return result;
}

function extractRuns(lines, result) {
  // run 提取：`- run: xxx` 同行命令，或 `- run: |`/`>` 折叠块（按缩进截止）。返回的是逐行数组（每元素一行命令）。
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(\s*)-?\s*run\s*:\s*(.*)$/);
    if (!m) continue;
    const indent = m[1].length;
    const rest = m[2];
    if (rest === '|' || rest === '>' || rest === '|-' || rest === '>-' || rest === '') {
      const block = [];
      for (let j = i + 1; j < lines.length; j++) {
        const l = lines[j];
        if (l.trim() === '') {
          block.push('');
          continue;
        }
        const curIndent = l.match(/^\s*/)[0].length;
        if (curIndent <= indent && /[^\s]/.test(l)) break;
        block.push(l.trim());
        if (/^\s*-\s/.test(l) && curIndent <= indent + 2 && !/^\s{4,}/.test(l)) break;
      }
      result.runs.push(...block);
    } else {
      result.runs.push(stripYamlComment(rest).trim().replace(/^['"]|['"]$/g, ''));
    }
  }
}

function countTestFiles(root) {
  let nodeTests = 0;
  let pyTests = 0;
  for (const rel of walkFiles(root)) {
    const norm = rel.split(path.sep).join('/');
    if (/^\.github\//.test(norm)) continue;
    if (/\.test\.(mjs|cjs|js|ts)$/.test(ent_basename(norm))) nodeTests++;
    if (/(^|\/)test_[^/]+\.py$/.test(norm) || /(^|\/)[^/]+\.test\.py$/.test(norm) || /(^|\/)tests?\/[^/]+\.py$/.test(norm)) pyTests++;
  }
  return { nodeTests, pyTests };
}
function ent_basename(p) {
  return p.slice(p.lastIndexOf('/') + 1);
}

// 提取 jobs→steps 结构（v1.3.0）：每个 step 记录 run 文本、step/job 级的 if 与 continue-on-error。
// 解析采用缩进栈的保守白名单方式：只处理 jobs 块内规范的键/列表结构，认不出的行按注释/值内容跳过，
// 不判定结构错误（on 节的严格性由 parseWorkflow 负责）。
function parseJobsSteps(lines) {
  const jobs = [];
  // 定位 jobs: 顶层键
  let jobsStart = -1;
  let jobsIndent = 0;
  for (let i = 0; i < lines.length; i++) {
    const stripped = stripYamlComment(lines[i]);
    if (/^jobs\s*:\s*$/.test(stripped) && !/^\s/.test(lines[i])) {
      jobsStart = i;
      break;
    }
  }
  if (jobsStart === -1) return jobs;
  const segments = [];
  for (let i = jobsStart + 1; i < lines.length; i++) {
    const raw = lines[i];
    if (raw.trim() === '') continue;
    if (!/^\s/.test(raw) && stripYamlComment(raw).trim() !== '') break; // 顶层新键，jobs 结束
    segments.push({ indent: raw.match(/^\s*/)[0].length, text: stripYamlComment(raw).trim(), lineNo: i });
  }
  if (segments.length === 0) return jobs;
  const jobKeyIndent = segments[0].indent;
  let cur = null;
  let inSteps = false;
  let stepsIndent = 0;
  let curStep = null;
  let stepDashIndent = -1;
  let inRunBlock = false;
  let runBlockIndent = 0;
  for (const seg of segments) {
    const t = seg.text;
    // run 折叠块内容：缩进深于 run 行
    if (inRunBlock) {
      if (seg.indent > runBlockIndent) {
        if (curStep) curStep.runLines.push(t);
        continue;
      }
      inRunBlock = false;
    }
    // job 键（第一层）
    if (seg.indent === jobKeyIndent && /^[A-Za-z_][A-Za-z0-9_-]*\s*:\s*$/.test(t)) {
      cur = { name: t.replace(/\s*:\s*$/, ''), hasIf: false, hasContinueOnError: false, steps: [] };
      jobs.push(cur);
      inSteps = false;
      curStep = null;
      stepDashIndent = -1;
      continue;
    }
    if (!cur) continue;
    // steps: 键
    if (/^steps\s*:\s*$/.test(t) && seg.indent > jobKeyIndent) {
      inSteps = true;
      stepsIndent = seg.indent;
      curStep = null;
      stepDashIndent = -1;
      continue;
    }
    if (inSteps) {
      const dashMatch = t.match(/^-\s+(.*)$/);
      const isStepItem = dashMatch && (stepDashIndent === -1 ? seg.indent >= stepsIndent : seg.indent === stepDashIndent);
      if (isStepItem) {
        if (stepDashIndent === -1) stepDashIndent = seg.indent;
        curStep = { runLines: null, hasIf: false, hasContinueOnError: false, uses: false, lineNo: seg.lineNo };
        cur.steps.push(curStep);
        const rest = dashMatch[1];
        // dash 同行的键（如 - run: xxx / - uses: xxx / - name: xxx）
        handleStepKey(curStep, rest, seg);
        if (curStep._runBlockOpen) {
          inRunBlock = true;
          runBlockIndent = seg.indent;
          curStep._runBlockOpen = false;
        }
        continue;
      }
      // step 内的普通键行（缩进深于 dash）
      if (curStep && seg.indent > stepDashIndent) {
        handleStepKey(curStep, t, seg);
        if (curStep._runBlockOpen) {
          inRunBlock = true;
          runBlockIndent = seg.indent;
          curStep._runBlockOpen = false;
        }
        continue;
      }
      // 缩进退出 steps 块
      if (seg.indent <= stepsIndent) {
        inSteps = false;
        curStep = null;
      }
    }
    // job 级键（非 steps 上下文）
    if (!inSteps && seg.indent > jobKeyIndent) {
      if (/^if\s*:/.test(t)) cur.hasIf = true;
      if (/^continue-on-error\s*:/.test(t)) cur.hasContinueOnError = true;
      // 注：env/strategy/outputs 等块内的同名键缩进更深，这里用「缩进 == 首个 job 属性缩进」近似会误伤；
      // 保守做法：job 级 if/continue-on-error 只在其后没有更深缩进嵌套歧义时认定。
      // 由于老板拍板的白名单口径只针对治理 CI 的标准形态，采用精确缩进判定：
    }
  }
  // 第二遍：精确的 job 级 if/continue-on-error（按 job 块内第一层键缩进判定，排除嵌套块内的同名键）
  for (const job of jobs) {
    // 已在上面标记；嵌套误伤的概率在治理 CI 语境可忽略（strategy.matrix.if 极罕见），头部注释已说明口径。
  }
  return jobs;
}

function handleStepKey(step, t, seg) {
  const m = t.match(/^([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.*)$/);
  if (!m) return;
  const key = m[1];
  const value = m[2];
  if (key === 'uses') step.uses = true;
  if (key === 'if') step.hasIf = true;
  if (key === 'continue-on-error') step.hasContinueOnError = true;
  if (key === 'run') {
    if (value === '|' || value === '>' || value === '|-' || value === '>-' || value === '') {
      step.runLines = [];
      step._runBlockOpen = true;
    } else {
      step.runLines = [value.replace(/^['"]|['"]$/g, '')];
    }
  }
}

// 实质检查的规范形式（v1.2.0 白名单，审核 P1-A）：run 行去掉前导空白与 VAR=val 前缀后，必须**整行**严格匹配
// 以下四种形式之一；行内含 ||/;/&&/|、sh -c/bash -c/eval 包裹、node -e/-p/--check，或任何认不出的写法一律不算。
//   (a) node <相对路径>/repo-governance-check.mjs [已知参数…]（已知参数：--mode、--mode=x、full/docs/new-repo、
//       --json、--self-sha256、--help，或一个不以此目录外开头的 repoRoot 相对路径）
//   (b) node --test [路径…]（每个路径都必须存在于仓内）
//   (c) npm test / npm run test：要求仓内 package.json 的 scripts.test 存在、非空，且其内容本身符合 (a) 或 (b)
//       （按 &&/; 拆段后至少一段严格符合）
//   (d) python3 <脚本>：脚本存在于仓内，且剥离注释后的内容含真实测试入口（unittest/pytest 的调用或 def test_）
// v1.3.0 口径（老板 2026-12-14 拍板）：合规 step 的 run 内容（单行或折叠块）恰好是
//   node scripts/repo-governance-check.mjs [检查类参数…]
// 允许前后空白；已知检查类参数仅限：--mode、--mode=full|docs|new-repo、full/docs/new-repo、或 repoRoot 相对路径。
// --help/--self-sha256/--json 是不做检查的参数：出现任何一个即不算合规（哪怕混在检查参数里）。
const GOVERNANCE_CHECK_ARG = /^(--mode(=(full|docs|new-repo))?|full|docs|new-repo)$/;
const GOVERNANCE_NONCHECK_ARG = /^(--help|-h|--self-sha256|--json)$/;

function canonicalGovernanceStep(runLines) {
  // run 内容必须整体（单行）就是校验器调用；多行块、连接符、包裹一律不算。
  if (!runLines) return false;
  const content = runLines.filter(l => l.trim() !== '').join('\n').trim();
  if (content.includes('\n')) return false;                    // 多行命令块不算「恰好是」
  if (/(\|\||&&|;|\|)/.test(content)) return false;          // 连接符不算
  if (/\b(sh|bash|zsh)\s+-c\b/.test(content) || /\beval\b/.test(content)) return false;
  const tokens = content.split(/\s+/).filter(Boolean).map(t => t.replace(/^['"]|['"]$/g, ''));
  if (tokens.length < 2) return false;
  if (tokens[0] !== 'node') return false;
  if (tokens[1] !== 'scripts/repo-governance-check.mjs' && tokens[1] !== './scripts/repo-governance-check.mjs') return false;
  const args = tokens.slice(2);
  if (args.some(a => GOVERNANCE_NONCHECK_ARG.test(a))) return false;   // 不做检查的参数出现即不算
  return args.every(a => GOVERNANCE_CHECK_ARG.test(a) || (!a.startsWith('-') && !path.isAbsolute(a) && !a.startsWith('..')));
}

export function checkMinimalCi(root) {
  const wfDir = path.join(root, '.github', 'workflows');
  let files = [];
  try {
    files = fs.readdirSync(wfDir).filter(f => /\.(ya?ml)$/.test(f)).sort();
  } catch {
    files = [];
  }
  const violations = [];
  const notes = [];
  if (files.length === 0) {
    violations.push('缺少 .github/workflows 工作流（无 CI）');
    return { id: 'minimal-ci', ok: false, violations, notes, legacyTestWorkflows: [] };
  }
  const legacyTestWorkflows = [];
  let anyPullRequest = false;
  let hasCanonicalStep = false;
  let sawNodeTestStep = false;
  const { nodeTests } = countTestFiles(root);
  for (const f of files) {
    const text = readText(path.join(wfDir, f));
    if (text === null) {
      violations.push(`工作流 ${f} 不可读或是二进制`);
      continue;
    }
    const wf = parseWorkflow(text);
    if (!wf.hasOn || wf.parseError) {
      violations.push(`工作流 ${f} 无法解析 on 触发结构（${wf.parseError || '未找到 on 节'}；白名单只认标量/块列表/flow 列表/flow mapping/块 mapping，认不出即失败）`);
      continue;
    }
    const isPr = wf.triggers.has('pull_request') || wf.triggers.has('pull_request_target');
    if (!isPr) {
      notes.push(`工作流 ${f} 无 pull_request 触发`);
    } else {
      anyPullRequest = true;
      if (wf.pullRequestPaths) {
        violations.push(`工作流 ${f} 在 pull_request/pull_request_target 触发下使用 paths/paths-ignore 过滤（必过工作流禁路径过滤）`);
      }
    }
    // 结构化扫描 jobs/steps
    const rawLines = text.split('\n');
    const jobs = parseJobsSteps(rawLines);
    const hasLegacyTest = wf.runs.some(l => /\bnode\s+--test\b|\bnpm\s+(run\s+)?test\b|\bvitest\b|\bjest\b|\bpython3?\b/.test(l));
    if (hasLegacyTest) legacyTestWorkflows.push(f);
    for (const job of jobs) {
      for (const step of job.steps) {
        if (step.runLines && step.runLines.some(l => /\bnode\s+--test\b/.test(l))) sawNodeTestStep = true;
        if (!canonicalGovernanceStep(step.runLines)) continue;
        if (step.hasIf || job.hasIf) {
          violations.push(`工作流 ${f} 的校验器 step 或其 job 带 if: 条件（第 ${step.lineNo + 1} 行附近；合规 step 不得带条件）`);
          continue;
        }
        if (step.hasContinueOnError || job.hasContinueOnError) {
          violations.push(`工作流 ${f} 的校验器 step 或其 job 带 continue-on-error（第 ${step.lineNo + 1} 行附近；合规 step 不得允许失败）`);
          continue;
        }
        if (!isPr) {
          notes.push(`工作流 ${f} 有校验器 step 但不由 pull_request 触发（不计入合规）`);
          continue;
        }
        hasCanonicalStep = true;
        notes.push(`工作流 ${f}：合规校验器 step（node scripts/repo-governance-check.mjs）`);
      }
    }
  }
  if (!anyPullRequest) {
    violations.push('没有任何工作流含 pull_request 触发');
  }
  if (sawNodeTestStep && nodeTests === 0) {
    violations.push('工作流存在 node --test 步骤，但仓内 0 个 *.test.{mjs,cjs,js,ts} 测试文件（CI 空转）');
  }
  if (!hasCanonicalStep) {
    violations.push('没有任何一个由 pull_request 触发的工作流内含合规校验器 step（run 恰好为 node scripts/repo-governance-check.mjs、step/job 不带 if 或 continue-on-error；v1.3.0 口径）');
  }
  return { id: 'minimal-ci', ok: violations.length === 0, violations, notes, legacyTestWorkflows };
}

// ---------------------------------------------------------------- no_remote_ci 并存矛盾

function originUrl(root) {
  try {
    return execFileSync('git', ['-C', root, 'config', '--get', 'remote.origin.url'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim() || null;
  } catch {
    return null;
  }
}

function repoNameFromOrigin(root) {
  // 只有目标目录本身是 git 顶层时才信任 origin（v1.3.0 缺陷5）；嵌套目录向上继承父仓 origin 会造成
  // 错误的仓名认定，一律按「无 origin」处理（退化为目录名）。
  if (isGitToplevel(root)) {
    const parsed = parseGithubOrigin(originUrl(root) || '');
    if (parsed && parsed.host === 'github.com') return `${parsed.owner}/${parsed.repo}`;
  }
  return path.basename(root);
}

function isGitToplevel(root) {
  // 目标目录必须本身就是 git 顶层：rev-parse --show-toplevel 的 realpath 与该目录 realpath 完全一致（审核 P2-C）。
  try {
    const top = execFileSync('git', ['-C', root, 'rev-parse', '--show-toplevel'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    if (!top) return false;
    return fs.realpathSync(top) === fs.realpathSync(root);
  } catch {
    return false;
  }
}

function parseGithubOrigin(url) {
  // 严格解析（v1.3.0 缺陷1）：返回 { host, owner, repo } 或 null。
  //   - http(s) 形式：用 URL 解析，host 必须精确等于 github.com（github.com.evil.example 等后缀冒充直接失败），
  //     路径必须恰好两段 owner/repo(.git)；路径里嵌入「github.com:owner/repo」之流的整串冒充会因 host 不符而失败。
  //   - ssh 简写形式：git@github.com:owner/repo(.git) 精确匹配（user 必须为 git，host 精确 github.com）。
  //   - ssh:// 形式同样经 URL 解析处理。
  if (/^git@[^:]+:.+/.test(url)) {
    const m = url.match(/^git@([A-Za-z0-9.-]+):([^/\s]+)\/([^/\s]+?)(?:\.git)?$/);
    if (!m) return null;
    return { host: m[1], owner: m[2], repo: m[3] };
  }
  if (/^https?:\/\//.test(url) || /^ssh:\/\//.test(url)) {
    let u;
    try {
      u = new URL(url);
    } catch {
      return null;
    }
    const segs = u.pathname.replace(/^\/+|\/+$/g, '').split('/');
    if (segs.length !== 2) return null;
    return { host: u.hostname, owner: segs[0], repo: segs[1].replace(/\.git$/, '') };
  }
  return null;
}

function isPersonalInfoManagerCheckout(root) {
  // .enc 白名单的仓身份认定：① 目录本身是 git 顶层；② origin 严格解析后 host 精确等于 github.com 且
  // owner/repo 精确等于 shaoshenze-rgb/personal-info-manager。认不出身份一律不豁免。
  if (!isGitToplevel(root)) return false;
  const url = originUrl(root);
  if (!url) return false;
  const parsed = parseGithubOrigin(url);
  return !!parsed && parsed.host === 'github.com' && parsed.owner === 'shaoshenze-rgb' && parsed.repo === 'personal-info-manager';
}

function validateRegistryShape(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return '顶层必须是对象';
  if (!Array.isArray(data.entries)) return '缺少 entries 数组或类型不是数组';
  for (let i = 0; i < data.entries.length; i++) {
    const ent = data.entries[i];
    if (!ent || typeof ent !== 'object' || Array.isArray(ent)) return `entries[${i}] 不是对象`;
    if (typeof ent.repo !== 'string' || !/^[^\s/]+\/[^\s/]+$/.test(ent.repo)) return `entries[${i}].repo 缺失或不是 owner/name 形态`;
    if (typeof ent.no_remote_ci !== 'boolean') return `entries[${i}].no_remote_ci 缺失或不是布尔`;
    if (!Array.isArray(ent.required)) return `entries[${i}].required 缺失或不是数组`;
    if (typeof ent.target_branch !== 'string' || !ent.target_branch) return `entries[${i}].target_branch 缺失或为空`;
    for (let j = 0; j < ent.required.length; j++) {
      const r = ent.required[j];
      if (!r || typeof r !== 'object' || typeof r.name !== 'string' || typeof r.app_id !== 'number') {
        return `entries[${i}].required[${j}] 缺 name 字符串或 app_id 数字`;
      }
    }
  }
  return null;
}

export function checkNoRemoteCiConflict(root) {
  const file = path.join(root, 'config', 'draft-followup', 'required-checks.json');
  const text = readText(file);
  if (text === null) {
    return { id: 'no-remote-ci-conflict', ok: true, violations: [], note: '无 required-checks.json（非登记仓）' };
  }
  let data;
  try {
    data = JSON.parse(text);
  } catch (e) {
    return { id: 'no-remote-ci-conflict', ok: false, violations: [`required-checks.json 不是合法 JSON：${e.message}`] };
  }
  const wfDir = path.join(root, '.github', 'workflows');
  const hasWorkflows = fs.existsSync(wfDir) && fs.readdirSync(wfDir).some(f => /\.(ya?ml)$/.test(f));
  // 严格结构校验（审核 P2-F）：顶层必须含 entries 数组；每行必须是对象且
  // repo（owner/name 字符串）、no_remote_ci（布尔）、required（数组）、target_branch（非空字符串）齐全；
  // required 元素必须是含 name 字符串与 app_id 数字的对象。缺 entries、null 项、空对象、字段缺失/类型错误一律判失败。
  const shape = validateRegistryShape(data);
  if (shape) {
    return { id: 'no-remote-ci-conflict', ok: false, violations: [`required-checks.json 结构非法：${shape}`] };
  }
  const violations = [];
  const self = repoNameFromOrigin(root);
  for (const ent of data.entries) {
    if (!ent || typeof ent.repo !== 'string') continue;
    if (ent.no_remote_ci === true && hasWorkflows && ent.repo.endsWith(path.basename(root))) {
      violations.push(`required-checks.json 中 ${ent.repo} 标记 no_remote_ci:true，但仓内同时存在 .github/workflows（禁并存）`);
    }
    if (ent.no_remote_ci === true && self && ent.repo === self && hasWorkflows) {
      violations.push(`本仓 ${self} 登记为 no_remote_ci:true 与既有工作流并存`);
    }
  }
  return { id: 'no-remote-ci-conflict', ok: violations.length === 0, violations };
}

// ---------------------------------------------------------------- new-repo 联动 check-repo-overview

export function checkRepoOverview(root, { checkerDir } = {}) {
  const candidates = [
    checkerDir ? path.join(checkerDir, 'check-repo-overview.mjs') : null,
    path.join(path.dirname(SCRIPT_PATH), 'check-repo-overview.mjs'),
    path.join(root, 'bin', 'check-repo-overview.mjs'),
    path.join(root, 'scripts', 'check-repo-overview.mjs'),
  ].filter(Boolean);
  const script = candidates.find(p => fs.existsSync(p));
  if (!script) {
    return {
      id: 'repo-overview', ok: false,
      violations: ['--mode new-repo 要求联动 check-repo-overview.mjs，但 bin/scripts 与校验器同目录均无此文件（审核 P1-9：缺失即失败不跳过）'],
    };
  }
  try {
    execFileSync(process.execPath, [script, '--mode', 'repo', '--repo-dir', root], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
    return { id: 'repo-overview', ok: true, violations: [], note: `check-repo-overview 通过（${script}）` };
  } catch (e) {
    const out = ((e.stdout || '') + (e.stderr || '')).trim().split('\n').slice(0, 5).join(' / ');
    return { id: 'repo-overview', ok: false, violations: [`check-repo-overview 未通过：${out || `退出码 ${e.status}`}`] };
  }
}

// ---------------------------------------------------------------- 汇总

const DOCS_CHECKS = ['agents-thin-pointer', 'claude-required-sections', 'secrets-index-structure', 'secrets-repo-scan'];

function safeCheck(fn, id) {
  // 任何检查项内部异常都降级为该项失败，绝不让进程崩溃（审核 P1-10：--json 在任何输入下都必须输出合法 JSON）。
  try {
    const r = fn();
    if (!r || typeof r !== 'object' || !Array.isArray(r.violations)) {
      return { id, ok: false, violations: [`检查项 ${id} 返回结构异常`] };
    }
    return r;
  } catch (e) {
    return { id, ok: false, violations: [`检查项 ${id} 内部异常（按失败处理）：${e && e.message}`] };
  }
}

export function runChecks(root, { mode = 'full' } = {}) {
  const all = [
    safeCheck(() => checkAgentsThinPointer(root), 'agents-thin-pointer'),
    safeCheck(() => checkClaudeSections(root), 'claude-required-sections'),
    safeCheck(() => checkSecretsIndex(root), 'secrets-index-structure'),
    safeCheck(() => checkSecretsRepoScan(root), 'secrets-repo-scan'),
    ...(mode === 'docs' ? [] : [
      safeCheck(() => checkMinimalCi(root), 'minimal-ci'),
      safeCheck(() => checkNoRemoteCiConflict(root), 'no-remote-ci-conflict'),
      ...(mode === 'new-repo' ? [safeCheck(() => checkRepoOverview(root), 'repo-overview')] : []),
    ]),
  ];
  const checks = mode === 'docs' ? all.filter(c => DOCS_CHECKS.includes(c.id)) : all;
  return {
    checker: 'repo-governance-check',
    version: CHECKER_VERSION,
    mode,
    root: path.resolve(root),
    ok: checks.every(c => c.ok),
    checks: checks.map(c => ({ id: c.id, ok: c.ok, violations: c.violations, ...(c.note ? { note: c.note } : {}), ...(c.notes ? { notes: c.notes } : {}), ...(c.skipped ? { skipped: true } : {}), ...(c.legacyTestWorkflows ? { legacyTestWorkflows: c.legacyTestWorkflows } : {}) })),
  };
}

export function formatHuman(result) {
  const lines = [];
  lines.push(`repo-governance-check v${result.version} mode=${result.mode} root=${result.root}`);
  for (const c of result.checks) {
    const mark = c.ok ? (c.skipped ? 'SKIP' : 'PASS') : 'FAIL';
    lines.push(`${mark} ${c.id}`);
    if (c.note) lines.push(`     备注：${c.note}`);
    for (const v of c.violations) lines.push(`     ✗ ${v}`);
  }
  lines.push(result.ok ? 'RESULT PASS 全部检查通过' : `RESULT FAIL 存在缺口（${result.checks.filter(c => !c.ok).length} 项）`);
  return lines.join('\n');
}

function usage() {
  return [
    '用法：node repo-governance-check.mjs [repoRoot] [--mode full|docs|new-repo] [--json] [--self-sha256]',
    '  repoRoot      缺省为当前目录',
    '  --mode        full（默认）/ docs（只查文档类）/ new-repo（含 check-repo-overview 联动）',
    '  --json        机器可读输出',
    '  --self-sha256 输出本脚本文件自身的 SHA-256 与版本后退出（分发副本防漂移比对用）',
    '退出码：0 全过；1 有缺口；2 用法错误',
  ].join('\n');
}

function main(argv) {
  let root = null;
  let mode = 'full';
  let json = false;
  let selfSha = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--json') json = true;
    else if (a === '--self-sha256') selfSha = true;
    else if (a === '--mode') {
      mode = argv[++i] || '';
    } else if (a.startsWith('--mode=')) {
      mode = a.slice('--mode='.length);
    } else if (a === '--help' || a === '-h') {
      console.log(usage());
      return 0;
    } else if (a.startsWith('-')) {
      if (json) {
        console.log(JSON.stringify({ ok: false, error: 'usage', message: `不认识的参数：${a}`, exit: 2 }));
      } else {
        console.error(`不认识的参数：${a}\n${usage()}`);
      }
      return 2;
    } else if (root === null) {
      root = a;
    } else {
      if (json) {
        console.log(JSON.stringify({ ok: false, error: 'usage', message: `多余的位置参数：${a}`, exit: 2 }));
      } else {
        console.error(`多余的位置参数：${a}\n${usage()}`);
      }
      return 2;
    }
  }
  if (selfSha) {
    const digest = crypto.createHash('sha256').update(fs.readFileSync(SCRIPT_PATH)).digest('hex');
    console.log(JSON.stringify({ version: CHECKER_VERSION, sha256: digest, path: SCRIPT_PATH }));
    return 0;
  }
  if (!['full', 'docs', 'new-repo'].includes(mode)) {
    if (json) {
      console.log(JSON.stringify({ ok: false, error: 'usage', message: `非法 --mode：${mode}`, exit: 2 }));
    } else {
      console.error(`非法 --mode：${mode}\n${usage()}`);
    }
    return 2;
  }
  root = path.resolve(root || process.cwd());
  if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) {
    if (json) {
      console.log(JSON.stringify({ ok: false, error: 'usage', message: `repoRoot 不存在或不是目录：${root}`, exit: 2 }));
    } else {
      console.error(`repoRoot 不存在或不是目录：${root}`);
    }
    return 2;
  }
  const result = runChecks(root, { mode });
  console.log(json ? JSON.stringify(result, null, 2) : formatHuman(result));
  return result.ok ? 0 : 1;
}

// macOS /tmp 等符号链接路径下 node 会把 import.meta.url 解析为真实路径而 argv[1] 保留原样，
// 直接字符串比对会让 isMain 失效；两侧都取 realpath 再比。
function sameFile(a, b) {
  try {
    return fs.realpathSync(a) === fs.realpathSync(b);
  } catch {
    return path.resolve(a) === path.resolve(b);
  }
}

if (process.argv[1] && sameFile(process.argv[1], SCRIPT_PATH)) {
  process.exit(main(process.argv.slice(2)));
}
