# portrait-spine-studio 仓库治理原件

本文件是本仓的唯一规则原件（single source of truth）。`AGENTS.md` 只是指向本文件的薄指针；Cindy / Claude 等记忆层只保留全局偏好与一行指针，不复制本文件内容。

## 长期意图

将立绘制作成可交付的 8 秒 Spine 待机动画：保留 PSD 原层或经授权的画布 AI 拆层，本机完成分层、净化、骨架、渲染，动作和接缝检查通过后在 Studio 工作台供人工预览微调，**每张图必须人工签收后方可锁定导出**。长期方向是稳定支撑 20–30 张量级的批量生产（批量验收工作台 + 统一导出规格），但始终不做全自动语义拆分服务——人工预览签收是不可替代的环节。

## 设计红线

- **本仓是老板唯一的个人原创公开仓（GitHub visibility: public）**：严禁提交任何私有信息、真实姓名、公司/组织标识、内网地址、令牌、密钥、私钥块、个人数据目录内容；后续将按 Issue #56 批 6 开启服务端分支保护（要求 PR + 必过检查），公开仓的一切提交对全世界可见，写之前先想清楚。
- 每张立绘必须人工预览签收后方可锁定导出；不得把门禁未过、接缝有问题的产物标记为完成。
- `src/studio/canvas_repair_workflow.py` 与 `src/studio/connection_diagnostics.py` 已冻结，不作为当前主链门禁，不得在其上叠加新逻辑。
- 画布 AI 拆层依赖已登录的 Cindy 宿主对话，须经用户逐轮授权，不得自动批量调用。
- 批量处理中已「确认锁定」的角色（服务端 409 写保护）重扫目录与返修绝不覆盖。
- 严禁在仓内任何文件写入明文密钥；发现即轮换，不以删仓代替轮换。

## 长期决定

- 2026-12-14（Issue #56 治理拍板）：「唯一原创公开仓 portrait-spine-studio 开启服务端分支保护（老板手动）。」——分支保护由老板在 GitHub 服务端手动开启，本仓贡献流程此后一律 PR + 必过检查。
- 2026-12-14（Issue #56 治理拍板）：「单原件与记忆分层按 CLAUDE.md 主原件 + AGENTS.md 薄指针 + Cindy/Claude 记忆只留全局偏好与一行指针推进，并尽量脚本化检查。」——本文件即主原件。
- 2026-12-14（Issue #56 治理拍板）：私有仓走「最小 CI + 必过检查登记 + 每日非 PR 直推审计 + 远程无 hook 兜底」联合防线；本仓作为公开仓改走服务端分支保护，统一校验器 CI step 在批 3 补齐。
- 历史交付拍板：逐星暗影、爆破新星已获用户视觉签收并导出四件套（Spine 4.2 ZIP、MP4、HTML）；「已签收才导出」的节奏长期有效。

## 构建测试与远程无 hook 自检兜底

本仓 Python 测试基于 `unittest`（**不是 pytest**——`requirements.txt` 不含 pytest，不要写 `python3 -m pytest`）。环境与测试命令（依 `docs/usage.md` 的新环境步骤）：

```bash
# 环境前提（本机 .venv 缺失时恢复，与 docs/usage.md 一致）：
/opt/homebrew/bin/python3.11 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt

# Python 单元/端到端测试（在仓根目录运行）：
.venv/bin/python -m unittest discover -s tests -v

# Node 侧运行时测试（node:test，零依赖）：
node --test tests/player/test_spine42_runtime.mjs tests/studio/test_batch_selection.mjs
```

注意：`tests/e2e/test_real_portrait_e2e.py` 在外部真实立绘资产存在时使用真实素材，缺失时会自动生成合成 fallback 继续运行（`unittest` 链不因资产缺失而中断）；核心回归以 `tests/` 根级与 `tests/pipeline`、`tests/studio` 的用例为准。

Studio 服务自检启动：`python3 bin/start-studio.py --port 8765 --no-open`。

远程无 hook 自检兜底：远程 Cindy / CI 会话没有本机 hooks 时，动手前至少自检：

```bash
.venv/bin/python -m unittest discover -s tests
node <workflow-workbench>/bin/repo-governance-check.mjs <本仓路径> --mode docs
```

远程无 hook 环境下的兜底纪律：本仓为公开仓，任何改动一律走 PR，不靠本机 hook 拦截，用上述机检兜底自检代替 hook 防线；推送前人工核对 `git diff origin/main` 不含隐私信息、密钥与意外文件。
