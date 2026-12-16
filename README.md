# Portrait Spine Studio

将立绘制作成 8 秒 Spine 待机动画：优先保留 PSD 原层，合成图经授权用画布 AI 拆层，经动作和接缝检查后，在 Studio 预览并等待人工审核。

Cindy 对话负责看图和规划图层；本机工具负责分层、净化、骨架、渲染与获批后的导出。不是全自动语义拆分服务。仓库附有[项目流程](.agents/skills/portrait-spine-idle/SKILL.md)。

## 本机使用

依赖现有 Python 3.9+、Pillow、numpy；视频需要 ffmpeg。前端无 Node 构建或公网 CDN。运行测试需要 Python 3.11 与 `opencv-python-headless`（`cv2`），完整清单见 `requirements.txt`（建议使用虚拟环境安装）。

```bash
python3 bin/start-studio.py --port 8765 --no-open
```

默认工作流：先启动本机 Studio，再用 `portrait_task.py prepare` 与 `apply-canvas` 加载任务，打开 `http://127.0.0.1:8765/?job=<job_id>`。工作台左右分栏：左侧实时播放干净待机动画（默认关闭骨骼线），右侧按中文部件名与缩略图实时微调动效幅度（0%–150%）、前后遮挡和显隐，查看自动接缝特写与 100%/150% 全身露底体检后一键烘焙签收导出。

已有 parts 时可直接离线渲染，所有输入与新输出放在共同证据根下：

```bash
python3 scripts/canvas_to_spine.py --parts-dir <parts目录> --plan <plan.json> --character <角色标识> --out-dir <新输出目录> --evidence-root <任务根> --cleanup --fps 30
```

通用流程优先保留可用的 PSD 原层。只有合成图时，经用户授权后默认用画布 AI 拆层，回件通过 `scripts/canvas_handoff.py import-layers` 验证。无 PSD 且不透明的输入先用 `scripts/local_matte.py` 抠底。本机几何细拆入口保留供历史任务复现和明确指定的例外使用。完整流程与验收见[使用指南](docs/usage.md)。

## 文件夹批量处理与真 4K 统一导出

不透明图有 PSD 时直接从原层取透明底，无 PSD 用本机去底。每张只跑一遍标准流程：静帧与原画一致、动作和 100% 接缝检查通过后待用户审核；未过附问题图进单独调整清单并继续，超过整批半数就停。150% 只定位问题。

面向 20–30 张立绘的批量生产，提供 `scripts/batch_portrait.py` 与批量验收工作台 `http://127.0.0.1:8765/?batch=<batch_id>`：支持直接扫描本地文件夹并行去底并输出 `matte-overview.jpg` 总览图，输入上限放开至 `4096px` 保留真 4K 清晰度；每个角色支持网页内一键「确认锁定」（服务端 `409 JOB_LOCKED` 写保护 + 重启持久化，重扫目录与返修绝不覆盖已确认项）或填备注「打回待修」集中返修；全部过目后可按统一导出规格（默认勾选 **官网同款 60帧双档（PC + 手机预乘 H.264 + BT.709 + 无损 `poster.webp` + `media.json`，多核并行渲染且拼接宽 ≤3840 稳 60 帧硬解）**，并支持 4K 横屏/长边 4096/2K/1080p/自定义及多选 Spine 4.2 ZIP / MP4 / HTML）一键批量导出并生成 `batch-export-manifest.json`。

## 已验证与交付

火炬之光无限 31 张立绘（01–31）已完成全流程并交付官网规格五件套（`poster.webp` + 桌面/手机 AV1 WebM 与 H.264 MP4，60 fps、8 秒 480 帧整循环、左彩右灰预乘拼接、BT.709）：01–09 初批已锁定，10–31 待用户过目（18 号已按用户拍板换胯部支点新版、22 号为已签收例外）。导出链为 `scripts/torchlight_spec_batch.py` / `torchlight_spec_export.py` / `torchlight_spec_verify.py`，批次门禁与验收合同见 [门禁合同](docs/contracts/p4-batch-manifest.json) 与 Studio 批量工作台。

- [使用指南](docs/usage.md)：原件交接、parts 物化、预览、Studio API、签收导出。
- [验收状态](docs/acceptance-summary.md)：当前产物、真实限制和历史记录。
- [局部返修](.agents/skills/portrait-spine-idle/references/rerun-and-troubleshooting.md)：残块、特效、缺件、接缝与读取故障。

`canvas_repair_workflow.py` 和 `connection_diagnostics.py` 已冻结，不作为当前主链门禁。旧诊断命令保留维护；未传人工签收参数的历史严格导出路径没有被删除。
