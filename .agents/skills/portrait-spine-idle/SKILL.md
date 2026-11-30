---
name: portrait-spine-idle
description: 触发词「spine动画」；用户说“spine动画”或“Spine动画”，或提供立绘／文件夹并要求批量做 Spine 动画、待机动画、动态立绘或导出 4K 透明网页视频时使用。支持单张或文件夹建档，逐张预览与审核；不用来做普通静态修图。
---

# Portrait Spine Idle

执行命令前切到仓库根；详细参数见 [使用指南](../../../docs/usage.md)。未经用户授权不制作、不锁定、不导出。

## 建档分类（R1、R6）

- 类型 1：有 PSD，四肢已有独立原层；部分四肢分层也归此类并注明。类型 2：有 PSD，角色本体合画；独立武器、特效或背景不改变类型。类型 3：无 PSD，只有扁平原件。画师不补分层。记录原图摘要、姿势、可动件及其遮挡关系；不能归类才问用户。
- 透明 PNG 直接用；有 PSD 先隐藏背景或渐变，从原件取得干净透明底。无 PSD 且不透明，先画布去底，确认不可用或被拒才用 `scripts/local_matte.py`。深浅底检查轮廓、封闭灰洞、内部高光和半透明特效。已有同版本合格透明底不重抠。
- 查 Studio `/api/health`；未运行用 `python3 bin/start-studio.py --port 8765 --no-open`。用 `scripts/portrait_task.py prepare --image … --character …` 建任务。文件夹可用 `scripts/batch_portrait.py init --input-dir … --max-long-edge 4096 --workers 3` 建档；不自动批做，逐张讨论，不动已锁项。

## 取层与拆补（R3、R4、R6）

依序 **PSD 原层 → 画布一次顶层拆分 → 画布局部补底 → 本机细拆与垫边**。每种办法最多两次，过不了就换下一种；只把合画主体或局部缺底送画布，不重画已经独立的 4K/8K 附件、不递归拆层。各条退路都未能产出必需模块才挂待审找用户，留失败证据。

1. **PSD**：用 `scripts/psd_split_parts.py inspect`、`split` 核对和保留原层。先保独立手臂、武器、衣料、前后景特效及画师已画的底图；不把多层先揉成整身。已验证的同构迁移须保留目标可见原像素并记录 `transfer-sibling-variant` 证据（前景差异 ≤15%）。
2. **画布**：只在本机用户直发的会话内调用，不跨会话代派或复用过期授权。先 `canvas_selection`，再用 `canvas_snapshot(libraryDiagnostics=true)`、`read_images(original)` 实读一张原件。未挂载先发继续按钮或说明授权方法；首轮待挂载保留节点，不能把缺授权或旧节点读失败当本机降级理由。新节点用工作目录附件上板，变更引用先确认画布再重试一次。按 [局部返修](references/rerun-and-troubleshooting.md) 操作，保存真实回执。
3. **入库**：`canvas_split_layers` 回件过 `scripts/canvas_handoff.py import-layers` 的 `quality_gate`，再看重组及逐层对照；拒收对齐失败、大块漏件、改脸改甲、克隆重影和脏边。合格拆层的小缺口用对应原画像素补，不推翻整套好层。不要使用截图、预览或伪造回执。
4. **补底**：`prepare-edit-crop` 出带锚点的局部框和掩码，`canvas_edit_image` 只补后层。用 `apply-edit-patch --crop-meta …` 对齐贴回；仅在需要时加 `--replace-occluded`、`--alpha-mode inpaint_alpha`。不透明或棋盘格先按工具剥底再查对照；空底是真透明就用 `clean-open-air-halo` 清残晕，不凭空补。必要时用 `trim-hidden-pokeout` 或 `fill-translucent-underlap`；改绑只用于不影响必需动作的次级接触件，不并回手臂、武器或躯干。
5. **本机**：降级写真实回执，原因仅限 `canvas_panel_closed`、`canvas_panel_not_ready`、`canvas_key_required`、`canvas_tool_error`、`canvas_gate_rejected`。用 `scripts/split_local_body.py --body … --spec … --out-dir …` 按语义沿真实边缘细拆，补深垫边和连续后层，禁粗多边形硬切头颈、单张坐标脚本和假回执。本机层如实写 `local-direct-split`、源与结果摘要、变换及 `local_derivation`；查看 `split-stats.json`（漏认 <1.5%）和静止重组。未获用户批准不做单张特调。

## 绑定与动作（R2、R4、R5）

- 三类都做头、双臂（上臂＋前臂）、腿、原画有的软组织至少一处；武器动作跟握持手，浮空道具独立，真实特效独立。原画有前后景特效时分别用 `effect_group` 做反向视差，不改原有层序。给部件中文名称。无对应部位按原画登记理由，不能把拆不出来写成不适用。目标 8–13 模块，不默认 `unified_upper_body`，不靠合并动作件过缝。
- 站姿用腿链＋固定脚 IK，脚底零漂移；浮空腿可摆，躯干悬停要稳。耳朵、角和头饰归头组，下层不留双影。软链沿顺弧（相邻折角 ≤45°）；复杂披风撕网可换真实支点刚体摆，不压幅。区分前后衣摆、领巾与袖后遮挡；落影是支撑，不充作特效。
- 优先级：**动作完整 → 正面可见原画不改 → 极帧才露出的底可补风格近似纹理 → 接缝以正常 100% 看不出来为准**。常规倍率 `1.0`；同张最多一个关节在已补底、确有对应 150% 证据时用 `0.8–0.85`，其余不降。
  - 单关节证据写入同版 `motion_tuning_evidence`，固定 `diagnostics_sha256` 和 `backing_report_sha256`；证据必须来自已补底后的满幅尝试，且当前实际贴图与遮挡区一致。旧档缺摘要只能作为参考，不能用来批准降幅。

## 自动检查（R7）

- 组装 `material.json`、`plan.json`，物化标准 parts；运行 `scripts/portrait_task.py apply-canvas --job … --parts-dir … --plan … --cleanup`，或离线使用 `scripts/canvas_to_spine.py`。验证文件、首尾无缝、静止合成及主体覆盖、刚体保形；看自动补缺、串层、软层断岛、层重影。6 px 静态距离仅提示。
- 动作看 `preview-diagnostics.json` 的 `motion_floor`，按 [官网动作基准](../../../docs/contracts/torchlight-2d-motion-reference.json) 对适用类别检查。四肢、软组织、武器/道具数值不随角色改；特效须确实在动。不适用按 [原图摘要清单](../../../docs/contracts/motion-source-inventory.json) 登记，不能从当前缺件推断。100% 看正常尺寸和原速循环，150% 找隐藏问题，不单凭此档拒收。

## 用户审核（R7）

交付 Studio 实时页；在检查页选择合同中的官网参考，生成当前版本的并排对比并交用户观看。未绑定当前版本的对比不能锁定或导出。附深浅底、首帧、全层图、最大转角局部、接缝与压力证据；检查头、四肢、武器接触，完整看一圈，抽样图不替代原速播放。不把机检或 Agent 自查当作用户决定；只标「自动检查通过，待用户审核」。批次可通过 `scripts/batch_portrait.py sync --batch …` 更新验收页，仅返修 `fix-list` 的待修项，不擅自解锁。

## 导出（R7）

仅在用户明确审核并授权导出后执行。脚本需要真实签收文件，不代填。官网默认双档：8 秒 60 fps（480 帧），自动裁透明边，左右拼装的预乘 RGB 与 Alpha、H.264／BT.709，拼接宽 ≤3840，输出 `idle-high-packed.mp4`、`idle-mobile-packed.mp4`、`poster.webp` 和 `media.json`。工作台可选 4K、自定义、VP9 WebM、Spine 4.2 ZIP、MP4 或独立 HTML；经批准的锁定项才由 `scripts/batch_portrait.py export --batch …` 导出并出 manifest。
