---
name: portrait-spine-idle
description: 触发词「spine动画」；用户说“spine动画”或“Spine动画”，或提供立绘／文件夹并要求批量做 Spine 动画、待机动画、动态立绘或导出 4K 透明网页视频时使用。默认取 PSD 原层或本机细拆，支持单张或文件夹建档、逐张预览与审核；画布只用于用户点名的单张调整，不用于普通静态修图。
---

# Portrait Spine Idle

执行命令前切到仓库根；详细参数见 [使用指南](../../../docs/usage.md)。未经用户授权不制作、不锁定、不导出。

## 建档分类（R1、R6）

- 类型 1：有 PSD，四肢已有独立原层；部分四肢分层也归此类并注明。类型 2：有 PSD，角色本体合画；独立武器、特效或背景不改变类型。类型 3：无 PSD，只有扁平原件。画师不补分层。记录原图摘要、姿势、可动件及其遮挡关系；归类不明的附证据进单独调整清单。
- 透明 PNG 直接用；有 PSD 先隐藏背景或渐变，从原件取得干净透明底。无 PSD 且不透明，直接用 `scripts/local_matte.py`。深浅底检查轮廓、封闭灰洞、内部高光和半透明特效。已有同版本合格透明底不重抠。
- 查 Studio `/api/health`；未运行用 `python3 bin/start-studio.py --port 8765 --no-open`。用 `scripts/portrait_task.py prepare --image … --character …` 建任务。文件夹可用 `scripts/batch_portrait.py init --input-dir … --max-long-edge 4096 --workers 3` 建档；获批批次逐张执行标准流程，不动已锁项。

## 取层与拆补（R3、R4、R6）

依序 **PSD 原层 → 本机细拆 → 满幅缺口处补遮挡背面**，默认不调用画布。每张只跑一遍完整流程；流程内每步最多两次。

1. **PSD**：用 `scripts/psd_split_parts.py inspect`、`split` 核对并保留独立手臂、武器、衣料、特效和已画底图；不把多层揉成整身。同构迁移须保留目标可见原像素并记录 `transfer-sibling-variant` 证据（前景差异 ≤15%）。
2. **本机**：用 `scripts/split_local_body.py --body … --spec … --out-dir …` 沿真实边缘细拆，不粗切头颈。分件写 `local-direct-split`、源与结果摘要、变换及 `local_derivation`，不需要画布回执。核对 `split-stats.json`：可见原像素只能归一层；剩余小块归共边最长的相邻层，无共边归躯干。单块超过可见主体的 0.5% 不自动归属，附图入单独调整清单；静止重组按 R7 与原画比较。
3. **缺底与线稿**：绑定后用 `scripts/complete_local_backing.py` 只补满幅动作实际露出的后层缺口和少量余量，且该区静止时须被不透明前层完全遮住。补色与周围颜色、明暗接近，不带入描边或硬线；补完重查静帧、接缝和动作，不降幅、不合并必要部件。光效、特效不用本机补，原层不全就交原层给用户看。不能可靠补全才按下文尝试合法同步；仍不达标，附图入单独调整清单。光效或其他层中的部件线稿用带摘要的原图坐标掩码划回该部件，随部件运动，不删原线、不延画到补底里。

## 绑定与动作（R2、R4、R5）

- 三类都做头、双臂（上臂＋前臂）、腿、原画有的软组织至少一处；武器动作跟握持手，浮空道具独立，真实特效独立。双手握同一件武器时，握持的双侧前臂和手与武器作为一个刚体组运动，握点始终不离开武器。武器自带的光效绑定在武器上，随武器一起运动。原画有独立前后景特效时分别用 `effect_group` 做反向视差，不改原有层序。给部件中文名称。无对应部位按原画登记理由，不能把拆不出来写成不适用。目标 8–13 模块，不默认 `unified_upper_body`，不靠合并动作件过缝。
- 站姿用腿链＋固定脚 IK，脚底零漂移；浮空腿可摆，躯干悬停要稳。耳朵、角和头饰归头组，下层不留双影。软链沿顺弧（相邻折角 ≤45°）；复杂披风撕网可换真实支点刚体摆，不压幅。检查重叠件在动作极帧的下层：有足够底图则独立摆，没有则只对接触的一对尝试同向、同相、满幅同步；各自保留骨骼，只有相对运动归零。同步不传递，躯干不参与；不得把头、左右臂、腿、武器、软组织这六类必需模块合成一组，双手同握和双腿同步除外。同步后独立组必须足够覆盖适用的必需模块，不达标进单独调整清单。区分前后衣摆、领巾与袖后遮挡；落影不充作特效。
- 动作完整与正面可见原画不改都必须满足；接缝以正常 100% 为准。同步不算降幅。常规倍率 `1.0`；同张最多一个关节在已补底、确有对应 150% 证据时用 `0.8–0.85`，其余不降。
  - 单关节证据写入同版 `motion_tuning_evidence`，固定 `diagnostics_sha256` 和 `backing_report_sha256`；证据必须来自已补底后的满幅尝试，且当前实际贴图与遮挡区一致。旧档缺摘要只能作为参考，不能用来批准降幅。

## 自动检查（R7）

- 组装 `material.json`、`plan.json`，物化标准 parts；运行 `scripts/portrait_task.py apply-canvas --job … --parts-dir … --plan … --cleanup`，或离线使用 `scripts/canvas_to_spine.py`。验证文件、首尾无缝、静止合成及主体覆盖、刚体保形；看自动补缺、串层、软层断岛、层重影。6 px 静态距离仅提示。
- 拆层重组与绑定后的静帧均和原画逐像素比较（8 位预乘 RGBA）：`original_material_composite_diff` 与 `original_rest_composite_diff` 各自须 `maxRGBA ≤ 2` 且 `pixelsOver2 == 0`。只容纳渲染舍入差，不授权改画；任何通道差大于 2 即拦截。补底或同步后重算 `preview-diagnostics.json` 的独立组数和 `motion_floor`，按 [官网动作基准](../../../docs/contracts/torchlight-2d-motion-reference.json) 检查适用类别；不足不能靠同步换通过。原画没有的部位按 [原图摘要清单](../../../docs/contracts/motion-source-inventory.json) 登记，不从当前缺件推断。100% 只计实际透明空洞或补底上的明显硬接缝；已补平且风格接近的像素不计，4K 门槛仍为 621 px。动态重影硬门不变，150% 仅定位。不通过附问题图进 `fix-list`，整批做完再集中处理；进清单超过总数一半就停下，请用户复查规则。

## 用户审核（R7）

交付 Studio 实时页；在检查页选择合同中的官网参考，生成当前版本的并排对比并交用户观看。未绑定当前版本的对比不能锁定或导出。附深浅底、首帧、全层图、最大转角局部、接缝与压力证据；检查头、四肢、武器接触，完整看一圈，抽样图不替代原速播放。不把机检或 Agent 自查当作用户决定；只标「自动检查通过，待用户审核」。批次可通过 `scripts/batch_portrait.py sync --batch …` 更新验收页，仅返修 `fix-list` 的待修项，不擅自解锁。

## 附加：点对点调整

只有用户在本窗口点名某张要用画布调整，或明确不满意并在本窗口触发时，才用画布拆层、补底或去底；批量默认流程不进入本节。不跨会话代派，不复用过期授权。先 `canvas_selection`，再用 `canvas_snapshot(libraryDiagnostics=true)`、`read_images(original)` 和授权映射实读原件；未挂载保留节点，按[局部返修](references/rerun-and-troubleshooting.md)说明恢复方法。用工作区附件创建新节点，引用变化时核对后最多再放一次，不读取旧选中节点。

- 拆层只送合画主体，不递归重拆，不重画独立 4K/8K 附件。`canvas_split_layers` 回件先过 `scripts/canvas_handoff.py import-layers` 的 `quality_gate`，再对照重组与逐层原像素；拒收对齐失败、大块漏件、改脸改甲、克隆重影和脏边。用真实回执和原件，不用截图、预览或伪造回执。
- 补底用 `prepare-edit-crop` 裁局部并带掩码；`canvas_edit_image` 只补遮挡后层，随后用 `apply-edit-patch --crop-meta …` 对齐入库，按需加 `--replace-occluded`、`--alpha-mode inpaint_alpha`。不补透明空域，不改可见原画。去底或补底回件核实真实透明通道，棋盘格或不透明底先剥除，再用深浅底检查边缘。

## 导出（R7）

仅在用户明确审核并授权导出后执行。脚本需要真实签收文件，不代填。官网默认双档：8 秒 60 fps（480 帧），自动裁透明边，左右拼装的预乘 RGB 与 Alpha、H.264／BT.709，拼接宽 ≤3840，输出 `idle-high-packed.mp4`、`idle-mobile-packed.mp4`、`poster.webp` 和 `media.json`。工作台可选 4K、自定义、VP9 WebM、Spine 4.2 ZIP、MP4 或独立 HTML；经批准的锁定项才由 `scripts/batch_portrait.py export --batch …` 导出并出 manifest。
