# 通用画布拆层和点对点调整

> 从 SKILL.md 下沉（2026-12-16 仓库清理），内容未改动。

只有合成图时按用户在本任务授权的范围调用画布拆层，单张额外补底或去底按用户点名执行。先 `canvas_selection`，再用 `canvas_snapshot(libraryDiagnostics=true)`、`read_images(original)` 和授权映射实读原件。未挂载时保留节点，按[局部返修](references/rerun-and-troubleshooting.md)说明恢复。用工作区附件创建新节点，引用变化时核对后最多再放一次。

- 拆层只送合画主体，不递归重拆，不重画独立 4K/8K 附件。`canvas_split_layers` 回件先过 `scripts/canvas_handoff.py import-layers` 的 `quality_gate`，再对照重组与逐层原像素；拒收对齐失败、大块漏件、改脸改甲、克隆重影和脏边。用真实回执和原件，不用截图、预览或伪造回执。
- **拆层输入必须是剥离其他 PSD 层后的「纯融合单叶」**。PSD 已独立分层的部分（头饰、肩翼、披风、武器、手脚等）严禁随裁图一起送进画布：从整张合成图裁块会让这些已分层件抢占画布拆层名额、目标融合件整件漏拆（26 号实测：按合成图裁块送拆后，拆出的是皇冠/肩翼/腰甲等噪声，目标躯干+双臂右臂覆盖 0%）。正确做法：先把目标融合叶在 PSD 里单独重排到工作原图坐标系（其他叶全部剥离），再按其 alpha 包围盒裁切输入。
- **输入裁图尺寸硬约束**：`input_crop` 的宽与高必须均为偶数、长边不超过 4096 px；长边超 4096 的原图按批次惯例先把工作原图整体缩到长边 4096（如 11 号 4548→4096、19 号 7886→4096）再在该坐标系内裁切。奇数边或超 4K 图会被画布端静默重编码或补边，ownership 验真的字节相等性与注册变换随之错位。
- **画布单次拆层的真实能力边界**：对全身焊死在单一图层、横向悬浮或结构复杂的融合叶，画布 `split-layers` 可能整身不拆（25 号实测：仅回底图+1 个与整身轮廓完全重合的未拆层）。质量门报 `insufficient_aligned_layers` 或漏件拒收时直接判为画布能力边界，登记进待调整清单，不盲目重复消耗画布次数，更不手调参数凑数。
- **遮挡补底主链路（occluded-backing，2026-12-09 起标准做法）**：被上层部件静止遮住的 rear 件缺底时，走统一契约而不是离线补丁：
  1. `python scripts/canvas_handoff.py plan-occluded-backing --run-dir <run>/zero-canvas --piece <rear>` 自动导出裁图、全幅二值遮挡掩码和中文补全 prompt（域 = 上层不透明覆盖 ∩ rear 支撑膨胀带）。接缝位移超本地补底上限或无 donor 时 `zero_canvas_produce` 会把 entries 写进 `run/occluded-backing-todo.json`，按它逐条 plan。
  2. 把裁图上板后对节点调 `canvas_edit_image` 用该 prompt 补画。
  3. `python scripts/canvas_handoff.py ingest-occluded-backing --run-dir … --piece … --edit-image <回件.png> --occluded-mask <掩码.png> --crop-bbox x,y,w,h [--model …] [--node-id …] [--check-out …]`：SIFT 配准（残差 ≤3px）、canonical replay 推导、**只在 rest-invisible 域（作品 alpha=255 且 z 序上层不透明覆盖）内、且 rear 纹理完全透明的像素**写入 AI 补画；可见像素 100% 字节不动，域外或 overwrite 直接 fail-closed。证据（backing/mask/receipt+SHA）落 `run/occluded-backing/`，写入 candidate-parts provenance 与 `ownership.json`/`canvas-intake/ownership.json` 的 `occluded_backing` 键，produce 时由 `verify_canvas_ownership` 逐字节重放验证。
  4. ingest 只更新 `candidate-parts.json` 与 ownership 证据链，**不会**改写 `joint-intake` 物证——必须先 `mv` 走旧 `joint-intake`（禁止 rm），重跑 `zero_canvas_bind`（用它按新纹理重新生成 parts.json 的 bbox/crop/SHA），再跑 `zero_canvas_produce` 才自动生效；`contour_backing` 的 flush 不会覆盖已有 AI 补画（alpha 非零即跳过）。跳过 rebind 直接 produce 会撞 `ExportApprovalError: Canvas材质字节或摘要变化`（20 号实测 2026-12-11）。
  5. **canvas 拆层链 ingest 必须显式传 `--parent node_id,raw_sha256,task_id` 血缘三元组**（三元组从 `canvas-intake/<cid>/verified*/import-report.json` 对应层取）；漏传时 produce 的 `replay_occluded_backing` 按 references 非空而 parents 为空 fail-closed，整批分层 invalid（29 号实测 2026-12-11）。纯 PSD 链无 canvas references，不需要 `--parent`。
  6. **补画合法域 = 画师原叶空白（painter-blank，2026-12-10 起硬语义）**：AI 补画只允许写进 rear 件被上层静止覆盖、且**画师原叶栅格 alpha ≤ 15** 的像素。画师已经画过的像素永远以原叶为准——即使解剖拆分把它分给了兄弟件（如 10 号颈下胸甲），也不接受 backing 改写；auto-bridge 的合成垫色不算画师内容，verified backing 可以替换它。`_backing_explains_diff` 按此逐像素判定：纹理与原叶的差异只有落在 painter-blank 域内才可由 backing 解释，否则 fail-closed。
  不适用：开放空气补画（如 scarf 尾尖后方延伸）——没有任何上层覆盖，静止会改变画面，契约明确拒绝（11 号 fillhole 实测被拒）。画师把整片身体画满的解剖拆分角色（10/11 号实测）painter-blank 域为 0，没有可补的合法 AI backing 域，「无域可补」是正确结论不是缺陷。补底以外的去底或半透明 FX 沿用 `apply-edit-patch --alpha-mode inpaint_alpha`。不补透明空域，不改可见原画。

