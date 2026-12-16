# 现状速览（2026-12-16）

一页入口：当前主流程有哪几步、每步对应哪个脚本/页面、已知问题清单（只列不修）。

## 主流程

| 步骤 | 做什么 | 入口（脚本/页面） |
| --- | --- | --- |
| 1. 建档 | 扫立绘文件夹建批次任务，抠底/PSD 取透明底 | `scripts/batch_portrait.py init --input-dir …`；单张 `scripts/portrait_task.py prepare` |
| 2. 拆层入库 | PSD 原层优先；合成图用画布 AI 拆层（混合入库通道）；入库与验收共用单一 `src/pipeline/partition.py` | `scripts/canvas_handoff.py import-layers` / `plan-occluded-backing` / `ingest-occluded-backing`；规则见 `.agents/skills/portrait-spine-idle/references/psd-ownership-rules.md` |
| 3. 绑定 | 自动支点（胯部铰点）、软链根、相位赋值、rig 构建 | `scripts/zero_canvas_bind.py` → `scripts/zero_canvas_produce.py`；离线出片 `scripts/canvas_to_spine.py --auto-calibrate` |
| 4. 门禁检查 | H1–H5 硬门 + L2 黄灯提示（motion_floor、backing 对照、关节铰点提示）+ L3 证据 | `src/gates/contract.py` / `joint_dislocation.py` / `produce_tail.py`；Studio 批量页红绿灯 |
| 5. 人工审核 | Studio 实时播放、滑块微调、签收锁定 | `python3 bin/start-studio.py --port 8765`；单张 `/?job=<id>`，批量 `/?batch=<id>` |
| 6. 导出 | 火炬官网规格五件套（60fps/480帧/左彩右灰/AV1+H264×桌面+手机/poster.webp） | `scripts/torchlight_spec_batch.py` → `torchlight_spec_export.py` → `torchlight_spec_verify.py`；重压 `torchlight_spec_reencode_av1.py`；打包 `torchlight_spec_package.py` + `torchlight_spec_selfcheck.py` |
| 7. 其他导出格式 | 4K / VP9 / Spine 4.2 ZIP / 独立 HTML（Studio 工作台） | `scripts/batch_portrait.py export`（需已锁定项） |

## 当前批次状态

- 01–09 初批：已锁定，导出完成。
- 10–31（批 `b_20261207_064826_9e83a4`）：待用户过目；18 号已按用户拍板换胯部支点新版（未锁）；22 号为已签收例外（导出带例外标记）。
- 31 张火炬五件套已交付（`torchlight-motion-20261216`，已冻结）；返修件放 `torchlight-motion-20261216-redo/`。

## 已知问题清单（只列不修）

1. 18 号新版（胯部支点）已产出但**仍未锁定**（2026-12-16 时点），8765 挂页替换由 lead 侧 #9 执行，与本仓库无关但影响过目口径。
2. 22 号红点例外：`rgbOnlyDeviationPx` 522，靠签收 sha 放行导出；补底对照有拉长条纹（H3 类）。**已知遗留**：22 号旧签收没有骨架摘要（`spine_sha256`），Studio 重启后批量页不再显示「已签收例外」标签；且按当前结构硬门规则不能重新签收（签收不再跳过结构硬门，2026-12-16 起生效），换发新版预览重出是当前唯一出路。
3. 04/17/28 桌面 AV1 超 4 MiB 规格上限，已重压到 ≤4.000 MiB 放 redo 目录，待老板助手换入交付包。
4. 31 号原 rig 丢漂浮药瓶与绿辉光，已用 30 号 rig + 胸口像素替换重做，redo 目录待换。
5. 25 号右臂关节第 2–4 帧肩缝锯齿状三角碎片（关节测量 0px 测不出，人工观察点）；25 号补底对照图左半有拉长条纹补底。
6. 交付包 `matrix`/`clip`（3840×2160 母版坐标）留空，待老板助手按准确静态坐标回填。
7. 多特性子目录结构（`heroes/<id>/motion/<特性号>/`）是美术侧建议，需开发在 hero.json `traits[].motion` 指向并确认。
8. 关节铰点 d(t) 测量对接触带 >40px、平移为主、转角 <1° 的关节一律标「未测」；检测端只作人工提示，永不判红。
9. `motion_floor` 已降为 L2 黄灯，批量页多数件黄灯属预期，不是失败。
10. 画布 `split-layers` 对全身融合单叶可能整身不拆（25 号实测），属画布能力边界。

## 已归档（不在主链）

- `scripts/remeasure_motion_reference.py`（motion_floor 降黄灯后零引用）与 `scripts/torchlight_spec_registration.py`（3840 配准被老板取消、从未运行）移至 `~/Documents/claude_code_ssz/archive/portrait-spine-cleanup-2026-12-16/`。
- `canvas_repair_workflow.py` / `connection_diagnostics.py` 早已冻结，非主链门禁。
