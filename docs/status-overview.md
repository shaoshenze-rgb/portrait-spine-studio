# 现状速览（2026-12-16）

一页入口：当前主流程有哪几步、每步对应哪个脚本/页面、已知问题清单（只列不修）。
本文只描述仓库与流程本身；具体批次的交付进度、锁定状态与单张返修口径属于运营数据，不进公开仓。

## 主流程

| 步骤 | 做什么 | 入口（脚本/页面） |
| --- | --- | --- |
| 1. 建档 | 扫立绘文件夹建批次任务，抠底/PSD 取透明底 | `scripts/batch_portrait.py init --input-dir …`；单张 `scripts/portrait_task.py prepare` |
| 2. 拆层入库 | PSD 原层优先；合成图用画布 AI 拆层（混合入库通道）；入库与验收共用单一 `src/pipeline/partition.py` | `scripts/canvas_handoff.py import-layers` / `plan-occluded-backing` / `ingest-occluded-backing`；规则见 `.agents/skills/portrait-spine-idle/references/psd-ownership-rules.md` |
| 3. 绑定 | 自动支点（胯部铰点）、软链根、相位赋值、rig 构建 | `scripts/zero_canvas_bind.py` → `scripts/zero_canvas_produce.py`；离线出片 `scripts/canvas_to_spine.py --auto-calibrate` |
| 4. 门禁检查 | H1–H5 硬门 + L2 黄灯提示（motion_floor、backing 对照、关节铰点提示）+ L3 证据 | `src/gates/contract.py` / `joint_dislocation.py` / `produce_tail.py`；Studio 批量页红绿灯 |
| 5. 人工审核 | Studio 实时播放、滑块微调、签收锁定 | `python3 bin/start-studio.py --port 8765`；单张 `/?job=<id>`，批量 `/?batch=<id>` |
| 6. 导出 | 火炬官网规格五件套（60fps/480帧/左彩右灰/AV1+H264×桌面+手机/poster.webp） | `scripts/torchlight_spec_batch.py` → `torchlight_spec_export.py` → `torchlight_spec_verify.py`；重压 `torchlight_spec_reencode_av1.py`；打包 `torchlight_spec_package.py` + `torchlight_spec_selfcheck.py`。运营输入（各角色 rig 路径、锁定状态、候选替换标记、清单模板、交付目录）一律经 `--ops`/`--pkg`/`--staging`/`--template` 参数传入，不写死在仓内 |
| 7. 其他导出格式 | 4K / VP9 / Spine 4.2 ZIP / 独立 HTML（Studio 工作台） | `scripts/batch_portrait.py export`（需已锁定项） |

## 已知问题清单（代码与流程层面，只列不修）

1. 旧版签收可能没有骨架摘要（`spine_sha256`）字段：此类签收在 Studio 重启后批量页不再显示「已签收例外」标签；且按现行结构硬门规则不能重新签收（签收不再跳过结构硬门），只能换发新版预览重新验收。
2. 桌面 AV1 体积可能超过 4 MiB 参考上限：自适应 CRF 到画质底线（38）后不再降质，需在清单与自检报告如实记录实测体积。
3. 关节铰点 d(t) 测量对接触带 >40px、平移为主、转角 <1° 的关节一律标「未测」；检测端只作人工提示，永不判红。
4. 细小肩缝碎片（单关节 2–4 帧三角锯齿）像素级关节测量可能测不出（位移为 0），依赖人工目检。
5. 交付用的 3840×2160 母版定位坐标（matrix/clip）不在导出侧反推，由交付对接方按准确静态坐标回填。
6. 多特性子目录结构（`heroes/<id>/motion/<特性号>/`）是美术侧建议，需开发在 hero.json `traits[].motion` 指向并确认。
7. `motion_floor` 动作幅度是 L2 黄灯披露项，批量页多数件黄灯属预期，不是失败；官网并排视频是可选支持证据，未做时导出包内披露「未做官网并排对比」。
8. 画布 `split-layers` 对全身融合单叶可能整身不拆，属画布能力边界，需要人工改走补画/局部修补流程。

## 已归档（不在主链）

- `scripts/remeasure_motion_reference.py`（motion_floor 降黄灯后零引用）与 `scripts/torchlight_spec_registration.py`（母版坐标配准反推已取消、从未运行）已移出仓库归档，不再维护。
- `canvas_repair_workflow.py` / `connection_diagnostics.py` 早已冻结，非主链门禁。
