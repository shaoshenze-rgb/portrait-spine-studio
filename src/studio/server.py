"""Local offline HTTP server for Portrait Spine Studio (Python 3.9 stdlib only).

Serves:
- `/`                -> `src/studio/web/`
- `/player/<path>`   -> `src/player/<path>`
- `/jobs/<id>/<path>`-> `<work_dir>/<id>/<path>`

API endpoints:
- `GET  /api/health`
- `POST /api/jobs`
- `GET  /api/jobs/<job_id>`
- `POST /api/jobs/<job_id>/continue`
- `POST /api/jobs/<job_id>/retry`
- `POST /api/jobs/<job_id>/discard`
- `POST /api/jobs/<job_id>/adjust`
- `POST /api/jobs/<job_id>/export`
- `POST /api/jobs/<job_id>/refine-mask`
"""
from __future__ import annotations

import argparse
import base64
import copy
from contextlib import contextmanager
import datetime
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from src.export.export_profile import export_job_with_profile, normalize_export_profile
from src.export.exporter import export_default_package, export_transparent_web, export_standalone_html
from src.studio.batch_manager import (
    BatchItemLockedError,
    BatchItemNotFoundError,
    BatchManager,
    BatchNotFoundError,
    export_catalog_metadata,
)
from src.gates.audit import GateFailureError, run_audit
from src.mivo.adapter import (
    FileBackedMivoAdapter,
    MivoCanvasAdapter,
    MivoCanvasError,
    StageRunner,
    TransparentInputAdapter,
)
from src.pipeline.build_rig import build_rig
from src.pipeline.preprocess import MAX_LONG_EDGE, MAX_LONG_EDGE_4K, preprocess_portrait
from src.pipeline.presets import list_presets
from src.pipeline.split_parts import split_parts

from .auto_spec import BONE_ROLE_COLORS, apply_rig_edits, build_default_specs, sanitize_character_name
from .nl_adjust import apply_spec_patch, classify_and_polish_adjustment
from .vision_provider import CindyVisionProvider, ConversationHandoffProvider, VisionProviderError

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parent / "web"

_CANVAS_ROLES = {
    'head': '头部', 'face': '面部', 'torso': '躯干', 'body': '身体', 'pelvis': '腰胯',
    'weapon': '武器', 'prop': '悬浮道具', 'arm': '手臂', 'upper_arm': '上臂', 'forearm': '前臂',
    'hand': '手部', 'upper_leg': '大腿', 'lower_leg': '小腿', 'leg': '腿部', 'foot': '脚部',
    'hair': '头发', 'cloth': '布料', 'cape': '披风', 'soft_accessory': '软饰件', 'tail': '尾部',
    'armor': '护甲', 'effect_group': '特效', 'fin': '鳍饰', 'fish_tail': '鱼尾',
}


def _canvas_label(part, module):
    for label in (part.get('label'), module.get('label')):
        if isinstance(label, str) and label.strip():
            return label.strip()[:60]
    tokens = set(re.split(r'[_-]+', module['id'].lower()))
    side = {'L': '左', 'R': '右'}.get(module.get('side'), '')
    if not side:
        side = '左' if tokens & {'l', 'left'} else '右' if tokens & {'r', 'right'} else ''
    role = module.get('role')
    if role in ('cloth', 'cape', 'soft_accessory'):
        if 'scarf' in tokens:
            return side + ('围巾飘尾' if 'tail' in tokens else '领口围巾' if 'neck' in tokens else '围巾')
        if tokens & {'flap', 'skirt', 'coat'}:
            return side + ('侧后衣摆' if side and 'back' in tokens else '后衣摆' if 'back' in tokens else '前衣摆' if 'front' in tokens else '衣摆')
    return side + _CANVAS_ROLES.get(role, '饰件')


def _canvas_workbench_files(destination, parts, spec, spine_file):
    """Expose an editable rig without adding disabled slots to the exported rig."""
    rig_dir = destination / 'rig'
    spine = json.loads((rig_dir / spine_file).read_text())
    built = json.loads((rig_dir / 'rig-build-report.json').read_text())
    by_slot = {slot['name']: slot for slot in spine['slots']}
    attachments = {entry['part']: entry['bone'] for entry in built['attachments']}
    modules = {module['id']: module for module in spec['moduleContract']['modules']}
    ratios = spec.get('canvas_motion_ratios', {})
    requests = spec.get('canvas_motion_requests', {})
    animated = spine.get('animations', {}).get('idle', {}).get('bones', {})
    rows = []
    spine['slots'] = []
    for part in sorted(parts, key=lambda piece: piece['drawOrder']):
        name, module_id = part['name'], part['moduleId']
        spine['slots'].append(by_slot.get(name) or {'name': name, 'bone': attachments[name], 'attachment': name})
        module = modules[module_id]
        driver = module
        while driver.get('motionProfile') == 'follow' and driver.get('parent') in modules:
            driver = modules[driver['parent']]
        has_motion = any(bone in animated for bone in [driver['bone'], *driver.get('softBones', [])])
        rows.append({'name': name, 'module': module_id, 'drawOrder': part['drawOrder'],
                     'part_class': module.get('partClass'),
                     'enabled': part.get('enabled', True), 'role': module['role'], 'side': module.get('side'),
                     'motion_type': module['motionType'], 'label': _canvas_label(part, module),
                     'motion_scale': module.get('motion_scale', 1.), 'driver_module': driver['id'],
                     'motion_adjustable': has_motion and driver.get('motion_scale', 1.) > 0,
                     'motion_ratio': requests.get(driver['id'], 1.), 'baked_motion_ratio':ratios.get(driver['id'], 1.),
                     'baked_motion_scale': driver.get('motion_scale', 1.) * ratios.get(driver['id'], 1.)})
    (rig_dir / 'live.spine.json').write_text(json.dumps(spine, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return rows
PLAYER_DIR = REPO_ROOT / "src" / "player"

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")


class StudioBusyError(RuntimeError):
    """Raised when a mutating job request arrives while another task holds the serial lock."""

    def __init__(self, active_job_id: Optional[str]):
        super().__init__(
            "当前已有任务正在执行中（单任务串行模式），请等待当前任务完成或放弃后再提交新任务。"
        )
        self.active_job_id = active_job_id


class JobNotFoundError(KeyError):
    """Raised when a requested job_id does not exist."""


class InvalidJobStateError(ValueError):
    """Raised when an action is invalid for the job's current state."""

    def __init__(self, message: str, http_status: int = 400, code: Optional[str] = None):
        super().__init__(message)
        self.http_status = http_status
        self.code = code


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _module_machine_clear(report: Dict[str, Any]) -> bool:
    quality = report.get("quality") or {}
    return quality.get("contractApplicable") is True and all(
        (quality.get(key) or {}).get("status") in ("pass", "not_applicable")
        for key in ("inputOwnership", "bindingMotion", "machineQC"))


def _normalize_parts_spec(raw: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if isinstance(raw, list):
        return [dict(p) for p in raw], {}
    if isinstance(raw, dict):
        parts = raw.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError("parts_spec 必须包含非空的 parts 列表")
        opts: Dict[str, Any] = {}
        if isinstance(raw.get("seams"), dict):
            seams_out = {}
            for k, v in raw["seams"].items():
                pair = tuple(k.split("|", 1)) if isinstance(k, str) and "|" in k else tuple(k)
                seams_out[pair] = v
            opts["seams"] = seams_out
        if isinstance(raw.get("pair_bands"), dict):
            bands_out = {}
            for k, v in raw["pair_bands"].items():
                pair = tuple(k.split("|", 1)) if isinstance(k, str) and "|" in k else tuple(k)
                bands_out[pair] = int(v)
            opts["pair_bands"] = bands_out
        for k in ("opaque_threshold", "excl_px", "feather_px", "min_island_px"):
            if k in raw:
                opts[k] = int(raw[k])
        if raw.get("module_contract") is not None:
            opts["module_contract"] = copy.deepcopy(raw["module_contract"])
        return [dict(p) for p in parts], opts
    raise ValueError("parts_spec 必须是列表或包含 parts 的对象")


def _decode_image_base64(raw_b64: str) -> bytes:
    if not raw_b64 or not isinstance(raw_b64, str):
        raise ValueError("缺少有效的 image_base64 图片数据")
    payload = raw_b64.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        data = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise ValueError(f"图片 Base64 解码失败：{exc}") from exc
    if not data:
        raise ValueError("上传图片内容为空")
    return data



def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s 必须是有限数字" % label)
    if not math.isfinite(value):
        raise ValueError("%s 必须是有限数字" % label)
    return float(value)


def _as_point_list(raw: Any, label: str) -> list:
    if not isinstance(raw, list):
        raise ValueError("%s 必须是点列表" % label)
    out = []
    for i, pt in enumerate(raw):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError("%s[%d] 必须是长度为 2 的 [x, y]" % (label, i))
        x = _finite_number(pt[0], "%s[%d][0]" % (label, i))
        y = _finite_number(pt[1], "%s[%d][1]" % (label, i))
        out.append([x, y])
    return out


def _as_box(raw: Any) -> list:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("box 必须是 4 个数字")
    box = [_finite_number(v, "box[%d]" % i) for i, v in enumerate(raw)]
    x1, y1, x2, y2 = box
    if not (x2 > x1 and y2 > y1):
        raise ValueError("box 必须满足 x2 > x1 且 y2 > y1")
    return box

def _initial_stages() -> List[Dict[str, str]]:
    return [
        {"id": "preprocess", "label": "输入预处理（<=2400px 缩放）", "status": "pending"},
        {"id": "mivo", "label": "透明输入 / 抠图结果校验", "status": "pending"},
        {"id": "vision", "label": "当前 Cindy 对话规划完整模块", "status": "pending"},
        {"id": "split_parts", "label": "完整模块分件与遮挡校验", "status": "pending"},
        {"id": "bind_rig", "label": "骨骼绑定效果预览与编辑", "status": "pending"},
        {"id": "build_rig", "label": "保形轻摆与软模块轻弯", "status": "pending"},
        {"id": "audit", "label": "模块、接触与运动质量检查", "status": "pending"},
    ]


class StudioJobManager:
    """Thread-safe single-task serial job manager backed by `<work_dir>/<job_id>/`."""

    def __init__(
        self,
        work_dir: Union[str, Path],
        *,
        mivo_handoff_dir: Optional[Union[str, Path]] = None,
        audit_samples: int = 12,
        stress_samples: int = 6,
        vision_provider: Optional[Any] = None,
        vision_connection_path: Optional[Union[str, Path]] = None,
        refine_runner: Optional[Callable[..., Any]] = None,
    ):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.mivo_handoff_dir = Path(mivo_handoff_dir).resolve() if mivo_handoff_dir else None
        self.audit_samples = audit_samples
        self.stress_samples = stress_samples
        self.vision_provider = vision_provider if vision_provider is not None else ConversationHandoffProvider()
        self.refine_runner = refine_runner

        self._exec_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._tweak_threads: Dict[str, threading.Thread] = {}
        self._signoff_threads: Dict[str, threading.Thread] = {}
        self._active_job_id: Optional[str] = None
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self.batch_manager = BatchManager(self.work_dir)
        self._batch_export_lock = threading.Lock()
        self._batch_export_states: Dict[str, Dict[str, Any]] = {}
        self._restore_persisted_jobs()

    def health(self) -> Dict[str, Any]:
        from src.gates.module_quality import RULES_VERSION
        with self._state_lock:
            return {
                "ok": True,
                "busy": self._exec_lock.locked(),
                "active_job_id": self._active_job_id,
                "work_dir": str(self.work_dir),
                "presets": list_presets(),
                "vision_provider": self.vision_provider.source,
                "analysis_contract_version": getattr(self.vision_provider, "required_contract_version", 2),
                "module_qc_rules_version": RULES_VERSION,
                "portrait_review_rules": "p4-human-review-two-gates",
                "legacy_diagnostic_mode": bool(getattr(self.vision_provider, "diagnostic_mode", False)),
            }

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            return self._public_view(job)

    def _public_view(self, job: Dict[str, Any]) -> Dict[str, Any]:
        contract = job.get("module_contract") or {}
        review_images = {}
        semantic_binding = None
        manifest_path = Path(job["job_dir"]) / "review-modules/module-review.json"
        if contract.get("version") == 2 and manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                from .module_contract import contract_fingerprint
                current_source_sha = hashlib.sha256((Path(job["job_dir"]) / "matted.png").read_bytes()).hexdigest()
                current_analysis_sha = hashlib.sha256((Path(job["job_dir"]) / "vision/vision.json").read_bytes()).hexdigest()
                if (manifest.get("contract_sha256") == contract_fingerprint(contract)
                        and manifest.get("source_sha256") == contract.get("input_sha256") == current_source_sha
                        and manifest.get("analysis_sha256") == current_analysis_sha):
                    review_images = {item["id"]: self._job_url(job["job_id"], "review-modules/" + item["id"] + "-comparison.jpg")
                                     for item in manifest.get("modules", [])
                                     if item.get("id") in {m["id"] for m in contract["modules"]}
                                     and (manifest_path.parent / (item["id"] + "-comparison.jpg")).is_file()}
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Missing/stale review images never count as completed visual review.
            try:
                from src.gates.review_binding import module_review_binding
                semantic_binding = module_review_binding(job["job_dir"], contract)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        modules = [{
            "id": module.get("id"), "role": module.get("role"),
            "motion_type": module.get("motion_type"), "parent": module.get("parent"),
            "motion": module.get("motion"), "pivot": module.get("pivot"),
            "piece_count": len(module.get("pieces") or []),
            "static_reason": module.get("static_reason"),
            "comparison_url": review_images.get(module.get("id")),
        } for module in contract.get("modules", [])]
        return {
            "canvas_mode": job.get("canvas_mode", False),
            "canvas_revision": job.get("canvas_revision"),
            "canvas_signed": bool(job.get('canvas_signoff')),
            "human_override": job.get('human_override') is True,
            "canvas_layers": copy.deepcopy(job.get("canvas_layers", [])),
            "part_class_feedback": copy.deepcopy(job.get("part_class_feedback", {})),
            "general_rig_attempts": copy.deepcopy(job.get("general_rig_attempts", [])),
            "canvas_checks": copy.deepcopy(job.get("canvas_checks", {})),
            "human_preview": self._human_preview_result(job),
            "agent_review_status": self._agent_review_status(job),
            "motion_floor_required": self._motion_floor_required(job.get("job_id")),
            "reference_comparison_url": self._reference_comparison_url(job),
            "batch_preview_status": self._batch_preview_status(job),
            "canvas_diagnostics": copy.deepcopy(job.get("canvas_diagnostics", {})),
            "canvas_preview_html": job.get("canvas_preview_html"),
            "canvas_seam_preview": job.get("canvas_seam_preview"),
            "canvas_live_rig_url": job.get("canvas_live_rig_url"),
            "canvas_global_motion_scale": job.get("canvas_global_motion_scale", 1.),
            "canvas_diagnostics_url": job.get("canvas_diagnostics_url"),
            "canvas_all_layers_url": job.get("canvas_all_layers_url"),
            "locked": bool(job.get("locked", False)),
            "locked_at": job.get("locked_at"),
            "locked_revision": job.get("locked_revision"),
            "locked_rig_version": job.get("locked_rig_version"),
            "max_long_edge": int(job.get("max_long_edge") or MAX_LONG_EDGE),
            "batch_id": job.get("batch_id"),
            "job_id": job["job_id"],
            "character": job["character"],
            "filename": job["filename"],
            "status": job["status"],
            "preset": job["preset"],
            "gain": job["gain"],
            "pause_after_split": job["pause_after_split"],
            "pause_before_animation": job.get("pause_before_animation", False),
            "pose_type": (job.get("rig_spec") or {}).get("pose_type", "grounded"),
            "matted_url": job.get("matted_url"),
            "bone_count": len((job.get("rig_spec") or {}).get("bones", [])),
            "part_names": [p["name"] for p in (job.get("parts_spec") or {}).get("parts", [])] if isinstance(job.get("parts_spec"), dict) else [],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "stages": copy.deepcopy(job["stages"]),
            "resize_notice": job["resize_notice"],
            "warnings": copy.deepcopy(job.get("warnings") or []),
            "semantic_source": job.get("semantic_source", "pending"),
            "vision_metadata": copy.deepcopy(job.get("vision_metadata") or {}),
            "analysis_request": copy.deepcopy(job.get("analysis_request")),
            "module_contract_version": contract.get("version"),
            "module_review_binding": semantic_binding,
            "module_review": copy.deepcopy(job.get("module_review")),
            "modules": modules,
            "connections": copy.deepcopy(contract.get("connections", [])),
            "occlusions": [{key: item.get(key) for key in ("front", "back", "completion")}
                           for item in contract.get("occlusions", [])],
            "analysis_issues": copy.deepcopy(job.get("analysis_issues") or []),
            "visual_review": copy.deepcopy(job.get("visual_review")),
            "review_binding": copy.deepcopy(job.get("review_binding")),
            "quality": copy.deepcopy((job.get("health_report") or {}).get("quality")),
            "matting_source": job.get("matting_source", "pending"),
            "matting_metadata": copy.deepcopy(job.get("matting_metadata") or {}),
            "preprocess": copy.deepcopy(job["preprocess"]),
            "health_report": copy.deepcopy(job["health_report"]),
            "rig_url": job["rig_url"],
            "health_report_url": job["health_report_url"],
            "part_map_url": job["part_map_url"],
            "rig_version": job["rig_build_count"],
            "split_run_count": job["split_run_count"],
            "rig_build_count": job["rig_build_count"],
            "stage_error": copy.deepcopy(job["stage_error"]),
            "preserved_intermediates": copy.deepcopy(job["preserved_intermediates"]),
            "adjustment_log": copy.deepcopy(job["adjustment_log"]),
            "exports": copy.deepcopy(job["exports"]),
            "rig_mask_overlay_url": self._rig_mask_overlay_url(job),
            "tweak_state": copy.deepcopy(job.get("tweak_state")),
            "signoff_state": copy.deepcopy(job.get("signoff_state")),
            # Non-canvas jobs have no acceptance recheck. Reporting
            # recheck_done false there disables their lock button forever.
            "recheck_done": (not job.get("canvas_mode")) or bool(
                (job.get("remeasured") or {}).get("rig_version") == job.get("rig_build_count")
                and not (job.get("remeasured") or {}).get("error")),
            "recheck_error": (job.get("remeasured") or {}).get("error") if job.get("canvas_mode") else None,
            # Canonical H1–H5 only. Unmeasured human gates and L2 yellows
            # (motion floor, pressure) are not a reason to take the override.
            "hard_red": bool(job.get("canvas_mode")) and self._canonical_hard_red(job),
        }

    def _set_stage(self, job: Dict[str, Any], stage_id: str, status: str) -> None:
        with self._state_lock:
            for st in job["stages"]:
                if st["id"] == stage_id:
                    st["status"] = status
                    break
            job["updated_at"] = _now_iso()

    def _job_url(self, job_id: str, rel_posix: str) -> str:
        clean = rel_posix.lstrip("/")
        return f"/jobs/{job_id}/{clean}"

    def _make_mivo_adapter(self, simulate_error: bool) -> MivoCanvasAdapter:
        if simulate_error:
            raise MivoCanvasError("Injected Mivo auto_matting failure", code="MIVO_SERVICE_UNAVAILABLE")
        if self.mivo_handoff_dir is not None:
            return FileBackedMivoAdapter(self.mivo_handoff_dir)
        return TransparentInputAdapter()

    def _assert_unlocked(self, job: Dict[str, Any]) -> None:
        if (job.get('locked') or job.get('batch_lock_owner')
                or (job.get('job_id') and self.batch_manager.find_item_by_job_id(job['job_id'], locked_only=True))):
            raise InvalidJobStateError(
                "该角色已确认锁定，禁止修改；如需返修请先在界面点击「解锁」。",
                409,
                code="JOB_LOCKED",
            )

    @contextmanager
    def _job_publish_guard(self, job):
        with self._state_lock, self.batch_manager.transaction():
            self._assert_unlocked(job)
            yield

    @contextmanager
    def _in_place_job_write(self, job_id):
        self._acquire_serial(job_id)
        try:
            with self._state_lock:
                job = self._jobs.get(job_id)
                if job is None:
                    raise JobNotFoundError(job_id)
                with self._job_publish_guard(job):
                    yield job
        finally:
            self._release_serial()

    def _restore_persisted_jobs(self) -> None:
        if not self.work_dir.is_dir():
            return
        for child in sorted(self.work_dir.iterdir()):
            if not child.is_dir() or child.name in ("batches", "models"):
                continue
            state_file = child / "job-state.json"
            status_file = child / "job-status.json"
            try:
                if state_file.is_file():
                    data = json.loads(state_file.read_text(encoding="utf-8"))
                    jid = str(data.get("job_id") or child.name)
                    data["job_id"] = jid
                    data["job_dir"] = str(child)
                    self._recover_interrupted_async_states(data)
                    data.setdefault("locked", False)
                    data.setdefault("rig_build_count", 0)
                    data.setdefault("split_run_count", 0)
                    data.setdefault("adjustment_log", [])
                    data.setdefault("exports", {})
                    data.setdefault("warnings", [])
                    data.setdefault("stages", _initial_stages())
                    data.setdefault("preserved_intermediates", {})
                    self._discard_unbound_canvas_output(data)
                    self._jobs[jid] = data
                elif status_file.is_file():
                    pub = json.loads(status_file.read_text(encoding="utf-8"))
                    jid = str(pub.get("job_id") or child.name)
                    pub["job_id"] = jid
                    pub["job_dir"] = str(child)
                    pub.setdefault("input_path", str(child / "input" / str(pub.get("filename") or "portrait.png")))
                    pub.setdefault("locked", False)
                    pub.setdefault("rig_build_count", 0)
                    pub.setdefault("split_run_count", 0)
                    pub.setdefault("adjustment_log", [])
                    pub.setdefault("exports", {})
                    pub.setdefault("warnings", [])
                    pub.setdefault("stages", _initial_stages())
                    pub.setdefault("preserved_intermediates", {})
                    if pub.get("canvas_mode") and not pub.get("canvas_output"):
                        revs = sorted(child.glob("canvas-r*"), key=lambda p: int(p.name.split("-r")[-1]) if p.name.split("-r")[-1].isdigit() else 0)
                        if revs:
                            pub["canvas_output"] = str(revs[-1])
                            pub.setdefault("canvas_revision", len(revs))
                    self._discard_unbound_canvas_output(pub)
                    self._jobs[jid] = pub
            except Exception:
                continue

    @staticmethod
    def _recover_interrupted_async_states(data):
        """A restart can never finish a background bake or recheck. Mark any
        in-flight state as interrupted so the page stops waiting and the user
        can simply save or sign off again; the last finished revision on disk
        was never touched by the interrupted run."""
        interrupted = '上次操作因服务重启中断。上一次完成的版本不受影响，请重新点一次同样的按钮即可。'
        tweak = data.get('tweak_state')
        if isinstance(tweak, dict) and tweak.get('status') in ('queued', 'running'):
            tweak.update(status='failed', error=interrupted, finished_at=_now_iso())
        signoff = data.get('signoff_state')
        if isinstance(signoff, dict) and signoff.get('status') == 'running':
            signoff.update(status='failed', error=interrupted, finished_at=_now_iso())

    def _acquire_serial(self, job_id: str, *, wait: bool = False, timeout: float = 180.0) -> None:
        acquired = self._exec_lock.acquire(blocking=True, timeout=timeout) if wait else self._exec_lock.acquire(blocking=False)
        if not acquired:
            raise StudioBusyError(self._active_job_id)
        with self._state_lock:
            self._active_job_id = job_id

    def _release_serial(self) -> None:
        with self._state_lock:
            self._active_job_id = None
        if self._exec_lock.locked():
            self._exec_lock.release()

    def _persist_job_meta(self, job: Dict[str, Any]) -> None:
        job_dir = Path(job["job_dir"])
        pub = self._public_view(job)
        (job_dir / "job-status.json").write_text(
            json.dumps(pub, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        state = self._persistable_job_state(job)
        tmp_state = job_dir / "job-state.json.tmp"
        tmp_state.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_state, job_dir / "job-state.json")

    @staticmethod
    def _persistable_job_state(job):
        return {key: value for key, value in job.items() if not key.startswith('_')}

    def _review_binding(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Bind a visual decision to the exact accepted plan and generated image/rig files."""
        from src.gates.review_binding import actual_review_binding
        job_dir = Path(job["job_dir"])
        rig_dir = job_dir / "rig"
        plan_path = job_dir / "vision/vision.json"
        plan_bytes = plan_path.read_bytes()
        if _canonical_digest(json.loads(plan_bytes)) != _canonical_digest(job.get("module_contract")):
            raise InvalidJobStateError("磁盘模块规划与本次已接受分析不一致，请重新提交分析。")
        return actual_review_binding(rig_dir, source_image=job_dir / "matted.png",
                                     analysis_file=plan_path, job_id=job["job_id"])

    def _run_pipeline_stages(
        self,
        job: Dict[str, Any],
        *,
        start_from: str = "preprocess",
        stop_after_split: bool = False,
        simulate_mivo_error: bool = False,
        simulate_delay_ms: int = 0,
    ) -> Dict[str, Any]:
        job_id = job["job_id"]
        job_dir = Path(job["job_dir"])
        input_path = Path(job["input_path"])
        preprocessed_path = job_dir / "preprocessed.png"
        matted_path = job_dir / "matted.png"
        parts_dir = job_dir / "parts_out"
        rig_dir = job_dir / "rig"

        runner = StageRunner(job_dir)
        # Seed runner with any previously preserved intermediates
        for k, v in job["preserved_intermediates"].items():
            runner.intermediates[k] = v

        order = ["preprocess", "mivo", "vision", "split_parts", "bind_rig", "build_rig", "audit"]
        start_idx = order.index(start_from)

        # Invalidate acceptance before a rebuild can fail. Preserve the prior report
        # as history, while both the HTTP view and low-level exporters see it revoked.
        previous_report = rig_dir / "health-report.json"
        if previous_report.is_file():
            from src.gates.module_quality import recompute_quality
            raw = previous_report.read_bytes()
            history = job_dir / "history"
            history.mkdir(parents=True, exist_ok=True)
            archived = history / ("health-report-" + uuid.uuid4().hex + ".json")
            archived.write_bytes(raw)
            runner.record_intermediate("previous_health_report", archived)
            try:
                invalidated = json.loads(raw)
            except (ValueError, UnicodeError):
                invalidated = {"version": "2.0", "quality": {"contractApplicable": False}}
            invalidated["status"] = "needs_review"
            quality = invalidated.setdefault("quality", {})
            quality["visual"] = {"status": "pending", "required": True,
                                 "reasons": ["A new build or audit was requested; prior acceptance is invalidated"]}
            recompute_quality(invalidated)
            invalidated["invalidatedAt"] = _now_iso()
            previous_report.write_text(json.dumps(invalidated, ensure_ascii=False, indent=2), encoding="utf-8")

        with self._state_lock:
            job["status"] = "running"
            job["stage_error"] = None
            job["health_report"] = None
            job["health_report_url"] = None
            job["visual_review"] = None
            job["review_binding"] = None
            job["exports"] = {}
            if start_idx <= order.index("build_rig"):
                job["rig_url"] = None
            for idx, st in enumerate(job["stages"]):
                if idx >= start_idx:
                    st["status"] = "pending"
            job["updated_at"] = _now_iso()

        if simulate_delay_ms > 0:
            time.sleep(min(5.0, float(simulate_delay_ms) / 1000.0))

        def stage_preprocess() -> Dict[str, Any]:
            self._set_stage(job, "preprocess", "running")
            res = preprocess_portrait(input_path, preprocessed_path, max_long_edge=int(job.get("max_long_edge") or MAX_LONG_EDGE))
            with self._state_lock:
                job["preprocess"] = res
                job["resize_notice"] = res.get("notice")
            self._set_stage(job, "preprocess", "done")
            return res

        def stage_mivo() -> Any:
            self._set_stage(job, "mivo", "running")
            try:
                adapter = self._make_mivo_adapter(simulate_error=simulate_mivo_error)
                res = adapter.auto_matting(preprocessed_path, matted_path)
            except MivoCanvasError as exc:
                with self._state_lock:
                    job["matting_source"] = "unavailable"
                    if str(exc) not in job["warnings"]:
                        job["warnings"].append(str(exc))
                raise
            with self._state_lock:
                job["matting_source"] = res.metadata.get("source", "unknown")
                job["matting_metadata"] = copy.deepcopy(res.metadata)
                for stage in job["stages"]:
                    if stage["id"] == "mivo":
                        stage["label"] = ("透明输入校验（无需去底）" if job["matting_source"] == "transparent_input" else "抠图交接结果校验")
                job["matted_url"] = self._job_url(job_id, "matted.png")
            self._set_stage(job, "mivo", "done")
            return res

        def stage_vision() -> Dict[str, Any]:
            from .vision_schema import VisionValidationError, vision_result_to_semantic_hints
            self._set_stage(job, "vision", "running")
            vision_dir = job_dir / "vision"
            vision_dir.mkdir(parents=True, exist_ok=True)
            runner.record_intermediate("vision", vision_dir)
            if job.get("_provided_semantics"):
                if not getattr(self.vision_provider, "diagnostic_mode", False):
                    raise VisionProviderError(
                        "生产流程只接收完整模块 V2。请为当前任务提交模块规划；旧关键点、parts_spec 或 rig_spec 仅可用于显式历史诊断。",
                        code="MODULE_CONTRACT_REQUIRED", retryable=False,
                    )
                # Caller-supplied hints/specs never acquire live-provider provenance.
                joints = (job.get("semantic_hints") or {}).get("joints")
                if not (isinstance(joints, dict) and len(joints) >= 3) and not (job.get("parts_spec") is not None and job.get("rig_spec") is not None):
                    raise VisionProviderError("外部关键点或配置不完整，已停止；不会用几何推断补成自动识别结果。",
                                              code="VISION_PROVIDED_HINTS_INVALID", retryable=False)
                metadata = {
                    "automatically_recognized": False,
                    "input_sha256": hashlib.sha256(matted_path.read_bytes()).hexdigest(),
                    "source": "provided_hints",
                }
                (vision_dir / "provided-input.json").write_text(json.dumps({
                    "metadata": metadata, "semantic_hints": job.get("semantic_hints"),
                    "provided_parts_spec": job.get("parts_spec") is not None,
                    "provided_rig_spec": job.get("rig_spec") is not None,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                with self._state_lock:
                    job["semantic_source"] = "provided_hints"
                    job["vision_metadata"] = metadata
            elif isinstance(self.vision_provider, ConversationHandoffProvider):
                if job.get("_conversation_analysis") is None:
                    request = self.vision_provider.prepare(job_id=job_id, image_path=matted_path,
                                                           out_dir=vision_dir, preset=job["preset"])
                    with self._state_lock:
                        job["analysis_request"] = request
                        job["semantic_source"] = "conversation_handoff"
                        job["vision_metadata"] = {"application_invoked_model": False, "analysis_applied": False}
                    self._set_stage(job, "vision", "awaiting")
                    return {"out_dir": str(vision_dir), "awaiting_analysis": True}
                analysis = self.vision_provider.apply(
                    job_id=job_id, image_path=matted_path, out_dir=vision_dir,
                    request=job.get("analysis_request") or {}, payload=job["_conversation_analysis"],
                )
                hints = vision_result_to_semantic_hints(
                    analysis.result, image_path=matted_path, mask_dir=job_dir / "vision_masks")
                from scripts.inspect_module_plan import inspect_plan
                inspect_plan(matted_path, vision_dir / "vision.json", job_dir / "review-modules")
                with self._state_lock:
                    job["semantic_hints"] = hints
                    job["semantic_source"] = "conversation_handoff"
                    job["vision_metadata"] = {**analysis.metadata, "analysis_applied": True}
                    job["module_contract"] = copy.deepcopy((analysis.result or {}) if (analysis.result or {}).get("version") == 2 else None)
                    job["analysis_issues"] = []
                    job["parts_spec"] = None
                    job["rig_spec"] = None
            else:
                def update_vision_status(label: str) -> None:
                    with self._state_lock:
                        for stage in job["stages"]:
                            if stage["id"] == "vision":
                                stage["label"] = label
                        job["updated_at"] = _now_iso()
                analysis = self.vision_provider.analyze(
                    job_id=job_id, image_path=matted_path, out_dir=vision_dir,
                    preset=job["preset"], on_status=update_vision_status,
                )
                if analysis.source not in ("actual_cindy_agent", "geometry"):
                    raise VisionProviderError("视觉提供方来源无效。", code="VISION_SOURCE_INVALID", retryable=False)
                hints = None
                if analysis.source == "actual_cindy_agent":
                    if not isinstance(analysis.result, dict) or analysis.result.get("version") != 2:
                        raise VisionProviderError("当前视觉结果不是完整模块 V2。", code="MODULE_CONTRACT_REQUIRED", retryable=False)
                    try:
                        hints = vision_result_to_semantic_hints(
                            analysis.result, image_path=matted_path, mask_dir=job_dir / "vision_masks",
                        )
                    except VisionValidationError as exc:
                        exc.details = {key: analysis.metadata.get(key) for key in
                                       ("task_id", "run_id", "output_message_id", "input_sha256", "result_path")}
                        raise
                with self._state_lock:
                    job["semantic_hints"] = hints
                    job["semantic_source"] = analysis.source
                    job["vision_metadata"] = analysis.metadata
                    job["module_contract"] = copy.deepcopy(analysis.result if (analysis.result or {}).get("version") == 2 else None)
                    # A fresh live result owns both downstream specs; stale/manual specs cannot override it.
                    job["parts_spec"] = None
                    job["rig_spec"] = None
            self._set_stage(job, "vision", "done")
            return {"out_dir": str(vision_dir), "source": job["semantic_source"]}

        def stage_split() -> Dict[str, Any]:
            self._set_stage(job, "split_parts", "running")
            if job["parts_spec"] is None or job["rig_spec"] is None:
                auto_parts, auto_rig = build_default_specs(
                    matted_path,
                    character=job["character"],
                    preset=job["preset"],
                    mask_dir=job_dir / "parts_masks",
                    semantic_hints=job.get("semantic_hints"),
                    legacy_diagnostic=bool(getattr(self.vision_provider, "diagnostic_mode", False)),
                )
                if job["parts_spec"] is None:
                    job["parts_spec"] = auto_parts
                if job["rig_spec"] is None:
                    job["rig_spec"] = auto_rig
            part_list, part_opts = _normalize_parts_spec(job["parts_spec"])
            res = split_parts(matted_path, part_list, parts_dir, **part_opts)
            with self._state_lock:
                job["split_run_count"] += 1
                job["part_map_url"] = self._job_url(job_id, "parts_out/review/part_map.png")
            self._set_stage(job, "split_parts", "done")
            return res

        def stage_bind_rig() -> Dict[str, Any]:
            self._set_stage(job, "bind_rig", "running")
            if not (stop_for_binding and not job.get("_bypass_pause")):
                self._set_stage(job, "bind_rig", "done")
                return {"skipped_preview_bind": True}
            res = build_rig(
                parts_dir,
                job["rig_spec"],
                rig_dir,
                preset=job["preset"],
                gain=float(job["gain"]),
                include_animation=False,
            )
            spine_file = res["report"]["spineFile"]
            with self._state_lock:
                job["rig_url"] = self._job_url(job_id, f"rig/{spine_file}")
            self._set_stage(job, "bind_rig", "done")
            return res

        def stage_build_rig() -> Dict[str, Any]:
            self._set_stage(job, "build_rig", "running")
            if (job.get("module_contract") or {}).get("version") == 2:
                from src.gates.review_binding import module_review_binding, validate_module_review
                validate_module_review(job.get("module_review") or {},
                                       module_review_binding(job_dir, job["module_contract"]), job["module_contract"])
            res = build_rig(
                parts_dir,
                job["rig_spec"],
                rig_dir,
                preset=job["preset"],
                gain=float(job["gain"]),
                include_animation=True,
            )
            spine_file = res["report"]["spineFile"]
            with self._state_lock:
                job["rig_build_count"] += 1
                job["rig_url"] = self._job_url(job_id, f"rig/{spine_file}")
                job["visual_review"] = None
                job["exports"] = {}
            if (job.get("module_contract") or {}).get("version") == 2:
                job["review_binding"] = self._review_binding(job)
            self._set_stage(job, "build_rig", "done")
            return res

        def stage_audit() -> Dict[str, Any]:
            self._set_stage(job, "audit", "running")
            hr = run_audit(
                parts_dir,
                rig_dir,
                sample_count=self.audit_samples,
                stress_samples=self.stress_samples,
                raise_on_fail=True,
            )
            with self._state_lock:
                job["health_report"] = hr
                job["health_report_url"] = self._job_url(job_id, "rig/health-report.json")
            self._set_stage(job, "audit", "done")
            return hr

        stage_fns: Dict[str, Callable[[], Any]] = {
            "preprocess": stage_preprocess,
            "mivo": stage_mivo,
            "vision": stage_vision,
            "split_parts": stage_split,
            "bind_rig": stage_bind_rig,
            "build_rig": stage_build_rig,
            "audit": stage_audit,
        }

        stop_for_binding = bool(job.get("pause_before_animation")) and start_from in (
            "preprocess",
            "mivo",
            "vision",
            "split_parts",
            "bind_rig",
        )
        stop_only_split = bool(stop_after_split) and not stop_for_binding and start_from in (
            "preprocess",
            "mivo",
            "vision",
            "split_parts",
        )
        stop_for_analysis = (isinstance(self.vision_provider, ConversationHandoffProvider)
                             and not job.get("_provided_semantics")
                             and job.get("_conversation_analysis") is None
                             and start_idx <= order.index("vision"))
        if stop_for_analysis:
            end_idx = order.index("vision") + 1
        elif stop_only_split and not job.get("_bypass_pause"):
            end_idx = order.index("split_parts") + 1
        elif stop_for_binding and not job.get("_bypass_pause"):
            end_idx = order.index("bind_rig") + 1
        else:
            end_idx = len(order)
        plan = [(name, stage_fns[name]) for name in order[start_idx:end_idx]]

        outcome = runner.run_stages(plan, raise_on_error=False)
        with self._state_lock:
            job["preserved_intermediates"] = dict(runner.intermediates)
            if outcome.get("status") == "failed":
                failed_stage = outcome["failedStage"]
                pending_quality = failed_stage == "audit" and (outcome.get("details") or {}).get("status") == "needs_review"
                for st in job["stages"]:
                    if st["id"] == failed_stage:
                        st["status"] = "awaiting" if pending_quality else "failed"
                job["status"] = "needs_review" if pending_quality else "failed"
                job["stage_error"] = outcome
                if failed_stage == "audit" and isinstance(outcome.get("details"), dict):
                    job["health_report"] = outcome["details"]
                    job["health_report_url"] = self._job_url(job_id, "rig/health-report.json")
                if failed_stage == "vision":
                    submitted = (job.get("_conversation_analysis") or {}).get("analysis") or {}
                    issues = submitted.get("uncertainties") if isinstance(submitted, dict) else []
                    job["analysis_issues"] = (issues if isinstance(issues, list) else []) + [outcome.get("message", "模块规划需要复核。")]
            elif stop_for_analysis:
                job["status"] = "awaiting_analysis"
            elif stop_only_split and not job.get("_bypass_pause"):
                job["status"] = "awaiting_split_confirm"
            elif stop_for_binding and not job.get("_bypass_pause"):
                job["status"] = "awaiting_rig_confirm"
            else:
                quality = (job.get("health_report") or {}).get("quality") or {}
                if (job.get("module_contract") or {}).get("version") == 2:
                    job["status"] = ("ready" if quality.get("overall", {}).get("exportAllowed") is True else
                                     "awaiting_visual_review" if _module_machine_clear(job.get("health_report") or {}) else "needs_review")
                else:
                    job["status"] = "needs_review"  # Legacy diagnostics never imply complete-module production approval.
            job["updated_at"] = _now_iso()

        self._persist_job_meta(job)
        return self.get_job(job_id)

    def create_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        filename = str(payload.get("filename") or "portrait.png")
        image_bytes = _decode_image_base64(payload.get("image_base64", ""))
        preset = str(payload.get("preset") or "agile_full")
        if preset not in list_presets():
            raise ValueError(f"未知预设 {preset!r}，可选：{list_presets()}")
        semantic_hints = payload.get("semantic_hints")
        if semantic_hints is not None and not isinstance(semantic_hints, dict):
            raise ValueError("关键点输入无效：semantic_hints 必须是对象。")
        provided_semantics = (semantic_hints is not None or payload.get("parts_spec") is not None
                              or payload.get("rig_spec") is not None)
        semantic_source = "provided_hints" if provided_semantics else ("conversation_handoff" if isinstance(self.vision_provider, ConversationHandoffProvider) else "pending")
        gain = float(payload.get("gain", 1.0))
        pause_after_split = bool(payload.get("pause_after_split", False))
        pause_before_animation = bool(payload.get("pause_before_animation", True))
        simulate_mivo_error = bool(payload.get("simulate_mivo_error", False))
        simulate_delay_ms = int(payload.get("simulate_delay_ms", 0))
        raw_edge = payload.get("max_long_edge")
        max_long_edge = MAX_LONG_EDGE if raw_edge is None else int(raw_edge)
        if not (64 <= max_long_edge <= 8192):
            raise ValueError("max_long_edge 必须在 64..8192 像素之间。")
        wait_if_busy = bool(payload.get("wait_if_busy", False))
        batch_id = str(payload.get("batch_id")).strip() if payload.get("batch_id") else None

        job_id = uuid.uuid4().hex[:12]
        self._acquire_serial(job_id, wait=wait_if_busy)
        try:
            job_dir = self.work_dir / job_id
            input_dir = job_dir / "input"
            input_dir.mkdir(parents=True, exist_ok=True)
            raw_name = Path(filename.replace("\\", "/")).name
            safe_name = raw_name if raw_name and raw_name not in (".", "..") and "\x00" not in raw_name else "portrait.png"
            input_path = input_dir / safe_name
            input_path.write_bytes(image_bytes)

            character = sanitize_character_name(str(payload.get("character") or safe_name))
            now = _now_iso()
            job: Dict[str, Any] = {
                "job_id": job_id,
                "job_dir": str(job_dir),
                "input_path": str(input_path),
                "character": character,
                "filename": safe_name,
                "status": "running",
                "preset": preset,
                "gain": gain,
                "max_long_edge": max_long_edge,
                "batch_id": batch_id,
                "locked": False,
                "locked_at": None,
                "locked_revision": None,
                "locked_rig_version": None,
                "pause_after_split": pause_after_split,
                "pause_before_animation": pause_before_animation,
                "created_at": now,
                "updated_at": now,
                "stages": _initial_stages(),
                "resize_notice": None,
                "warnings": [],
                "preprocess": None,
                "health_report": None,
                "rig_url": None,
                "health_report_url": None,
                "part_map_url": None,
                "matted_url": None,
                "stage_error": None,
                "preserved_intermediates": {"input": str(input_path)},
                "adjustment_log": [],
                "exports": {},
                "parts_spec": copy.deepcopy(payload.get("parts_spec")),
                "rig_spec": copy.deepcopy(payload.get("rig_spec")),
                "semantic_hints": copy.deepcopy(semantic_hints),
                "semantic_source": semantic_source,
                "vision_metadata": {},
                "analysis_request": None,
                "module_contract": None,
                "analysis_issues": [],
                "visual_review": None,
                "review_binding": None,
                "analysis_sha256": None,
                "_conversation_analysis": None,
                "_provided_semantics": provided_semantics,
                "matting_source": "pending",
                "matting_metadata": {},
                "split_run_count": 0,
                "rig_build_count": 0,
                "_bypass_pause": False,
            }
            with self._state_lock:
                self._jobs[job_id] = job

            return self._run_pipeline_stages(
                job,
                start_from="preprocess",
                stop_after_split=pause_after_split,
                simulate_mivo_error=simulate_mivo_error,
                simulate_delay_ms=simulate_delay_ms,
            )
        finally:
            self._release_serial()

    def get_rig_spec(self, job_id: str) -> Dict[str, Any]:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            rs = copy.deepcopy(job.get("rig_spec") or {})
            ps = copy.deepcopy(job.get("parts_spec") or {})
            job_dir = Path(job["job_dir"])
            parts_json_path = job_dir / "parts_out" / "parts.json"
            canvas = [0, 0]
            parts_meta = []
            if parts_json_path.is_file():
                pj = json.loads(parts_json_path.read_text(encoding="utf-8"))
                canvas = pj.get("canvas", [0, 0])
                parts_meta = pj.get("parts", [])
            return {
                "ok": True,
                "job_id": job_id,
                "status": job["status"],
                "canvas": canvas,
                "pose_type": rs.get("pose_type", "grounded"),
                "bones": rs.get("bones", []),
                "chains": rs.get("chains", {}),
                "ik": rs.get("ik", []),
                "skin": rs.get("skin", {}),
                "module_contract_version": (job.get("module_contract") or {}).get("version"),
                "modules": self._public_view(job)["modules"],
                "connections": copy.deepcopy((job.get("module_contract") or {}).get("connections", [])),
                "occlusions": self._public_view(job)["occlusions"],
                "parts": [
                    {
                        "name": p["name"],
                        "kind": p.get("kind", "soft"),
                        "bbox": p.get("bbox"),
                        "pivot": p.get("pivot"),
                    }
                    for p in parts_meta
                ],
                "role_colors": dict(BONE_ROLE_COLORS),
                "matted_url": job.get("matted_url"),
                "part_map_url": job.get("part_map_url"),
                "rig_url": job.get("rig_url"),
                "rig_mask_overlay_url": self._rig_mask_overlay_url(job),
            }

    def rebind_job(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Update bones/skin/pose_type and re-run bind_rig to refresh binding preview before animation."""
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if job["status"] not in ("awaiting_rig_confirm", "awaiting_split_confirm", "ready", "failed", "needs_review", "awaiting_visual_review"):
                raise InvalidJobStateError(f"当前状态 {job['status']} 不支持重新绑定。")
            if job.get("rig_spec") is None:
                raise InvalidJobStateError("任务尚未生成骨骼配置，无法重新绑定。")

        with self._in_place_job_write(job_id):
            with self._state_lock:
                job["rig_spec"] = apply_rig_edits(job["rig_spec"], payload)
                job["pause_before_animation"] = True
                job["_bypass_pause"] = False
            return self._run_pipeline_stages(job, start_from="bind_rig", stop_after_split=False)

    def _rig_mask_overlay_url(self, job: Dict[str, Any]) -> Optional[str]:
        overlay = Path(job["job_dir"]) / "rig" / "review" / "rig_mask_overlay.png"
        if overlay.is_file():
            return self._job_url(job["job_id"], "rig/review/rig_mask_overlay.png")
        return None

    def _initial_segment_spec(self, job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        conv = job.get("_conversation_analysis")
        if isinstance(conv, dict):
            if isinstance(conv.get("analysis"), dict):
                return copy.deepcopy(conv["analysis"])
            if conv.get("version") == 2:
                return copy.deepcopy(conv)
        path = Path(job["job_dir"]) / "analysis.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if isinstance(data, dict):
                if isinstance(data.get("analysis"), dict):
                    return copy.deepcopy(data["analysis"])
                return data
        return None

    def _default_refine_runner(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        py = REPO_ROOT / ".venv" / "bin" / "python3"
        if not py.is_file():
            py = Path(sys.executable)
        cmd = [
            str(py),
            str(REPO_ROOT / "scripts" / "segment_modules_sam.py"),
            "refine-one",
            "--image", str(ctx["image"]),
            "--spec", str(ctx["spec"]),
            "--out-dir", str(ctx["out_dir"]),
            "--target-id", str(ctx["target_id"]),
            "--override-json", str(ctx["override_path"]),
        ]
        if ctx.get("no_cache"):
            cmd.append("--no-cache")
        env = os.environ.copy()
        env.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".studio-work" / "models"))
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=120, cwd=str(REPO_ROOT), env=env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "message": "refine-one 超时", "errors": [{"code": "timeout"}]}
        payload = None
        for line in reversed((proc.stdout or "").splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    payload = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        if not isinstance(payload, dict):
            return {
                "ok": False,
                "message": (proc.stderr or "").strip() or "refine-one 无 JSON 输出",
                "errors": [{"code": "runner_error", "returncode": proc.returncode}],
            }
        return payload

    def refine_mask_job(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("refine-mask 请求必须是 JSON 对象")
        allowed = {"target_id", "pos", "neg", "box", "roi_mode", "spec", "no_cache"}
        unknown = sorted(k for k in payload.keys() if k not in allowed)
        if unknown:
            raise ValueError("refine-mask 含未知字段: %s" % ", ".join(unknown))
        target_id = payload.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError("target_id 必填且必须是非空字符串")
        target_id = target_id.strip()
        if (".." in target_id or "/" in target_id or "\\" in target_id
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", target_id)):
            raise ValueError("target_id 含非法路径或字符")
        override: Dict[str, Any] = {}
        if "pos" in payload:
            override["pos"] = _as_point_list(payload.get("pos"), "pos")
        if "neg" in payload:
            override["neg"] = _as_point_list(payload.get("neg"), "neg")
        if "box" in payload:
            override["box"] = _as_box(payload.get("box"))
        if "roi_mode" in payload:
            roi_mode = payload.get("roi_mode")
            if roi_mode not in ("auto", "full"):
                raise ValueError("roi_mode 只允许 auto 或 full")
            override["roi_mode"] = roi_mode
        if "no_cache" in payload and not isinstance(payload.get("no_cache"), bool):
            raise ValueError("no_cache 必须是布尔值")
        if "spec" in payload and not isinstance(payload.get("spec"), dict):
            raise ValueError("spec 必须是对象")
        with self._in_place_job_write(job_id) as job:
            if job['status'] not in ('awaiting_analysis', 'awaiting_rig_confirm'):
                raise InvalidJobStateError('当前状态 %s 不支持分件点选修正。' % job['status'], http_status=409)
            job_dir = Path(job['job_dir'])
            refine_dir = job_dir / "refine_work"
            refine_dir.mkdir(parents=True, exist_ok=True)
            spec_path = refine_dir / "segment_spec.json"
            if "spec" in payload:
                spec_path.write_text(json.dumps(payload["spec"], ensure_ascii=False, indent=2), encoding="utf-8")
            elif spec_path.is_file():
                pass
            else:
                spec = self._initial_segment_spec(job)
                if spec is None:
                    raise ValueError("缺少分件 spec，请在请求中提供 spec")
                spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
            override_path = refine_dir / "override.json"
            override_path.write_text(json.dumps(override, ensure_ascii=False, indent=2), encoding="utf-8")
            matted = job_dir / "matted.png"
            if not matted.is_file():
                raise ValueError("缺少去底图，无法修正分件")
            ctx = {
                "image": matted,
                "spec": spec_path,
                "out_dir": refine_dir,
                "target_id": target_id,
                "override_path": override_path,
                "no_cache": bool(payload.get("no_cache")),
                "job_id": job_id,
            }
            runner = self.refine_runner or self._default_refine_runner
            try:
                summary = runner(ctx)
            except Exception as exc:
                summary = {
                    "ok": False,
                    "analysis_ready": False,
                    "errors": [{
                        "code": "runner_exception",
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }],
                    "message": str(exc),
                }
            if not isinstance(summary, dict):
                summary = {"ok": False, "message": "refine runner 返回非法结果", "errors": [{"code": "runner_error"}]}
            analysis_path = refine_dir / "analysis.json"
            if summary.get("ok") and analysis_path.is_file():
                overlay = refine_dir / "ownership-color-overlay.jpg"
                crops = refine_dir / "module-crops-sheet.jpg"
                return {
                    "ok": True,
                    "analysis_ready": True,
                    "overlay_url": self._job_url(job_id, "refine_work/ownership-color-overlay.jpg") if overlay.is_file() else None,
                    "crops_url": self._job_url(job_id, "refine_work/module-crops-sheet.jpg") if crops.is_file() else None,
                    "modules": summary.get("modules") or [],
                    "target_id": target_id,
                }
            failed_marker = refine_dir / "SEGMENT_FAILED"
            failed_marker.write_text(json.dumps({
                "ok": False,
                "message": summary.get("message") or "分件修正失败",
                "errors": summary.get("errors") or [],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "ok": False,
                "analysis_ready": False,
                "errors": summary.get("errors") or [],
                "message": summary.get("message") or "分件修正失败",
                "overlay_url": None,
                "crops_url": None,
            }

    def apply_analysis_job(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Apply the current conversation's image-bound JSON, then stop for binding review."""
        if not isinstance(payload, dict):
            raise ValueError("模块规划请求必须是 JSON 对象。")
        if not isinstance(self.vision_provider, ConversationHandoffProvider):
            raise InvalidJobStateError("当前服务未使用对话交接模式。")
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if job["status"] not in ("awaiting_analysis", "awaiting_rig_confirm", "failed", "needs_review", "awaiting_visual_review", "ready"):
                raise InvalidJobStateError(f"当前状态 {job['status']} 不支持提交分析。")
            if not job.get("analysis_request"):
                raise InvalidJobStateError("尚未准备待分析图片，请先完成预处理与去底校验。")
        with self._in_place_job_write(job_id):
            if payload.get("from_refined") is True:
                refine_dir = Path(job["job_dir"]) / "refine_work"
                if (refine_dir / "SEGMENT_FAILED").exists():
                    raise InvalidJobStateError(
                        "refine_work 含失败标记，不能应用过期或失败产物", http_status=409)
                analysis_path = refine_dir / "analysis.json"
                if not analysis_path.is_file():
                    raise InvalidJobStateError(
                        "尚未完成分件修正，缺少 refine_work/analysis.json", http_status=409)
                report_path = refine_dir / "segment-report.json"
                if not report_path.is_file():
                    raise InvalidJobStateError(
                        "缺少 refine_work/segment-report.json，不能应用孤立 analysis.json", http_status=409)
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise InvalidJobStateError(
                        "refine_work/segment-report.json 无法读取", http_status=409) from exc
                if not isinstance(report, dict) or report.get("ok") is not True:
                    raise InvalidJobStateError(
                        "refine_work/segment-report.json 未成功，不能应用失败产物", http_status=409)
                try:
                    loaded = json.loads(analysis_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ValueError("refine_work/analysis.json 无法读取: %s" % exc) from exc
                if not isinstance(loaded, dict):
                    raise ValueError("refine_work/analysis.json 必须是对象")
                if isinstance(loaded.get("analysis"), dict):
                    analysis = copy.deepcopy(loaded["analysis"])
                else:
                    analysis = copy.deepcopy(loaded)
                analysis["job_id"] = job_id
                payload = {"job_id": job_id, "analysis": analysis}
            with self._state_lock:
                incoming_digest = _canonical_digest(payload)
                if (job.get("analysis_sha256") == incoming_digest
                        and job["status"] == "awaiting_rig_confirm"):
                    return self._public_view(job)
                job["_conversation_analysis"] = copy.deepcopy(payload)
                job["_provided_semantics"] = False
                job["pause_before_animation"] = True
                job["_bypass_pause"] = False
                job["vision_metadata"] = {"application_invoked_model": False, "analysis_applied": False}
                job["analysis_sha256"] = incoming_digest
                job["module_contract"] = None
                job["module_review"] = None
                job["parts_spec"] = None
                job["rig_spec"] = None
                job["rig_url"] = None
                job["health_report"] = None
                job["health_report_url"] = None
                job["review_binding"] = None
                job["visual_review"] = None
                job["exports"] = {}
            return self._run_pipeline_stages(job, start_from="vision")

    def continue_job(self, job_id: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if job["status"] not in ("awaiting_split_confirm", "awaiting_rig_confirm"):
                raise InvalidJobStateError(
                    f"任务当前状态为 {job['status']}，仅 awaiting_rig_confirm / awaiting_split_confirm 状态可继续生成动画。"
                )

        with self._in_place_job_write(job_id):
            if (job.get("module_contract") or {}).get("version") == 2:
                from src.gates.review_binding import module_review_binding, validate_module_review
                binding = module_review_binding(job["job_dir"], job["module_contract"])
                evidence = (payload or {}).get("module_review") or {}
                validate_module_review(evidence, binding, job["module_contract"])
                with self._state_lock:
                    job["module_review"] = copy.deepcopy(evidence)
                (Path(job["job_dir"]) / "module-review-acceptance.json").write_text(
                    json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
            with self._state_lock:
                job["_bypass_pause"] = True
            return self._run_pipeline_stages(job, start_from="build_rig", stop_after_split=False)

    def retry_job(self, job_id: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        opts = payload or {}
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if job["status"] != "failed" or not job["stage_error"]:
                raise InvalidJobStateError(f"任务当前状态为 {job['status']}，仅失败任务可重试当前阶段。")
            failed_stage = str(job["stage_error"].get("failedStage") or "preprocess")
        with self._in_place_job_write(job_id):
            if opts.get("preset") in list_presets():
                job["preset"] = str(opts["preset"])
            if opts.get("gain") is not None:
                job["gain"] = float(opts["gain"])
            stop_after_split = bool(job["pause_after_split"]) and failed_stage in ("preprocess", "mivo", "vision", "split_parts")
            return self._run_pipeline_stages(
                job,
                start_from=failed_stage,
                stop_after_split=stop_after_split,
                simulate_mivo_error=bool(opts.get("simulate_mivo_error", False)),
            )

    def discard_job(self, job_id: str) -> Dict[str, Any]:
        with self._in_place_job_write(job_id) as job:
            (Path(job['job_dir'])/'stage-error.json').unlink(missing_ok=True)
            job.update(status='discarded', stage_error=None, updated_at=_now_iso())
            self._persist_job_meta(job)
            return self._public_view(job)

    def adjust_job(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if job["status"] not in ("ready", "failed", "needs_review", "awaiting_visual_review"):
                raise InvalidJobStateError(f"任务当前状态为 {job['status']}，无法执行微调。")

        instruction = str(payload.get("instruction") or "")
        req_preset = payload.get("preset")
        if req_preset is not None and req_preset not in list_presets():
            raise ValueError(f"未知预设 {req_preset!r}，可选：{list_presets()}")
        req_gain = float(payload["gain"]) if payload.get("gain") is not None else None

        with self._in_place_job_write(job_id):
            adj = classify_and_polish_adjustment(
                instruction,
                current_preset=job["preset"],
                current_gain=float(job["gain"]),
                requested_preset=req_preset,
                requested_gain=req_gain,
                rig_spec=job["rig_spec"],
            )
            new_parts, new_rig, new_preset, new_gain = apply_spec_patch(
                job["parts_spec"],
                job["rig_spec"],
                adj,
            )
            with self._state_lock:
                job["parts_spec"] = new_parts
                job["rig_spec"] = new_rig
                job["preset"] = new_preset
                job["gain"] = new_gain

            start_stage = "split_parts" if adj["rerun_layer"] == "split" else "build_rig"
            updated = self._run_pipeline_stages(job, start_from=start_stage, stop_after_split=False)

            log_entry = {
                "timestamp": _now_iso(),
                "raw_instruction": adj["raw_instruction"],
                "polished_instruction": adj["polished_instruction"],
                "rerun_layer": adj["rerun_layer"],
                "skipped_stages": adj["skipped_stages"],
                "executed_stages": adj["executed_stages"],
                "preset": new_preset,
                "gain": new_gain,
                "audit_status": (updated.get("health_report") or {}).get("status", updated["status"]),
            }
            with self._state_lock:
                job["adjustment_log"].append(log_entry)
                job["updated_at"] = _now_iso()
            self._persist_job_meta(job)
            return self.get_job(job_id)

    def review_job(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Record an explicit visual decision without inventing model or Host attestations."""
        from src.gates.audit import finalize_visual_review
        from src.gates.review_binding import validate_visual_evidence
        decision = payload.get("decision")
        source = payload.get("source")
        notes = str(payload.get("notes") or "").strip()
        reviewer = str(payload.get("reviewer") or "").strip()
        if decision not in ("pass", "fail", "pending") or source not in ("current_cindy_conversation", "user_ui"):
            raise ValueError("视觉复核需要明确的 pass/fail/pending 决定及来源。")
        if not notes or not reviewer:
            raise ValueError("请记录复核者和实际观察结果，不能仅点击空白通过。")
        if decision == "pass" and payload.get("full_loop_observed") is not True:
            raise ValueError("视觉通过需要先实际检查原速完整循环。")
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if job["status"] not in ("failed", "needs_review", "awaiting_visual_review", "ready"):
                raise InvalidJobStateError("尚未完成当前动画检查，不能记录成品视觉结论。")
            if (job.get("module_contract") or {}).get("version") != 2 or not job.get("health_report"):
                raise InvalidJobStateError("仅完整模块 V2 的当前生成结果可以提交最终视觉复核。")
        self._acquire_serial(job_id)
        try:
            current_binding = self._review_binding(job)
            if payload.get("review_binding") != job.get("review_binding") or current_binding != job.get("review_binding"):
                raise InvalidJobStateError("复核对象已变化或版本不匹配，请重新读取当前任务，不能复用旧通过。")
            if decision == "pass" and not _module_machine_clear(job["health_report"]):
                raise InvalidJobStateError("机器检查仍有失败或待审项，不能以视觉确认直接放行。")
            evidence = {
                "source": source, "reviewer": reviewer, "notes": notes,
                "full_loop_observed": payload.get("full_loop_observed") is True,
                "original_and_modules_viewed": payload.get("original_and_modules_viewed") is True,
                "observations": copy.deepcopy(payload.get("observations")),
                "review_binding": current_binding, "observed_at": _now_iso(),
                "paths": {"source_image": str(Path(job["job_dir"]) / "matted.png"),
                          "analysis_file": str(Path(job["job_dir"]) / "vision/vision.json")},
                "attestation": "explicit_reviewer_declaration_not_host_or_model_certification",
            }
            validate_visual_evidence(evidence, job["module_contract"], decision=decision)
            report = finalize_visual_review(copy.deepcopy(job["health_report"]), decision=decision, evidence=evidence)
            with self._job_publish_guard(job):
                # motion_floor amplitude is canonical L2 (merged stage-1 contract):
                # it is disclosed in the export package and batch traffic light,
                # never a hard block on visual sign-off for any pipeline path.
                job["health_report"] = report
                job["visual_review"] = {"decision": decision, "evidence": evidence}
                allowed = (report.get("quality") or {}).get("overall", {}).get("exportAllowed") is True
                job["status"] = ("ready" if allowed else "failed" if decision == "fail" or report.get("status") == "fail"
                                 else "awaiting_visual_review" if _module_machine_clear(report) else "needs_review")
                job["exports"] = {}
                job["updated_at"] = _now_iso()
                (Path(job['job_dir'])/'rig/health-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
                self._persist_job_meta(job)
                return self._public_view(job)
        finally:
            self._release_serial()

    def _motion_floor_required(self, job_id):
        from src.gates.motion_floor import motion_floor_batch_id, requires_motion_floor
        if not job_id:
            return False
        job = self._jobs.get(job_id) or {}
        if requires_motion_floor(job.get('batch_id'), job.get('character')):
            return True
        linked = self.batch_manager.find_item_by_job_id(job_id, batch_id=motion_floor_batch_id())
        return bool(linked and requires_motion_floor(linked[0], linked[1].get('character')))

    def _batch_preview_status(self, job):
        linked = self.batch_manager.find_item_by_job_id(job['job_id'])
        if not linked:
            return None
        _, item = linked
        required = self._motion_floor_required(job['job_id'])
        light, summary = self._compute_item_traffic_light(dict(item, motion_floor_required=required), job)
        return {'traffic_light': light, 'traffic_summary': summary, 'status': item['status']}

    def _verify_tweak_binding(self, job, binding):
        if binding is None:
            return
        batch_id, item_id = binding
        try:
            item = self.batch_manager.get_item(batch_id, item_id)
        except (BatchNotFoundError, BatchItemNotFoundError):
            item = {}
        if item.get('job_id') != job['job_id'] or item.get('item_id') != item_id or item.get('locked'):
            raise InvalidJobStateError('角色预览绑定已经变化或已锁定，请刷新后再调整。', 409)

    def apply_canvas_layers_job(self, job_id, payload, *, tweak_binding=None):
        """Local aligned layers go directly to a preview; no model/service calls."""
        from scripts.canvas_to_spine import run_preview
        from src.pipeline.canvas_layer_cleanup import (InvalidMaterialSourceError, read_canvas_source,
                                                      read_preview_material)
        from PIL import Image
        if not isinstance(payload, dict) or any(not isinstance(payload.get(key), str) or not payload[key].strip()
                                                for key in ('parts_dir', 'plan')):
            raise ValueError('请提供分层目录与动作计划。')
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None: raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
        self._acquire_serial(job_id, wait=bool(payload.get('wait_if_busy', False)))
        started = False
        try:
            with self._state_lock:
                self._assert_unlocked(job)
            config = copy.deepcopy(payload)
            expected = config.pop('expected_rig_version', None)
            if expected is not None and expected != job['rig_build_count']:
                raise InvalidJobStateError('预览版本已经变化，请刷新后重新调整。', 409)
            self._verify_tweak_binding(job, tweak_binding)
            motion_floor_required = self._motion_floor_required(job_id)
            plan_path = Path(config['plan']).resolve()
            general = json.loads(plan_path.read_text(encoding='utf-8')).get('general_rig') is True
            if job.get('general_rig_attempts') and not general:
                raise InvalidJobStateError('此任务已启用通用拆绑验收，请使用通用计划继续。', 409)
            action = config.pop('repair_action', None)
            note = config.pop('repair_note', None)
            approved_revision_tweak = job.get('canvas_mode') and expected is not None and bool(config.get('tweaks'))
            if motion_floor_required and not approved_revision_tweak:
                linked = self.batch_manager.find_item_by_job_id(job_id)
                if linked and self.get_batch_fix_list(linked[0])['halt_standard_pass']:
                    raise InvalidJobStateError('待调整角色超过本轮上限，已停止自动流程。', 409)
                if not general and (self._human_preview_result(job) is not None or job.get('human_preview_failure')):
                    raise InvalidJobStateError('标准流程已运行一遍；请查看待审核预览或单独调整清单。', 409)
            parts = Path(config['parts_dir']).resolve()
            root = Path(os.path.commonpath([str(parts), str(plan_path.parent), job['job_dir']]))
            material, original = read_preview_material(parts, evidence_root=root)
            if 'solidAlphaNormalization' in material:
                original = read_canvas_source(material, root, raw=True)
            if not (Path(job['job_dir'])/'matted.png').is_file():
                raise ValueError('请先完成当前原图预处理。')
            with Image.open(Path(job['job_dir'])/'matted.png') as current:
                import numpy as np
                if not np.array_equal(original, np.asarray(current.convert('RGBA'))):
                    raise ValueError('Canvas原图与当前上传角色不同。')
            revision = job.get('canvas_revision', 0) + 1
            destination = Path(job['job_dir'])/('canvas-r'+str(revision))
            while destination.exists():
                revision += 1
                destination = Path(job['job_dir'])/('canvas-r'+str(revision))
            if general and not approved_revision_tweak:
                attempts = job.get('general_rig_attempts', [])
                if attempts and (action not in ('local_repair', 'canvas_patch', 'resplit')
                                 or not isinstance(note, str) or not note.strip()):
                    raise ValueError('重试须记录修复方式及本轮处理内容。')
                if len(attempts) >= 4 or (action == 'resplit' and sum(
                        row['action'] == 'resplit' for row in attempts) >= 2):
                    raise InvalidJobStateError('已达到自动修复或整图重拆上限。', 409)
                with self._job_publish_guard(job):
                    job['general_rig_attempts'] = [*attempts, {
                        'action': action if attempts else 'initial',
                        'note': note.strip() if isinstance(note, str) else '', 'revision': revision}]
                    self._persist_job_meta(job)
            started = True
            diagnostics = run_preview(parts, plan_path, destination, evidence_root=root,
                character=job['character'], preset=job['preset'], gain=job['gain'], fps=30,
                cleanup=config.get('cleanup', True), tweaks=config.get('tweaks'),
                motion_floor_required=motion_floor_required or general,
                motion_defaults_dir=self.work_dir)
            prepared = Path(diagnostics['parts_dir']) / 'parts.json'
            actual = json.loads(prepared.read_text()) if prepared.exists() else material
            spec = json.loads((destination/'rig-spec/rig-spec.json').read_text())
            checks = {'files_complete': diagnostics['files_complete'],
                'loop_seam': diagnostics['loop_seam_max_diff'] <= 2,
                'original_coverage': not diagnostics.get('cleanup',{}).get('missing_original_regions', []),
                'rigid_no_stretch': diagnostics['dynamic_checks']['rigid_max_singular_deviation'] < 1e-5}
            from src.gates.human_preview import rest_fidelity_pass
            checks['original_rest_fidelity'] = rest_fidelity_pass(diagnostics)
            checks['material_source_valid'] = diagnostics['cleanup']['material_source_policy']['passed']
            if motion_floor_required and not general:
                from src.gates.human_preview import review_gates
                gates = review_gates(diagnostics)
                if not all(gates.values()):
                    why = '静帧原画不一致' if not gates['original_rest'] else '不足两个独立运动组'
                    with self._job_publish_guard(job):
                        self._verify_tweak_binding(job, tweak_binding)
                        if self._motion_floor_required(job_id) != motion_floor_required:
                            raise InvalidJobStateError('任务的动作验收范围已变化，请重新生成。', 409)
                        job['human_preview_failure'] = {'reason': why, 'gates': gates,
                            'problem_image_url': self._job_url(job_id, destination.name+'/seam-worst-crops.jpg')}
                        self._persist_job_meta(job)
                    started = False
                    raise InvalidJobStateError(why, code='PREVIEW_QUALITY_GATE')
            if (motion_floor_required or general) and (not checks['files_complete'] or not checks['material_source_valid']):
                raise InvalidJobStateError('预览文件或来源证据不完整，无法载入 Studio。', 422)
            health = {'hardGates': {'rest_diff': {'passed':checks['original_rest_fidelity']},
                                    'material_source': {'passed':checks['material_source_valid']}},
                'quality': {'overall': {'status':'pending','exportAllowed':False},
                            'bindingMotion': {'checks': {'rigidity': {'status':'pass' if checks['rigid_no_stretch'] else 'fail'}}}}}
            (destination/'rig/health-report.json').write_text(json.dumps(health))
            seam_url = self._job_url(job_id, destination.name+'/seam-worst-crops.jpg')
            rows = _canvas_workbench_files(destination, actual['parts'], spec, job['character']+'.spine.json')
            for row in rows:
                row['thumb_url'] = self._job_url(job_id, destination.name+'/rig/images/'+row['name']+'.png')
                row['seam_crops_url'] = seam_url
            with self._job_publish_guard(job):
                self._verify_tweak_binding(job, tweak_binding)
                if self._motion_floor_required(job_id) != motion_floor_required:
                    raise InvalidJobStateError('任务的动作验收范围已变化，请重新生成。', 409)
                from src.studio.character_motion_defaults import store_character_motion_defaults
                parts_json = Path(diagnostics['parts_dir']) / 'parts.json'
                if parts_json.is_file():
                    store_character_motion_defaults(
                        self.work_dir, parts_json, spec.get('canvas_motion_requests') or {},
                        (config.get('tweaks') or {}).get('global_motion_scale', 1.),
                        character=job['character'])
                if not job.get('tweak_baseline_config'):
                    job['tweak_baseline_config'] = {
                        'parts_dir': config.get('parts_dir'), 'plan': config.get('plan'),
                        'cleanup': config.get('cleanup', True),
                    }
                # A fresh build is NOT remeasure-marked: its build-time
                # measurement is not the signoff-grade recheck (evidence
                # binding, hard-check context). Acceptance of this version
                # runs the recheck once — after that, repeat acceptances of
                # the unchanged version reuse it.
                job['remeasured'] = None
                job.update(canvas_mode=True, canvas_config=config, canvas_output=str(destination),
                    exports={}, visual_review=None, canvas_signoff=None, canvas_revision=revision, human_preview_failure=None,
                    canvas_checks=checks, canvas_diagnostics=diagnostics,
                    canvas_layers=rows, canvas_global_motion_scale=(config.get('tweaks') or {}).get('global_motion_scale', 1.),
                    status='canvas_preview', rig_spec=spec, health_report=health, module_contract=None,
                    rig_url=self._job_url(job_id, destination.name+'/rig/'+job['character']+'.spine.json'),
                    health_report_url=self._job_url(job_id,destination.name+'/rig/health-report.json'),
                    canvas_preview_html=self._job_url(job_id,destination.name+'/'+job['character']+'-standalone-preview.html'),
                    canvas_seam_preview=seam_url,
                    canvas_live_rig_url=self._job_url(job_id,destination.name+'/rig/live.spine.json'),
                    canvas_diagnostics_url=self._job_url(job_id,destination.name+'/preview-diagnostics.json'),
                    canvas_all_layers_url=self._job_url(job_id,destination.name+'/all-layers-sheet.jpg'),
                    rig_build_count=job['rig_build_count']+1, updated_at=_now_iso())
                self._persist_job_meta(job)
                linked = self.batch_manager.find_item_by_job_id(job_id)
                if linked is not None:
                    bid, bit = linked
                    if not bit.get('locked'):
                        self.batch_manager.update_item(bid, bit['item_id'], {'status': 'preview_ready', 'error': None})
                return self._public_view(job)
        except InvalidMaterialSourceError:
            raise
        except Exception:
            if started and not job.get('canvas_mode'):
                with self._job_publish_guard(job):
                    job.update(status='failed', canvas_signoff=None, exports={})
                    self._persist_job_meta(job)
            raise
        finally: self._release_serial()

    def layer_tweaks_job(self, job_id, payload):
        with self._state_lock:
            job=self._jobs.get(job_id)
            if job is None: raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if payload.get('expected_job_id') != job_id or type(payload.get('expected_rig_version')) is not int:
                raise InvalidJobStateError('微调需要当前预览的任务编号和版本，请刷新后再调整。', 409)
            if payload['expected_rig_version'] != job['rig_build_count']:
                raise InvalidJobStateError('预览版本已经变化，请刷新后重新调整。', 409)
            if not job.get('canvas_mode'): raise InvalidJobStateError('先接入Canvas图层。')
            config=copy.deepcopy(job['canvas_config'])
        tweaks=config.setdefault('tweaks',{})
        batch_id, item_id = payload.get('expected_batch_id'), payload.get('expected_item_id')
        binding = None
        if batch_id is not None or item_id is not None:
            if not all(isinstance(value, str) and value and Path(value).name == value and value not in ('.', '..')
                       for value in (batch_id, item_id)):
                raise InvalidJobStateError('微调缺少有效的批次或角色编号。', 409)
            binding = (batch_id, item_id)
        if 'global_motion_scale' in payload:
            value = payload['global_motion_scale']
            if type(value) not in (float, int) or not 0 <= value <= 1.8:
                raise ValueError('整体动感必须在 0%–180% 之间。')
            tweaks['global_motion_scale'] = value
        for group in ('layers','modules'):
            for name,changes in payload.get(group,{}).items():
                changes = copy.deepcopy(changes)
                if group == 'layers' and changes.get('enabled') is True and 'effect_mode' not in changes:
                    changes['effect_mode'] = 'keep'
                tweaks.setdefault(group,{}).setdefault(name,{}).update(changes)
        # Record the parameters and hand regeneration to the background worker.
        # Saving only stores the new values; the page keeps showing the last
        # baked preview while the worker either reuses the finished materials
        # for a motion-only tweak or rebuilds them for a structural change.
        snapshot = {
            'parts_dir': config.get('parts_dir'), 'plan': config.get('plan'),
            'cleanup': config.get('cleanup', True), 'tweaks': copy.deepcopy(tweaks),
        }
        snapshot['fingerprint'] = _canonical_digest({'tweaks': tweaks, 'config': {
            key: snapshot.get(key) for key in ('parts_dir', 'plan', 'cleanup')}})
        with self._job_publish_guard(job):
            job.setdefault('canvas_config', {})['tweaks'] = copy.deepcopy(tweaks)
            baseline = job.get('tweak_baseline_config')
            if baseline is None:
                baseline = {key: config.get(key) for key in ('parts_dir', 'plan')}
                baseline['cleanup'] = config.get('cleanup', True)
                job['tweak_baseline_config'] = copy.deepcopy(baseline)
            else:
                baseline = copy.deepcopy(baseline)
            job['tweak_state'] = {
                'status': 'queued', 'submitted_at': _now_iso(),
                'base_rig_version': payload['expected_rig_version'],
                'error': None, 'binding': list(binding) if binding else None,
                'snapshot': snapshot,
            }
            job['updated_at'] = _now_iso()
            self._persist_job_meta(job)
        self._ensure_tweak_worker(job_id)
        return self._public_view(job)

    def _tweak_motion_only(self, tweaks, job=None):
        """Pure motion retune: nothing structural actually changed. The
        client always reports every layer's draw order and visibility, so a
        structural key only counts when its value differs from what is
        already baked into the current preview."""
        rows = {row.get('name'): row for row in ((job or {}).get('canvas_layers') or [])}
        for name, changes in (tweaks.get('layers') or {}).items():
            row = rows.get(name) or {}
            for key, value in changes.items():
                if key in ('motion_ratio', 'motion_scale'):
                    continue
                if key == 'effect_mode':
                    # effect_mode rides along with every enable toggle; only an
                    # actual visibility change matters structurally.
                    continue
                if key == 'enabled':
                    if bool(value) != bool(row.get('enabled', True)):
                        return False
                    continue
                if key == 'drawOrder':
                    if row.get('drawOrder') is not None and value != row.get('drawOrder'):
                        return False
                    continue
                return False
        for changes in (tweaks.get('modules') or {}).values():
            if set(changes) - {'motion_ratio', 'motion_scale'}:
                return False
        return True

    def _reuseable_motion_baseline(self, job):
        """Fast reuse rescales the baked keyframe streams of the untouched
        canvas-r1 spine — motion curves are linear in their ratio, and every
        remaining nonlinearity (hardware travel clamping, rigid caps) is
        re-measured pixel-exact by the background recheck before signoff. It
        only needs a valid baseline spine and module contract."""
        spec = job.get('rig_spec') or {}
        if not spec.get('moduleContract'):
            return False
        baseline = Path(job['job_dir']) / 'canvas-r1' / 'rig'
        report = baseline / 'rig-build-report.json'
        try:
            if report.is_symlink() or not report.is_file():
                return False
            spine_file = json.loads(report.read_text(encoding='utf-8')).get('spineFile')
            spine = baseline / str(spine_file)
            return bool(spine_file) and spine.is_file() and not spine.is_symlink()
        except (OSError, ValueError, TypeError):
            return False

    def _plain_tweak_error(self, exc):
        """Translate technical failures into next-step wording for the page."""
        text = str(exc) or exc.__class__.__name__
        if isinstance(exc, InvalidJobStateError) or isinstance(exc, ValueError):
            return text
        return (f'生成新预览失败（{text}）。上一次保存的版本没有受影响，'
                '仍可在左侧观看；可以调整幅度后重新保存，或把问题截图发给执行方。')

    def _ensure_tweak_worker(self, job_id):
        with self._state_lock:
            existing = self._tweak_threads.get(job_id)
            if existing is not None and existing.is_alive():
                return
            worker = threading.Thread(target=self._tweak_worker, args=(job_id,),
                                      name=f'tweak-{job_id}', daemon=True)
            self._tweak_threads[job_id] = worker
            worker.start()

    def _tweak_worker(self, job_id):
        """Drain queued tweak snapshots for one job, latest wins. Between the
        submit and the run newer saves overwrite the queued snapshot, so the
        worker always consumes whatever fingerprint is pending when it reads
        the state, then loops if another save landed meanwhile."""
        try:
            while True:
                with self._state_lock:
                    job = self._jobs.get(job_id)
                    if job is None:
                        return
                    state = job.get('tweak_state') or {}
                    if state.get('status') != 'queued':
                        return
                    snapshot = copy.deepcopy(state.get('snapshot') or {})
                    binding = state.get('binding')
                    base_version = state.get('base_rig_version')
                    state['status'] = 'running'
                    state['started_at'] = _now_iso()
                    state['error'] = None
                    job['tweak_state'] = state
                    self._persist_job_meta(job)
                fingerprint = snapshot.get('fingerprint')
                error = None
                recalculated = False
                try:
                    with self._state_lock:
                        job = self._jobs.get(job_id)
                        baked_fp = job.get('tweak_baked_fingerprint') if job else None
                    if fingerprint and fingerprint == baked_fp:
                        pass  # identical parameters: no recalculation at all
                    else:
                        recalculated = True
                        config = copy.deepcopy(snapshot)
                        with self._state_lock:
                            baseline_cfg = copy.deepcopy((self._jobs.get(job_id) or {}).get('tweak_baseline_config') or {})
                        for key, value in baseline_cfg.items():
                            if value and not config.get(key):
                                config[key] = value
                        with self._state_lock:
                            job = self._jobs.get(job_id)
                            base_version = (job or {}).get('rig_build_count') or base_version
                        config['expected_rig_version'] = base_version
                        config['wait_if_busy'] = True
                        binding_tuple = tuple(binding) if binding else None
                        use_fast = self._tweak_motion_only(snapshot.get('tweaks') or {}, job)
                        if use_fast and (job is None
                                         or not self._reuseable_motion_baseline(job)
                                         or not Path(job.get('canvas_output') or '.').is_dir()):
                            use_fast = False
                        if use_fast:
                            self._bake_registered_motion(job_id, {'expected_rig_version': base_version},
                                                         snapshot.get('tweaks') or {}, binding_tuple)
                            with self._state_lock:
                                job = self._jobs.get(job_id)
                                state = (job or {}).get('tweak_state') or {}
                                if job is not None and state.get('snapshot', {}).get('fingerprint') == fingerprint:
                                    state['status'] = 'rechecking'
                                    job['tweak_state'] = state
                                    self._persist_job_meta(job)
                                new_version = (job or {}).get('rig_build_count')
                            # The reuse bake only rewrites the spine, so the
                            # baked evidence no longer describes these pixels.
                            # The honest recheck runs here, in the background,
                            # before acceptance of this version can complete.
                            self._remeasure_for_authorization(job_id, new_version, purpose='signoff',
                                                              refuse_saved=False)
                            with self._state_lock:
                                job = self._jobs.get(job_id)
                                if job is not None and job.get('rig_build_count') == new_version:
                                    job['remeasured'] = {'rig_version': new_version,
                                                         'finished_at': _now_iso(), 'error': None}
                        else:
                            if not config.get('parts_dir') or not config.get('plan'):
                                raise InvalidJobStateError(
                                    '这次改动涉及图层结构（显示、隐藏或顺序），需要重新生成素材；'
                                    '但这个任务没有记录可用的素材来源，无法自动重建。'
                                    '只调整动作幅度仍然可以保存。', 409)
                            self.apply_canvas_layers_job(job_id, config, tweak_binding=binding_tuple)
                            # Acceptance of any version requires the
                            # signoff-grade recheck, so a full rebuild chains
                            # it here as well — the user only waits out the
                            # recheck once, in the background.
                            new_version = (job or {}).get('rig_build_count')
                            self._remeasure_for_authorization(job_id, new_version, purpose='signoff',
                                                              refuse_saved=False)
                            with self._state_lock:
                                job = self._jobs.get(job_id)
                                if job is not None and job.get('rig_build_count') == new_version:
                                    job['remeasured'] = {'rig_version': new_version,
                                                         'finished_at': _now_iso(), 'error': None}
                        with self._state_lock:
                            job = self._jobs.get(job_id)
                            if job is not None:
                                job['tweak_baked_fingerprint'] = fingerprint
                except Exception as exc:  # worker records, never raises across pages
                    error = self._plain_tweak_error(exc)
                with self._state_lock:
                    job = self._jobs.get(job_id)
                    if job is None:
                        return
                    state = job.get('tweak_state') or {}
                    if state.get('snapshot', {}).get('fingerprint') != fingerprint:
                        # A newer save replaced this snapshot while it was
                        # running. An error from the old snapshot must not
                        # mark that newer save failed, or the new one is
                        # dropped and the user sees a stale message.
                        state['status'] = 'queued'
                    elif error is not None:
                        state.update(status='failed', error=error, finished_at=_now_iso())
                    elif recalculated:
                        state.update(status='done', error=None, finished_at=_now_iso())
                    else:
                        # The parameters did not change; nothing was recalculated.
                        state.update(status='unchanged', error=None, finished_at=_now_iso())
                    job['tweak_state'] = state
                    job['updated_at'] = _now_iso()
                    self._persist_job_meta(job)
                    if state.get('status') == 'queued':
                        continue
                    return
        finally:
            self._finish_worker(
                self._tweak_threads, job_id, self._tweak_worker,
                lambda job: (job.get('tweak_state') or {}).get('status') == 'queued')

    def _tweak_busy(self, job):
        state = job.get('tweak_state') or {}
        return state.get('status') in ('queued', 'running', 'rechecking')

    @staticmethod
    def _version_remeasured(job):
        measured = job.get('remeasured') or {}
        return measured.get('rig_version') == job.get('rig_build_count') and not measured.get('error')

    def classify_canvas_part(self, job_id, payload):
        from src.pipeline.canvas_layer_rig import PART_CLASSES

        category = payload.get('part_class')
        if not isinstance(category, str) or category not in PART_CLASSES:
            raise ValueError('请选择一种部件分类。')
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        with self._job_publish_guard(job):
            if (payload.get('expected_job_id') != job_id
                    or type(payload.get('expected_rig_version')) is not int
                    or payload['expected_rig_version'] != job['rig_build_count']
                    or self._active_job_id == job_id):
                raise InvalidJobStateError('当前预览已变化或正在生成，请刷新后重试。', 409)
            self._verify_tweak_binding(job, (payload['expected_batch_id'], payload['expected_item_id'])
                                      if 'expected_batch_id' in payload and 'expected_item_id' in payload else None)
            module = payload.get('module')
            row = next((row for row in job.get('canvas_layers', []) if row['module'] == module), None)
            if row is None or row.get('part_class') is None:
                raise ValueError('当前预览找不到这个可分类部件。')
            feedback = job.setdefault('part_class_feedback', {})
            feedback[module] = {'original': row['part_class'], 'corrected': category,
                                'rig_version': job['rig_build_count'], 'updated_at': _now_iso()}
            self._persist_job_meta(job)
            return self._public_view(job)

    def general_rig_selfcheck_job(self, job_id, payload):
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        with self._state_lock:
            version = job['rig_build_count']
            if type(payload.get('expected_rig_version')) is not int or payload['expected_rig_version'] != version:
                raise InvalidJobStateError('预览版本已变化，请复核当前版本。', 409)
            if self._active_job_id == job_id:
                raise InvalidJobStateError('当前没有可复核的通用拆绑预览。', 409)
            machine = (job.get('canvas_diagnostics') or {}).get('general_rig_gates')
            needs_measure = not isinstance(machine, dict) or not machine
        if needs_measure:
            self._remeasure_for_authorization(job_id, version, purpose='selfcheck')
        with self._state_lock, self.batch_manager.transaction():
            version = job['rig_build_count']
            if type(payload.get('expected_rig_version')) is not int or payload['expected_rig_version'] != version:
                raise InvalidJobStateError('预览版本已变化，请复核当前版本。', 409)
            if self._active_job_id == job_id:
                raise InvalidJobStateError('当前没有可复核的通用拆绑预览。', 409)
            diagnostics = job.get('canvas_diagnostics') or {}
            machine = diagnostics.get('general_rig_gates')
            if not isinstance(machine, dict) or not machine:
                raise InvalidJobStateError('当前没有可复核的通用拆绑预览。', 409)
            role, reviewer, frames, gates = (payload.get(key) for key in ('role', 'reviewer', 'frames', 'gates'))
            if (role not in ('executor', 'lead')
                    or not isinstance(reviewer, str) or not 1 <= len(reviewer.strip()) <= 120
                    or not isinstance(frames, list)
                    or not all(type(frame) is int and 0 <= frame < diagnostics['frame_count'] for frame in frames)
                    or len(set(frames)) < 8 or payload.get('full_loop_observed') is not True
                    or payload.get('seams_at_100_percent') is not True):
                raise ValueError('请记录执行方或 lead、实际复核人、完整循环、100% 接缝查看及至少八个有效帧号。')
            pending = {key for key, value in machine.items() if value is None}
            provided = gates if isinstance(gates, dict) else {}
            missing = sorted(pending - set(provided))
            if (not isinstance(gates, dict) or missing or not set(provided) <= set(machine)
                    or any(type(value) is not bool or (key not in pending and value)
                           for key, value in provided.items())):
                detail = '请逐项填写待人工复核的硬门槛。'
                if missing:
                    detail += '还缺：' + '、'.join(missing)
                raise ValueError(detail)
            failures = [key for key, value in {**machine, **gates}.items() if value is False]
            note = payload.get('fix_note')
            if failures and (not isinstance(note, str) or not note.strip()):
                raise ValueError('未过门时须记录问题部件、帧号、放大截图和建议。')
            previous = job.get('general_rig_selfcheck') or {}
            reviews = dict(previous.get('reviews', {})) if previous.get('rig_version') == version else {}
            if reviews.get(role, {}).get('passed') is False:
                raise InvalidJobStateError('当前版本已有未通过的复核，请重建后再提交。', 409)
            reviewer = reviewer.strip()
            if any(record['reviewer'].casefold() == reviewer.casefold()
                   for other, record in reviews.items() if role != other):
                raise ValueError('执行方与 lead 须分别由两位复核人记录。')
            incoming = {'rig_version': version, 'reviewer': reviewer, 'frames': sorted(set(frames)),
                'full_loop_observed': True, 'seams_at_100_percent': True,
                'gates': gates, 'failed_gates': failures, 'passed': not failures,
                'fix_note': note, 'recorded_at': _now_iso()}
            previous_role = reviews.get(role)
            changed = not isinstance(previous_role, dict) or any(
                previous_role.get(key) != incoming.get(key)
                for key in ('reviewer', 'passed', 'failed_gates', 'gates'))
            if not incoming['passed'] or (isinstance(previous_role, dict) and changed):
                self._revoke_signoff_authorization(job, 'selfcheck changed')
            else:
                self._assert_unlocked(job)
            reviews[role] = incoming
            job['general_rig_selfcheck'] = {'rig_version': version, 'reviews': reviews}
            linked = self.batch_manager.find_item_by_job_id(job_id)
            attempts = job.get('general_rig_attempts', [])
            if failures and len(attempts) >= 4 and linked and not linked[1].get('locked'):
                rounds = '\n'.join(f"{i}. {step['action']} {step['note']}" for i, step in enumerate(attempts[1:], 1))
                note = ('未通过：' + '、'.join(failures) + '\n' + note.strip() + '\n'
                        + (job.get('canvas_seam_preview') or '') + '\n' + rounds)
                self.batch_manager.reject_item(linked[0], linked[1]['item_id'], note)
            self._persist_job_meta(job)
            return self._public_view(job)

    def _reference_comparison_url(self, job):
        from src.gates.review_binding import ExportApprovalError, verify_reference_comparison
        if not job.get('canvas_output') or not (Path(job['canvas_output'])/'reference-comparison.json').is_file():
            return None
        try:
            movie = verify_reference_comparison(job['canvas_output'])
            return self._job_url(job['job_id'], movie.relative_to(Path(job['job_dir'])).as_posix())
        except (ExportApprovalError, ValueError):
            return None

    def reference_comparison_job(self, job_id, payload):
        from src.gates.review_binding import create_reference_comparison, ExportApprovalError
        self._acquire_serial(job_id)
        try:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            self._assert_unlocked(job)
            if (not job.get('canvas_mode') or job['status'] not in ('canvas_preview', 'ready')
                    or payload.get('expected_rig_version') != job['rig_build_count']):
                raise InvalidJobStateError('请从当前分层预览生成并排视频。', 409)
            reference = payload.get('reference')
            if reference not in ('carino', 'erika', 'rehan'):
                raise InvalidJobStateError('请选择官网参考角色。')
            try:
                create_reference_comparison(job['canvas_output'], reference, publish_guard=lambda: self._job_publish_guard(job))
            except ExportApprovalError as exc:
                raise InvalidJobStateError(str(exc)) from exc
            return self._public_view(job)
        finally:
            self._release_serial()

    def _check_canvas_pressure(self, job):
        if self._human_preview_result(job) is not None:
            return
        from src.gates.preview_diagnostics import primary_pressure_status
        diagnostics = job.get('canvas_diagnostics') or {}
        if (primary_pressure_status(diagnostics.get('exposure_stress')) != 'pass'
                or primary_pressure_status(diagnostics.get('dynamic_silhouette_ghost'), optional=True) == 'fail'):
            raise InvalidJobStateError('先通过 100% 露底和动态重影检查；150% 仅供定位。')

    @staticmethod
    def _canvas_source_check(job):
        diagnostics = job.get('canvas_diagnostics') or {}
        policy = ((diagnostics.get('cleanup') or {}).get('material_source_policy') or {})
        passed = policy.get('passed')
        if passed is True and not isinstance(policy.get('canvas_intake_evidence'), dict):
            passed = None
        return (job.get('canvas_checks') or {}).get('material_source_valid'), passed

    def _require_canvas_material_source(self, job):
        from src.gates.review_binding import ExportApprovalError, verify_preview_material_source

        flags = self._canvas_source_check(job)
        if any(flag is False for flag in flags):
            raise InvalidJobStateError('分层来源或原图、贴图摘要不符。')
        if any(flag is not True for flag in flags):
            raise InvalidJobStateError('本版缺少分层来源校验，请重新生成预览。', 409)
        diagnostics = job['canvas_diagnostics']
        try:
            verify_preview_material_source(diagnostics['cleanup']['material_source_policy'])
        except (ExportApprovalError, OSError) as exc:
            raise InvalidJobStateError(str(exc), 409) from exc

    def _human_review_attestation(self, job, payload):
        fields = ('full_loop_observed', 'original_and_modules_viewed')
        if any(payload.get(key) is not True for key in fields):
            raise InvalidJobStateError('请由验收人明确确认已观看完整循环并对照原画和拆层。')
        evidence = {key: True for key in fields}
        evidence['reviewer'] = 'user'
        evidence['source'] = 'studio_user_signoff'
        if payload.get('reference_comparison_observed') is True:
            # The comparison video is optional (motion floor is L2 yellow):
            # an explicit viewing declaration is recorded and bound when one
            # exists, but nothing requires it.
           evidence['reference_comparison_observed'] = True
        return evidence

    def _record_canvas_signoff(self, job, evidence):
        signoff = self._bound_canvas_output(job)/'user-signoff.json'
        if evidence.get('reference_comparison_observed') or (signoff.parent/'reference-comparison.json').is_file():
            # A comparison receipt present in this revision is validated and
            # anchored into the signoff whenever it exists — the anchored sha
            # is what later proves the package video is exactly the watched
            # one. The comparison itself is never a signoff requirement.
            receipt = signoff.parent/'reference-comparison.json'
            if receipt.is_file():
                from src.gates.review_binding import verify_reference_comparison
                video = verify_reference_comparison(signoff.parent)
                evidence = {**evidence, 'reference_comparison_sha256': hashlib.sha256(video.read_bytes()).hexdigest()}
        from src.studio.signoff_recheck import hard_check_digest
        pending = signoff.with_suffix('.tmp')
        pending.write_text(json.dumps({**evidence, 'decision': 'pass', 'revision': job['canvas_revision'],
                                       'rig_version': job['rig_build_count'],
                                       'hard_check_sha256': hard_check_digest(job.get('canvas_diagnostics') or {}),
                                       'date': _now_iso()},
                                      ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(pending, signoff)
        self._clear_revocation_marker(job)
        job.update(status='ready', canvas_signoff=str(signoff), updated_at=_now_iso())

    def _require_batch_lock_owner(self, batch_id, item, job):
        from src.gates.review_binding import resolve_evidence_path, validate_batch_lock_metadata
        try:
            legacy = validate_batch_lock_metadata(batch_id, item, job or {})
            rig_dir = Path(job['job_dir']).resolve(strict=True)/'rig'
            if job.get('canvas_mode'):
                canvas_dir = Path(job['canvas_output']).resolve(strict=True)
                if canvas_dir != rig_dir.parent/f"canvas-r{job['canvas_revision']}":
                    raise ValueError('canvas revision path differs')
                rig_dir = canvas_dir/'rig'
            build = json.loads(resolve_evidence_path('rig-build-report.json', root=rig_dir).read_bytes())
            resolve_evidence_path(build['spineFile'], root=rig_dir)
            return legacy
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise InvalidJobStateError('批次锁定记录、修订或骨架产物不一致，请重新审核。', 409) from exc

    def _canvas_signoff_path(self, job, *, legacy=False):
        if self._authorization_revoked(job):
            raise InvalidJobStateError('上一轮验收已失效，请重新签收。', 409, code='AUTHORIZATION_REVOKED')
        revision = self._bound_canvas_output(job)
        signoff = revision/'user-signoff.json'
        if job.get('canvas_signoff') != str(signoff) or not signoff.is_file() or signoff.is_symlink():
            raise InvalidJobStateError('请先人工验收签收。')
        evidence = json.loads(signoff.read_bytes())
        if evidence.get('decision') != 'pass' or evidence.get('revision') != job['canvas_revision']:
            raise InvalidJobStateError('验收记录不属于当前版本。', 409)
        if not legacy:
            if evidence.get('rig_version') != job['rig_build_count']:
                raise InvalidJobStateError('验收记录不属于当前骨架版本。', 409)
            if evidence.get('human_override') is True:
                if evidence.get('reviewer') != 'user' or evidence.get('source') != 'studio_user_signoff':
                    raise InvalidJobStateError('人工覆盖记录不完整，请重新签收。', 409)
                if evidence.get('full_loop_observed') is not True or evidence.get('original_and_modules_viewed') is not True:
                    raise InvalidJobStateError('请由验收人明确确认已观看完整循环并对照原画和拆层。')
                from src.studio.signoff_recheck import hard_check_digest
                if evidence.get('hard_check_sha256') != hard_check_digest(job.get('canvas_diagnostics') or {}):
                    raise InvalidJobStateError('签收后的硬检查已变化，请重新签收。', 409)
                self._require_signed_spine(job, evidence)
                self._require_integrity_gates(job)
                return signoff
            self._require_canvas_material_source(job)
            self._human_review_attestation(job, evidence)
            if evidence.get('reference_comparison_sha256') is not None:
                video = revision/'reference-comparison.mp4'
                if not video.is_file() or evidence.get('reference_comparison_sha256') != hashlib.sha256(video.read_bytes()).hexdigest():
                    raise InvalidJobStateError('签收后的官网并排视频已变，请重新观看并签收。', 409)
            from src.studio.signoff_recheck import hard_check_digest
            if evidence.get('hard_check_sha256') != hard_check_digest(job.get('canvas_diagnostics') or {}):
                raise InvalidJobStateError('签收后的硬检查已变化，请重新签收。', 409)
        else:
            self._require_canvas_material_source(job)
        return signoff

    def _bound_job_dir(self, job):
        job_id = job.get('job_id')
        if not isinstance(job_id, str) or not job_id or job_id in {'.', '..'} or '/' in job_id or '\\' in job_id:
            raise InvalidJobStateError('任务目录与当前任务不一致。', 409)
        expected = (self.work_dir / job_id).resolve()
        try:
            actual = Path(job.get('job_dir') or '').resolve(strict=True)
        except OSError as exc:
            raise InvalidJobStateError('任务目录与当前任务不一致。', 409) from exc
        if actual != expected:
            raise InvalidJobStateError('任务目录与当前任务不一致。', 409)
        return actual

    def _bound_canvas_output(self, job):
        """Return the canvas directory only when it is exactly this job's current revision."""
        revision = job.get('canvas_revision')
        if type(revision) is not int:
            raise InvalidJobStateError('验收目录与当前版本不一致。', 409)
        expected = (self._bound_job_dir(job) / f'canvas-r{revision}').resolve()
        try:
            actual = Path(job.get('canvas_output') or '').resolve(strict=True)
        except OSError as exc:
            raise InvalidJobStateError('验收目录与当前版本不一致。', 409) from exc
        if actual != expected:
            raise InvalidJobStateError('验收目录与当前版本不一致。', 409)
        return actual

    def _discard_unbound_canvas_output(self, data):
        raw = data.get('canvas_output')
        if not raw:
            return
        revision = data.get('canvas_revision')
        job_id = data.get('job_id')
        try:
            if not isinstance(job_id, str) or type(revision) is not int:
                raise ValueError('missing binding')
            expected = (self.work_dir / job_id / f'canvas-r{revision}').resolve()
            if Path(raw).resolve(strict=True) != expected:
                raise ValueError('foreign canvas path')
        except (OSError, ValueError, TypeError):
            data['canvas_output'] = None
            data['authorization_revoked'] = data.get('authorization_revoked') or {
                'reason': 'canvas path is not bound to this job', 'at': _now_iso()}

    def _authorization_revoked(self, job) -> bool:
        if job.get('authorization_revoked'):
            return True
        try:
            marker = self._bound_job_dir(job) / 'authorization-revoked.json'
        except InvalidJobStateError:
            return True
        return marker.is_file() and not marker.is_symlink()

    def _clear_revocation_marker(self, job):
        job.pop('authorization_revoked', None)
        try:
            marker = self._bound_job_dir(job) / 'authorization-revoked.json'
        except InvalidJobStateError:
            return
        if marker.is_symlink() or not marker.is_file():
            return
        marker.unlink()

    def _quarantine_export_dir(self, folder):
        """Move this job's export directory aside. Never follow a link or leave the work dir."""
        folder = Path(folder)
        try:
            if folder.is_symlink() or not folder.is_dir():
                return
            folder.resolve().relative_to(self.work_dir.resolve())
        except (OSError, ValueError):
            return
        target = folder.with_name(folder.name + '.revoked')
        index = 1
        while target.exists():
            index += 1
            target = folder.with_name(f'{folder.name}.revoked-{index}')
        folder.rename(target)

    def _revoke_signoff_authorization(self, job, reason='recheck failed'):
        """Mark the grant revoked first. Later cleanup cannot bring the old grant back."""
        token = job.get('job_id') or id(job)
        guard = getattr(self, '_revocation_guard', None)
        if guard is None:
            guard = set()
            self._revocation_guard = guard
        if token in guard:
            return
        guard.add(token)
        try:
            record = {'reason': str(reason), 'at': _now_iso()}
            job['authorization_revoked'] = record
            job['canvas_signoff'] = None
            job['exports'] = {}
            if job.get('status') == 'ready':
                job['status'] = 'canvas_preview'
            job['locked'] = False
            job['batch_lock_owner'] = None
            job['locked_at'] = None
            job['locked_revision'] = None
            job['locked_rig_version'] = None
            job['updated_at'] = record['at']
            try:
                marker = self._bound_job_dir(job) / 'authorization-revoked.json'
                temporary = marker.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
                os.replace(temporary, marker)
            except (OSError, InvalidJobStateError):
                pass
            try:
                self._persist_job_meta(job)
            except Exception:
                pass
            try:
                output = self._bound_canvas_output(job)
            except InvalidJobStateError:
                output = None
            if output is not None:
                signoff = output / 'user-signoff.json'
                try:
                    if signoff.is_symlink() or signoff.is_file():
                        signoff.unlink()
                    self._quarantine_export_dir(output / 'exports')
                except OSError:
                    pass
            try:
                self._quarantine_export_dir(self._bound_job_dir(job) / 'exports')
            except (OSError, InvalidJobStateError):
                pass
            try:
                linked = self.batch_manager.find_item_by_job_id(job['job_id']) if job.get('job_id') else None
                if linked and linked[1].get('locked'):
                    self.batch_manager.unlock_item(linked[0], linked[1]['item_id'])
            except Exception:
                pass
        finally:
            guard.discard(token)

    def _saved_red_light(self, job, *, purpose):
        """A refusal already stored on this preview. Unmeasured gates are not a refusal."""
        if purpose == 'selfcheck':
            return None
        diagnostics = job.get('canvas_diagnostics') if isinstance(job.get('canvas_diagnostics'), dict) else {}
        from src.gates.human_preview import has_contour_backing_limit
        from src.gates.preview_diagnostics import primary_pressure_status
        from src.studio.signoff_recheck import format_hard_check_failure, hard_check_failures
        if has_contour_backing_limit(diagnostics) and not job.get('canvas_mode'):
            # Canvas-mode jobs follow the canonical contract: backing width
            # overruns are canonical L2 disclosures carried in the export
            # package, never a stored red-light block. Legacy non-canvas jobs
            # keep the strict backing limit unchanged.
            return InvalidJobStateError('轮廓补底超过本地上限，须完成调整。', 409,
                                       code='CONTOUR_BACKING_LIMIT')
        failures = [item for item in hard_check_failures(diagnostics) if item.get('gate') != 'general_rig_gates']
        if failures:
            refused = InvalidJobStateError(format_hard_check_failure(failures), 409, code='HARD_CHECK_FAILED')
            refused.failures = failures
            return refused
        # motion_floor is canonical L2 (merged stage-1 contract): an amplitude
        # miss is disclosed in the export package and in the batch traffic
        # light, it never blocks sign-off, lock or export. Hard blocks come
        # only from canonical H1-H5 reds above.
        if self._human_preview_result(job) is None and (
                primary_pressure_status(diagnostics.get('exposure_stress')) == 'fail'
                or primary_pressure_status(diagnostics.get('dynamic_silhouette_ghost'), optional=True) == 'fail'):
            return InvalidJobStateError('先通过 100% 露底和动态重影检查；150% 仅供定位。')
        return None

    def _remeasure_for_authorization(self, job_id, expected_version, *, purpose, refuse_saved=True):
        """Pixel remeasure stays outside the studio lock and the batch transaction.

        refuse_saved governs only the pre-measure refusal, and only after
        this exact version has already finished an acceptance recheck. A
        stored build-time red is not that recheck. Once the recheck exists,
        an authorization caller may reuse it without rendering again,
        because the verdict will not change. The bake worker's chained recheck is a measurement, not an
        authorization decision: a red outcome is a legitimate, recordable
        result the user must see in the workbench (e.g. a user-omitted layer
        honestly diverging from the original art), so it always measures the
        rig on disk instead of short-circuiting on stored red diagnostics.
        Nothing here weakens the gates: the measurement runs in full and any
        red it finds is still enforced at sign-off, lock and export."""
        from src.studio.signoff_recheck import remeasure_canvas_diagnostics
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if type(expected_version) is not int or expected_version != job.get('rig_build_count'):
                raise InvalidJobStateError('预览版本已经变化，请刷新后再锁定。', 409)
            # Build-time reds are not an acceptance recheck. Reuse one
            # only after this version has already been remeasured, or the
            # initial preview can never record recheck_done.
            if refuse_saved and self._version_remeasured(job):
                saved = self._saved_red_light(job, purpose=purpose)
                if saved is not None:
                    self._revoke_signoff_authorization(job, saved)
                    raise saved
            output = self._bound_canvas_output(job)
            current = job.get('canvas_diagnostics') if isinstance(job.get('canvas_diagnostics'), dict) else {}
            snapshot = json.loads(json.dumps(current))
            version = job['rig_build_count']
        try:
            diagnostics = remeasure_canvas_diagnostics(output, snapshot)
        except InvalidJobStateError:
            raise
        except Exception as exc:
            with self._state_lock:
                job = self._jobs.get(job_id)
                if job is not None and job.get('rig_build_count') == version:
                    self._revoke_signoff_authorization(job, exc)
            raise InvalidJobStateError('机器检查没能完成，这次验收未能记录：' + str(exc), 409,
                                       code='HARD_CHECK_FAILED') from exc
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None or job.get('rig_build_count') != version:
                raise InvalidJobStateError('预览版本已经变化，请刷新后再锁定。', 409)
            self._install_remeasured_diagnostics(job, diagnostics)
            job['remeasured'] = {'rig_version': version, 'finished_at': _now_iso(), 'error': None}
            self._persist_job_meta(job)

    def _install_remeasured_diagnostics(self, job, diagnostics):
        from src.gates.human_preview import rest_fidelity_pass
        current = job.get('canvas_diagnostics') if isinstance(job.get('canvas_diagnostics'), dict) else None
        if current is not None:
            current.clear()
            current.update(diagnostics)
            diagnostics = current
        dynamic = diagnostics.get('dynamic_checks') or {}
        checks = dict(job.get('canvas_checks') or {})
        checks['loop_seam'] = (diagnostics.get('loop_seam_max_diff') or 0) <= 2
        checks['rigid_no_stretch'] = (dynamic.get('rigid_max_singular_deviation') or 0) < 1e-5
        checks['original_rest_fidelity'] = rest_fidelity_pass(diagnostics)
        self._merge_human_gate_evidence(job, diagnostics)
        job['canvas_diagnostics'] = diagnostics
        job['canvas_checks'] = checks
        try:
            self._persist_job_meta(job)
        except Exception as exc:
            self._revoke_signoff_authorization(job, exc)
            raise InvalidJobStateError('机器检查没能完成，这次验收未能记录：' + str(exc), 409,
                                       code='HARD_CHECK_FAILED') from exc

    @staticmethod
    def _merge_human_gate_evidence(job, diagnostics):
        """Fill human-only gates from two different current reviewers, then keep failures."""
        manual = job.get('general_rig_selfcheck') or {}
        version = job.get('rig_build_count')
        reviews = {}
        if manual.get('rig_version') == version:
            for role in ('executor', 'lead'):
                record = (manual.get('reviews') or {}).get(role)
                if isinstance(record, dict) and record.get('rig_version') == version:
                    reviews[role] = record
        failed = {key for record in reviews.values()
                  for key, value in {**{name: False for name in record.get('failed_gates') or []},
                                     **(record.get('gates') or {})}.items() if value is False}
        names = {str(record.get('reviewer') or '').strip().casefold() for record in reviews.values()}
        agreed = (len(reviews) == 2 and len(names) == 2 and '' not in names
                  and all(record.get('passed') is True for record in reviews.values()))
        gates = diagnostics.get('general_rig_gates')
        if not isinstance(gates, dict):
            if not failed:
                return
            gates = dict(diagnostics.get('review_gates') or {})
            diagnostics['general_rig_gates'] = gates
        for key in failed:
            gates[key] = False
        if not agreed:
            return
        for key, value in list(gates.items()):
            if value is not None:
                continue
            observed = [(record.get('gates') or {}).get(key) for record in reviews.values()]
            if all(item is True for item in observed):
                gates[key] = True

    @staticmethod
    def _accept_user_human_gates(job):
        """The user's own sign-off covers gates that measurement left unset. A false machine gate stays false."""
        diagnostics = job.get('canvas_diagnostics') or {}
        for key in ('general_rig_gates', 'review_gates'):
            gates = diagnostics.get(key)
            if not isinstance(gates, dict):
                continue
            for name, value in list(gates.items()):
                if value is None:
                    gates[name] = True

    def _recheck_canvas_authorization(self, job, *, accept_human=False, measured=False, purpose=None):
        """Judge the measurement already taken outside the studio and batch locks."""
        if purpose is None:
            purpose = 'signoff' if accept_human else 'lock'
        if not measured:
            if self.batch_manager._transaction_depth or self._state_lock._is_owned():
                raise InvalidJobStateError('机器检查没能完成，这次验收未能记录。', 409,
                                           code='HARD_CHECK_FAILED')
            self._remeasure_for_authorization(job.get('job_id'), job.get('rig_build_count'), purpose=purpose)
        if accept_human:
            self._accept_user_human_gates(job)
        from src.studio.signoff_recheck import format_hard_check_failure, hard_check_failures
        # Contour-backing overruns are canonical L2 yellow (backing width
        # overruns, per the merged stage-1 contract), disclosed in the export
        # package — never a false block. The user's documented acceptance of
        # them is durable: hard blocks come only from canonical H1-H5 reds.
        failures = hard_check_failures(job.get('canvas_diagnostics') or {})
        if failures and all(row.get('gate') == 'H1_rest_fidelity' for row in failures):
            # Documented sign-off exception (approved export caliber): an H1
            # rest-fidelity red on an artifact the user knowingly signed is a
            # recorded exception, never silent — the export package carries
            # the deficiency via the signoffExceptions chain in
            # _ensure_user_signoff. The exception binds exactly the artifact
            # the user saw: pass decision, documented human override against
            # the machine findings, and the unchanged hard-check digest —
            # because remeasure just ran above, a matching digest proves the
            # evidence chain the user signed is byte-identical right now.
            # Revision/rig_version binding itself is re-verified downstream
            # (signoff path + export gate), never weakened. Every other red
            # (H2/H4/…) blocks unchanged.
            exception = StudioJobManager._rest_signoff_exception(job)
            if exception is not None:
                failures = []
        if failures:
            self._revoke_signoff_authorization(job, 'HARD_CHECK_FAILED')
            refused = InvalidJobStateError(format_hard_check_failure(failures, purpose=purpose), 409, code='HARD_CHECK_FAILED')
            refused.failures = failures
            raise refused

    def export_download_allowed(self, rel: str) -> bool:
        parts = [part for part in rel.split('/') if part]
        if 'exports' not in parts:
            return True
        job = self._jobs.get(parts[0]) if parts else None
        if not job or not job.get('exports') or self._authorization_revoked(job):
            return False
        if job.get('canvas_mode'):
            signoff = job.get('canvas_signoff')
            if not signoff or not Path(signoff).is_file() or Path(signoff).is_symlink():
                return False
        needle = '/'.join(parts)
        for record in job['exports'].values():
            if not isinstance(record, dict):
                continue
            for item in record.get('files') or []:
                if not isinstance(item, dict):
                    continue
                url = str(item.get('url') or '')
                filename = item.get('filename')
                if url.endswith('/' + needle) or url.endswith(needle):
                    return True
                if filename and filename == parts[-1]:
                    return True
        return False

    def _registered_review(self, job):
        return bool(job.get('review_source')) or job.get('semantic_source') == 'review_registration'

    def _bake_registered_motion(self, job_id, payload, tweaks, binding):
        """Save a mounted review rig in place. Do not rerun the old canvas generator."""
        from src.studio.fast_motion_tweak import bake_motion_revision
        self._acquire_serial(job_id, wait=True)
        destination = None
        try:
            with self._state_lock:
                job = self._jobs.get(job_id)
                if job is None:
                    raise JobNotFoundError(job_id)
                self._assert_unlocked(job)
                self._verify_tweak_binding(job, binding)
                source = Path(job['canvas_output'])
                revision = int(job.get('canvas_revision') or 1)
                previous_count = job['rig_build_count']
                rows = copy.deepcopy(job.get('canvas_layers') or [])
                spec = copy.deepcopy(job.get('rig_spec') or {})
                previous_global = job.get('canvas_global_motion_scale') or 1
                urls = {key: job.get(key) for key in (
                    'rig_url', 'health_report_url', 'canvas_preview_html', 'canvas_seam_preview',
                    'canvas_live_rig_url', 'canvas_diagnostics_url', 'canvas_all_layers_url')}
            destination = source.parent / f'canvas-r{revision + 1}'
            with self._state_lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job['remeasured'] = None
            baseline = Path(job['job_dir']) / 'canvas-r1'
            baked = bake_motion_revision(
                source, destination, rows=rows, layers=tweaks.get('layers') or {},
                modules=tweaks.get('modules') or {}, global_scale=tweaks.get('global_motion_scale', previous_global),
                previous_global=previous_global, spec=spec, baseline=baseline)
            with self._state_lock:
                job = self._jobs.get(job_id)
                if job is None or job.get('rig_build_count') != previous_count or job.get('locked'):
                    raise InvalidJobStateError('预览版本已经变化，请刷新后重新调整。', 409)
                next_revision = revision + 1
                job['canvas_output'] = str(destination)
                job['canvas_revision'] = next_revision
                job['rig_build_count'] = previous_count + 1
                # The reuse bake refreshed the on-disk diagnostics (spine digest,
                # dropped derived entries); carry the same evidence into memory or
                # the chained recheck reads the stale digest of the previous spine.
                try:
                    disk_diagnostics = json.loads((destination / 'preview-diagnostics.json').read_text(encoding='utf-8'))
                    if isinstance(disk_diagnostics, dict):
                        job['canvas_diagnostics'] = disk_diagnostics
                except (OSError, ValueError):
                    pass
                job['canvas_global_motion_scale'] = tweaks.get('global_motion_scale', previous_global)
                job['canvas_layers'] = baked['rows']
                for row in job['canvas_layers']:
                    for key in ('thumb_url', 'seam_crops_url'):
                        row[key] = self._shift_canvas_url(row.get(key), revision, next_revision)
                for key, value in urls.items():
                    job[key] = self._shift_canvas_url(value, revision, next_revision)
                spine_name = baked['spine_name']
                job['rig_url'] = self._job_url(job_id, f'canvas-r{next_revision}/rig/{spine_name}')
                job['canvas_live_rig_url'] = self._job_url(job_id, f'canvas-r{next_revision}/rig/live.spine.json')
                job['canvas_signoff'] = None
                job['human_override'] = False
                job['exports'] = {}
                job['status'] = 'canvas_preview'
                job['updated_at'] = _now_iso()
                config = job.setdefault('canvas_config', {})
                config['tweaks'] = tweaks
                # Persist this character's saved amplitude so a fresh preview
                # of the same artwork starts from the user's latest tuning.
                try:
                    from src.studio.character_motion_defaults import store_character_motion_defaults
                    parts_json = destination / 'prepared' / 'parts' / 'parts.json'
                    if not parts_json.is_file():
                        parts_json = destination / 'parts' / 'parts.json'
                    if parts_json.is_file():
                        requests = dict((job.get('rig_spec') or {}).get('canvas_motion_requests') or {})
                        for mid, change in (tweaks.get('modules') or {}).items():
                            if isinstance(change, dict) and type(change.get('motion_ratio')) in (int, float) and not isinstance(change.get('motion_ratio'), bool):
                                requests[mid] = float(change['motion_ratio'])
                        store_character_motion_defaults(
                            self.work_dir, parts_json, requests,
                            tweaks.get('global_motion_scale', previous_global),
                            character=job['character'])
                except Exception:
                    pass
                self._persist_job_meta(job)
                destination = None
                return self._public_view(job)
        finally:
            if destination is not None:
                shutil.rmtree(destination, ignore_errors=True)
            self._release_serial()

    @staticmethod
    def _shift_canvas_url(url, old_revision, new_revision):
        if not isinstance(url, str):
            return url
        return url.replace(f'/canvas-r{old_revision}/', f'/canvas-r{new_revision}/')

    def _human_override_evidence(self, job):
        if not job or not job.get('canvas_mode') or not job.get('canvas_signoff'):
            return None
        try:
            path = Path(job['canvas_signoff'])
            if path.is_symlink() or not path.is_file():
                return None
            evidence = json.loads(path.read_bytes())
        except (OSError, ValueError):
            return None
        if (evidence.get('human_override') is True and evidence.get('decision') == 'pass'
                and evidence.get('revision') == job.get('canvas_revision')
                and evidence.get('rig_version') == job.get('rig_build_count')):
            return evidence
        return None

    def _machine_findings(self, job):
        diagnostics = job.get('canvas_diagnostics') or {}
        warnings = []
        for key, value in (diagnostics.get('review_gates') or {}).items():
            if value is False:
                warnings.append(f'{key}=false')
        floor = diagnostics.get('motion_floor') or {}
        if floor.get('status') == 'fail':
            warnings.append('motion_floor=fail')
        for key in ('dynamic_silhouette_ghost', 'exposure_stress'):
            if (diagnostics.get(key) or {}).get('status') == 'fail':
                warnings.append(f'{key}=fail')
        from src.gates.human_preview import has_contour_backing_limit
        if has_contour_backing_limit(diagnostics):
            warnings.append('contour_backing_limit')
        return {'review_gates': copy.deepcopy(diagnostics.get('review_gates')),
                'motion_floor_status': floor.get('status'), 'warnings': warnings}

    def _canonical_hard_red(self, job):
        """True only for a canonical H1–H5 failure.

        Unmeasured gates (None) and L2 yellows such as motion-floor amplitude
        are not hard reds. They stay on the normal accept path.
        """
        from src.studio.signoff_recheck import hard_check_failures
        return bool(hard_check_failures((job or {}).get('canvas_diagnostics') or {}))

    def _human_override_warranted(self, job):
        """An override is only honest when this version has a canonical hard red.

        A green or yellow preview must stay on the normal accept path, which
        still checks source evidence and pressure. A motion-floor miss or an
        unmeasured human gate must not relabel the sign-off as an override.
        """
        return self._canonical_hard_red(job)

    def _require_integrity_gates(self, job):
        """Human sign-off can accept machine warnings, not a broken source or structure."""
        output = self._bound_canvas_output(job)
        report_path = output / 'rig' / 'health-report.json'
        try:
            if report_path.is_symlink() or not report_path.is_file():
                raise ValueError('missing health')
            report = json.loads(report_path.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError) as exc:
            raise InvalidJobStateError('rest_diff 缺失或失败，不能以人工签收覆盖基础结构错误。') from exc
        rest = (report.get('hardGates') or {}).get('rest_diff')
        if not isinstance(rest, dict) or rest.get('passed') is not True:
            raise InvalidJobStateError('rest_diff 缺失或失败，不能以人工签收覆盖基础结构错误。')
        from src.gates.review_binding import ExportApprovalError, require_passed_rigidity
        try:
            require_passed_rigidity(report)
        except ExportApprovalError as exc:
            raise InvalidJobStateError(str(exc)) from exc
        source_gate = (report.get('hardGates') or {}).get('material_source') or {}
        if source_gate.get('passed') is not True:
            raise InvalidJobStateError('本版缺少通过的分层来源校验，不能使用旧签收导出。')
        self._require_canvas_material_source(job)

    def _require_signed_spine(self, job, evidence):
        recorded = evidence.get('spine_sha256')
        try:
            output = self._bound_canvas_output(job)
            build = json.loads((output / 'rig' / 'rig-build-report.json').read_text(encoding='utf-8'))
            spine = output / 'rig' / build['spineFile']
            if spine.is_symlink() or not spine.is_file():
                raise ValueError('missing spine')
            actual = hashlib.sha256(spine.read_bytes()).hexdigest()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise InvalidJobStateError('签收后的骨架已变化，请重新签收。', 409) from exc
        if not isinstance(recorded, str) or recorded != actual:
            raise InvalidJobStateError('签收后的骨架已变化，请重新签收。', 409)

    def _require_override_files(self, job):
        output = Path(job.get('canvas_output') or '')
        if output.is_symlink() or not output.is_dir():
            raise InvalidJobStateError('当前预览文件不完整，不能锁定或导出。', 409)
        rig = output / 'rig'
        try:
            report = json.loads((rig / 'rig-build-report.json').read_text(encoding='utf-8'))
            spine_name = report.get('spineFile')
            spine_path = rig / spine_name
            if not isinstance(spine_name, str) or spine_path.is_symlink() or not spine_path.is_file():
                raise ValueError('missing spine')
            spine = json.loads(spine_path.read_text(encoding='utf-8'))
            images = rig / 'images'
            attachments = [slot.get('attachment') for slot in spine.get('slots') or [] if slot.get('attachment')]
            if not attachments or not spine.get('bones'):
                raise ValueError('empty rig')
            for name in attachments:
                image = images / f'{name}.png'
                if image.is_symlink() or not image.is_file() or image.stat().st_size <= 0:
                    raise ValueError('missing image')
            htmls = [path for path in output.glob('*-standalone-preview.html') if path.is_file() and not path.is_symlink()]
            diagnostics = output / 'preview-diagnostics.json'
            if not htmls or diagnostics.is_symlink() or not diagnostics.is_file():
                raise ValueError('missing preview')
        except (OSError, ValueError, TypeError) as exc:
            raise InvalidJobStateError('当前预览文件不完整，不能锁定或导出。', 409) from exc

    def _commit_human_override(self, job_id, payload, *, batch_id=None, item_id=None):
        """Record an honest red-light sign-off and lock it. No pixel remeasure."""
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        if not job.get('canvas_mode') or job.get('status') not in ('canvas_preview', 'ready'):
            raise InvalidJobStateError('当前没有可签收的Canvas预览。')
        expected = payload.get('expected_rig_version')
        if type(expected) is not int or expected != job.get('rig_build_count'):
            raise InvalidJobStateError('预览版本已经变化，请刷新后再锁定。', 409)
        if payload.get('decision') not in (None, 'pass'):
            raise InvalidJobStateError('请明确确认验收。')
        if payload.get('full_loop_observed') is not True or payload.get('original_and_modules_viewed') is not True:
            raise InvalidJobStateError('请由验收人明确确认已观看完整循环并对照原画和拆层。')
        if job.get('locked') and not (batch_id and item_id):
            return self._public_view(job)
        if not self._human_override_warranted(job):
            raise InvalidJobStateError(
                '这一版没有需要人工确认的红灯，请直接通过验收，不要走人工覆盖。', 409)
        if not self._version_remeasured(job):
            raise InvalidJobStateError(
                '这一版还没完成后台复检，暂时不能验收；复检完成后按钮会自动可用。'
                '如果刚才保存过微调，请等「正在后台复核」的提示消失后再点。', 409)
        self._require_override_files(job)
        self._require_integrity_gates(job)
        from src.studio.signoff_recheck import hard_check_digest
        findings = self._machine_findings(job)
        try:
            output = self._bound_canvas_output(job)
            build = json.loads((output / 'rig' / 'rig-build-report.json').read_text(encoding='utf-8'))
            spine_sha = hashlib.sha256((output / 'rig' / build['spineFile']).read_bytes()).hexdigest()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise InvalidJobStateError('当前预览文件不完整，不能锁定或导出。', 409) from exc
        quote = payload.get('user_quote')
        if not isinstance(quote, str) or not quote.strip():
            quote = '用户确认按当前机器警告锁定并导出。'
        evidence = {
            'decision': 'pass', 'human_override': True, 'machine_findings': findings,
            'reviewer': 'user', 'source': 'studio_user_signoff', 'user_quote': quote.strip(),
            'full_loop_observed': True, 'original_and_modules_viewed': True,
            'revision': job.get('canvas_revision'), 'rig_version': job.get('rig_build_count'),
            'hard_check_sha256': hard_check_digest(job.get('canvas_diagnostics') or {}),
            'spine_sha256': spine_sha,
            'date': _now_iso(),
        }
        signoff = self._bound_canvas_output(job) / 'user-signoff.json'
        pending = signoff.with_suffix('.tmp')
        pending.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(pending, signoff)
        self._clear_revocation_marker(job)
        now = _now_iso()
        job.update(status='ready', canvas_signoff=str(signoff), human_override=True, updated_at=now)
        if not job.get('locked'):
            job['locked'] = True
            job['locked_at'] = now
            job['locked_revision'] = job.get('canvas_revision')
            job['locked_rig_version'] = job.get('rig_build_count')
        if batch_id and item_id:
            job['batch_lock_owner'] = [batch_id, item_id]
            self.batch_manager.lock_item(
                batch_id, item_id, revision=job.get('locked_revision'),
                rig_version=job.get('locked_rig_version'), locked_at=job.get('locked_at'))
        else:
            linked = self.batch_manager.find_item_by_job_id(job_id)
            if linked and not linked[1].get('locked'):
                job['batch_lock_owner'] = [linked[0], linked[1]['item_id']]
                self.batch_manager.lock_item(
                    linked[0], linked[1]['item_id'], revision=job.get('locked_revision'),
                    rig_version=job.get('locked_rig_version'), locked_at=job.get('locked_at'))
        self._persist_job_meta(job)
        return self._public_view(job)

    def canvas_signoff_job(self, job_id, payload):
        # Everything checkable without touching the pixels runs first, so a
        # missing checkbox or stale page rejects in milliseconds instead of
        # after the multi-minute recheck. The pixel remeasure itself moves to
        # the background: the page keeps working and polls signoff_state.
        if payload.get('human_override') is True:
            self._acquire_serial(job_id)
            try:
                with self._state_lock, self.batch_manager.transaction():
                    job = self._jobs.get(job_id)
                    if job is not None and self._tweak_busy(job):
                        raise InvalidJobStateError('新预览还在后台生成中，等生成完成后再验收。', 409)
                    return self._commit_human_override(job_id, payload)
            finally:
                self._release_serial()
        with self._state_lock:
            job=self._jobs.get(job_id)
            if job is None: raise JobNotFoundError(job_id)
            if not job.get('canvas_mode') or job['status'] not in ('canvas_preview','ready'):
                raise InvalidJobStateError('当前没有可签收的Canvas预览。')
            expected = payload.get('expected_rig_version')
            if type(expected) is not int:
                raise InvalidJobStateError('请从当前版本提交验收。', 409)
            if expected != job['rig_build_count']:
                raise InvalidJobStateError('预览版本已经变化，请重新观看并验收。', 409)
            if self._tweak_busy(job):
                raise InvalidJobStateError('新预览还在后台生成中，等生成完成后再验收。', 409)
            if payload.get('decision') != 'pass':
                raise InvalidJobStateError('基础检查通过且实际验收后才能签收。')
            self._human_review_attestation(job, payload)
            # Gate-evidence completeness is cheap structural validation. It
            # must never wait behind the pixel remeasure: incomplete evidence
            # rejects here, in milliseconds.
            self._require_signoff_gate_evidence(job)
            existing = job.get('signoff_state') or {}
            if existing.get('status') == 'running':
                raise InvalidJobStateError('验收复核正在进行中，请稍候。', 409)
            # Deliberately no publish guard here: re-submitting acceptance on a
            # locked artifact is the re-verification path — the background
            # worker's recheck is what revokes the authorization chain when the
            # evidence no longer holds. Rejecting locked submissions would
            # silently retire that defense.
            job['signoff_state'] = {
                'status': 'running', 'submitted_at': _now_iso(),
                'rig_version': expected, 'error': None,
                'payload': copy.deepcopy(payload),
            }
            job['updated_at'] = _now_iso()
            self._persist_job_meta(job)
        self._ensure_signoff_worker(job_id)
        return self._public_view(job)

    def _ensure_signoff_worker(self, job_id):
        with self._state_lock:
            existing = self._signoff_threads.get(job_id)
            if existing is not None and existing.is_alive():
                return
            worker = threading.Thread(target=self._signoff_worker, args=(job_id,),
                                      name=f'signoff-{job_id}', daemon=True)
            self._signoff_threads[job_id] = worker
            worker.start()

    def _signoff_worker(self, job_id):
        acquired = False
        try:
            try:
                self._acquire_serial(job_id, wait=True)
                acquired = True
            except Exception as exc:
                # Waiting out the serial lock must not leave the page on
                # "running" forever when the wait itself fails.
                with self._state_lock:
                    self._finish_signoff_locked(job_id, self._plain_tweak_error(exc), token=None)
                return
            with self._state_lock:
                job = self._jobs.get(job_id)
                token = ((job or {}).get('signoff_state') or {}).get('submitted_at')
            error = None
            try:
                self._run_background_signoff(job_id)
            except Exception as exc:  # worker records, never raises across pages
                error = self._plain_tweak_error(exc)
            with self._state_lock:
                self._finish_signoff_locked(job_id, error, token=token)
        finally:
            if acquired:
                self._release_serial()
            self._finish_worker(
                self._signoff_threads, job_id, self._signoff_worker,
                lambda job: (job.get('signoff_state') or {}).get('status') == 'running')

    def _finish_signoff_locked(self, job_id, error, *, token):
        """Record the signoff outcome. Caller holds the state lock.

        A token of None closes whatever submission is still running (the
        serial-lock wait failed before a submission could be identified).
        A captured token never completes a newer submission that replaced it.
        """
        job = self._jobs.get(job_id)
        if job is None:
            return
        state = job.get('signoff_state') or {}
        if state.get('status') != 'running':
            return
        if token is not None and state.get('submitted_at') != token:
            return
        state['finished_at'] = _now_iso()
        if error is not None:
            state.update(status='failed', error=error)
        else:
            state.update(status='done', error=None)
        job['signoff_state'] = state
        job['updated_at'] = _now_iso()
        self._persist_job_meta(job)

    def _finish_worker(self, registry, job_id, starter, still_needed):
        """Unregister this thread, then start a successor if new work arrived.

        Submit records the new state and skips starting a thread while this
        one is still alive. Checking again under the same lock, after the
        unregister, is what closes that window.
        """
        with self._state_lock:
            if registry.get(job_id) is threading.current_thread():
                registry.pop(job_id, None)
            job = self._jobs.get(job_id)
            if job is None or not still_needed(job) or registry.get(job_id) is not None:
                return
            worker = threading.Thread(target=starter, args=(job_id,), daemon=True)
            registry[job_id] = worker
            worker.start()

    def _run_background_signoff(self, job_id):
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            state = job.get('signoff_state') or {}
            payload = copy.deepcopy(state.get('payload') or {})
            expected = state.get('rig_version')
        with self._state_lock:
            job = self._jobs.get(job_id)
            already_measured = bool(job) and self._version_remeasured(job)
        if not already_measured:
            self._remeasure_for_authorization(job_id, expected, purpose='signoff')
        with self.batch_manager.transaction():
            job=self._jobs.get(job_id)
            if job is None: raise JobNotFoundError(job_id)
            if expected != job['rig_build_count']:
                raise InvalidJobStateError('预览版本已经变化，请重新观看并验收。', 409)
            self._recheck_canvas_authorization(job, accept_human=True, measured=True, purpose='signoff')
            self._require_signoff_gate_evidence(job)
            try:
                self._require_canvas_material_source(job)
                if not self._canvas_files_ready(job):
                    raise InvalidJobStateError('基础检查通过且实际验收后才能签收。')
                self._check_canvas_pressure(job)
                self._record_canvas_signoff(job, self._human_review_attestation(job, payload))
                self._persist_job_meta(job)
            except Exception as exc:
                self._revoke_signoff_authorization(job, exc)
                raise

    def _export_batch_link(self, job_id):
        return (self.batch_manager.find_item_by_job_id(job_id, locked_only=True)
                or self.batch_manager.find_item_by_job_id(job_id))

    @staticmethod
    def _require_contour_backing_within_limit(job):
        from src.gates.human_preview import has_contour_backing_limit

        if has_contour_backing_limit(job.get('canvas_diagnostics') or {}):
            raise InvalidJobStateError('轮廓补底超过本地上限，须完成调整。', 409,
                                       code='CONTOUR_BACKING_LIMIT')

    @staticmethod
    def _require_signoff_gate_evidence(job):
        """Fail closed on lenient or incomplete gate evidence before any signoff,
        lock or export mutation. A P4 pending-review preview is meant to be
        looked at and iterated, never signed off as-is; unknown policies,
        missing key sets or non-boolean values reject just the same."""
        from src.gates.human_preview import validate_signoff_gate_evidence

        general_contract = StudioJobManager._general_rig_contract(job)
        reason = validate_signoff_gate_evidence(job.get('canvas_diagnostics') or {},
                                                general_rig_contract=general_contract)
        if reason is not None:
            raise InvalidJobStateError(reason, 409, code='SIGNOFF_GATE_EVIDENCE_REQUIRED')

    @staticmethod
    def _general_rig_contract(job):
        """Read the general-rig fact from the authoritative artifact: the
        current rig-build-report.json moduleContract, resolved inside the job's
        revision directory and — whenever the diagnostics already recorded its
        digest — verified byte for byte. A tampered or missing contract can
        never downgrade a general rig to the legacy path: any failure here
        fails closed as a general rig. Recomputation is a separate change;
        this only answers the contract question."""
        try:
            from src.gates.review_binding import resolve_evidence_path
            rig_dir = Path(job['job_dir']).resolve(strict=True) / 'rig'
            if job.get('canvas_mode'):
                rig_dir = Path(job['canvas_output']).resolve(strict=True) / 'rig'
            report_path = resolve_evidence_path('rig-build-report.json', root=rig_dir)
            raw = report_path.read_bytes()
            recorded = ((job.get('canvas_diagnostics') or {}).get('motion_evidence_sha256') or {}).get('build')
            if recorded and hashlib.sha256(raw).hexdigest() != recorded:
                return True
            report = json.loads(raw)
            contract = report.get('moduleContract') or {}
            return bool(contract.get('generalRig'))
        except (OSError, KeyError, ValueError, TypeError):
            return True

    def _require_current_export_job(self, job, *, contour=True):
        if contour:
            # Canvas-mode jobs follow the canonical contract: backing width
            # overruns are L2 disclosures (export_gate_verdict), not blocks.
            # Legacy non-canvas jobs keep the strict backing limit unchanged.
            if not job.get('canvas_mode'):
                self._require_contour_backing_within_limit(job)
            self._require_signoff_gate_evidence(job)
        from src.gates.review_binding import resolve_evidence_path
        try:
            job_dir = Path(job['job_dir']).resolve(strict=True)
            if job_dir != self.work_dir/job['job_id']:
                raise ValueError('job directory differs from job identity')
            state = json.loads(resolve_evidence_path('job-state.json', root=job_dir).read_bytes())
            if not isinstance(state, dict) or state.get('job_id') != job['job_id']:
                raise ValueError('persisted job identity mismatch')
            if _canonical_digest(state) != _canonical_digest(self._persistable_job_state(job)):
                raise ValueError('persisted job differs from current state')
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise InvalidJobStateError('任务磁盘状态缺失或已变化，请刷新后重新发起导出。', 409) from exc

    @contextmanager
    def _staged_export(self, destination, validate):
        with tempfile.TemporaryDirectory(prefix='.studio-export-', dir=destination.parent) as temporary:
            staging = Path(temporary)
            yield staging
            validate()
            for artifact in sorted(staging.rglob('*')):
                if artifact.is_file():
                    target = destination/artifact.relative_to(staging)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(artifact, target)

    def export_job(self, job_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        queued_link = self._export_batch_link(job_id)
        self._acquire_serial(job_id)
        try:
            with self._state_lock:
                preview = self._jobs.get(job_id)
                if preview is None:
                    raise JobNotFoundError(job_id)
                if self._tweak_busy(preview):
                    raise InvalidJobStateError('新预览还在后台生成中，等生成完成后再导出。', 409)
                self._require_current_export_job(preview, contour=False)
                canvas = bool(preview.get('canvas_mode'))
                version = preview.get('rig_build_count')
                override = self._human_override_evidence(preview) is not None
            if canvas and not override:
                self._remeasure_for_authorization(job_id, version, purpose='export')
            with self._state_lock, self.batch_manager.transaction():
                job = self._jobs.get(job_id)
                if job is None:
                    raise JobNotFoundError(job_id)
                self._require_current_export_job(job, contour=False)
                if job.get('canvas_mode') and self._human_override_evidence(job) is None:
                    self._recheck_canvas_authorization(job, measured=True, purpose='export')
                if self._human_override_evidence(job) is None:
                    self._require_current_export_job(job)
                else:
                    self._require_override_files(job)
                link = self._export_batch_link(job_id)
                if link != queued_link:
                    raise InvalidJobStateError('导出前批次绑定已变化，请刷新。', 409)
                owner = job.get('batch_lock_owner')
                if owner is not None or job.get('batch_id'):
                    expected_batch = owner[0] if owner is not None else job['batch_id']
                    if not link or link[0] != expected_batch or (owner is not None and link[1]['item_id'] != owner[1]):
                        raise InvalidJobStateError('导出任务已脱离原批次条目，请刷新。', 409)
                legacy = False
                if link and link[1].get('locked'):
                    legacy = self._require_batch_lock_owner(*link, job)
                elif owner is not None:
                    raise InvalidJobStateError('原批次条目不再持有该任务的锁，请刷新。', 409)
                def before_publish():
                    self._require_current_export_job(job, contour=self._human_override_evidence(job) is None)
                    if self._export_batch_link(job_id) != link:
                        raise InvalidJobStateError('导出期间批次绑定已变化，请重新发起。', 409)

                if job.get('canvas_mode'):
                    return self._export_canvas_package(job, payload, legacy=legacy, before_publish=before_publish)
                return self._export_module_package(job, payload, before_publish=before_publish)
        finally:
            self._release_serial()

    def _export_canvas_package(self, job, payload, *, legacy, before_publish):
        job_id = job['job_id']
        if (self._human_override_evidence(job) is None and self._motion_floor_required(job_id)
                and payload.get('expected_rig_version') != job['rig_build_count']):
            raise InvalidJobStateError('请从当前已签收预览发起导出。', 409)
        if self._human_override_evidence(job) is None:
            try:
                self._check_canvas_pressure(job)
            except InvalidJobStateError as exc:
                self._revoke_signoff_authorization(job, exc)
                raise
        out = Path(job['canvas_output'])
        signoff = self._canvas_signoff_path(job, legacy=legacy)
        with self._staged_export(out/'exports', before_publish) as staging:
            result = export_default_package(out/'rig', staging, render_previews=False, user_signoff_path=signoff)
            files = [out/'exports'/Path(result[key]).name for key in ('zip_path', 'standalone_html')]
        files.extend(sorted(out.glob('*-preview-*.mp4')))
        if (out/'reference-comparison.json').is_file():
            try:
                from src.gates.review_binding import verify_reference_comparison
                files.append(verify_reference_comparison(out))
            except Exception:
                # An unverifiable comparison is never offered for download;
                # the export package itself carries the disclosure instead.
                pass
        record = {'kind':'spine_package','files':[
            {'label':path.name,'filename':path.name,'url':self._job_url(job_id,path.relative_to(Path(job['job_dir'])).as_posix())}
            for path in files]}
        job['exports']['spine_package'] = record
        self._persist_job_meta(job)
        return record

    def _export_module_package(self, job, payload, *, before_publish):
        job_id = job['job_id']
        kind = str(payload.get("kind") or "spine_package")
        if kind not in ("spine_package", "preview_video", "transparent_web", "standalone_html"):
            raise ValueError(f"不支持的导出类型 {kind!r}，可选：spine_package / preview_video / transparent_web / standalone_html")

        quality = (job.get("health_report") or {}).get("quality") or {}
        if (job["status"] != "ready" or (job.get("module_contract") or {}).get("version") != 2
                or quality.get("overall", {}).get("exportAllowed") is not True):
            raise InvalidJobStateError(f"完整模块、机器检查及当前版本的视觉验收全部通过后才能导出，当前状态为 {job['status']}。")
        job_dir = Path(job["job_dir"])

        rig_dir = job_dir / "rig"
        if job.get("review_binding") != self._review_binding(job):
            raise InvalidJobStateError("验收后的输入、模块或动画文件已变化，请重新检查，旧通过结果不能用于导出。")
        with self._staged_export(job_dir/'exports', before_publish) as staging:
            record = self._render_module_export(job_id, payload, kind, rig_dir, staging)
        job['exports'][kind] = record
        job['updated_at'] = _now_iso()
        self._persist_job_meta(job)
        return record

    def _render_module_export(self, job_id, payload, kind, rig_dir, exports_dir):
        if kind == "spine_package":
            res = export_default_package(rig_dir, exports_dir, render_previews=False)
            zip_name = Path(res["zip_path"]).name
            files = [
                {
                    "label": "Spine 4.2 工程包 (.zip)",
                    "filename": zip_name,
                    "url": self._job_url(job_id, f"exports/{zip_name}"),
                }
            ]
            html_item = _standalone_html_download(job_id, res.get("standalone_html"), self._job_url)
            if html_item:
                files.append(html_item)
            record = {
                "kind": kind,
                "created_at": _now_iso(),
                "files": files,
                "manifest": res["zip_entries"] + ([html_item["filename"]] if html_item else []),
                "notice": None,
            }
        elif kind == "preview_video":
            res = export_default_package(
                rig_dir,
                exports_dir,
                render_previews=True,
                preview_fps=int(payload.get("fps", 15)),
                preview_max_frames=payload.get("max_frames"),
            )
            files: List[Dict[str, str]] = []
            zip_name = Path(res["zip_path"]).name
            files.append(
                {
                    "label": "Spine 4.2 工程包 (.zip)",
                    "filename": zip_name,
                    "url": self._job_url(job_id, f"exports/{zip_name}"),
                }
            )
            if res["previews"].get("dark"):
                dn = Path(res["previews"]["dark"]).name
                files.append(
                    {
                        "label": "深底预览视频 (.mp4)",
                        "filename": dn,
                        "url": self._job_url(job_id, f"exports/{dn}"),
                    }
                )
            if res["previews"].get("light"):
                ln = Path(res["previews"]["light"]).name
                files.append(
                    {
                        "label": "浅底预览视频 (.mp4)",
                        "filename": ln,
                        "url": self._job_url(job_id, f"exports/{ln}"),
                    }
                )
            html_item = _standalone_html_download(job_id, res.get("standalone_html"), self._job_url)
            if html_item:
                files.append(html_item)
            record = {
                "kind": kind,
                "created_at": _now_iso(),
                "files": files,
                "manifest": [f["filename"] for f in files],
                "notice": res.get("preview_notice"),
            }
        elif kind == "standalone_html":
            html_path = exports_dir / "standalone-preview.html"
            html_res = export_standalone_html(rig_dir, html_path)
            html_item = _standalone_html_download(job_id, html_res["html_path"], self._job_url)
            record = {
                "kind": kind,
                "created_at": _now_iso(),
                "files": [html_item] if html_item else [],
                "manifest": [html_item["filename"]] if html_item else [],
                "notice": None,
            }
        else:
            web_dir = exports_dir / "web"
            res = export_transparent_web(
                rig_dir,
                web_dir,
                fps=int(payload.get("fps", 30)),
                max_frames=payload.get("max_frames"),
            )
            files = []
            mapping = [
                ("packed_h264_mp4", "透明打包 H.264 (.mp4)"),
                ("packed_av1_mp4", "透明打包 AV1 (.mp4)"),
                ("alpha_vp9_webm", "原生透明 VP9 (.webm)"),
                ("poster_webp", "首帧静态图 (.webp)"),
            ]
            for key, label in mapping:
                fp = res.get(key)
                if fp:
                    fn = Path(fp).name
                    files.append(
                        {
                            "label": label,
                            "filename": fn,
                            "url": self._job_url(job_id, f"exports/web/{fn}"),
                        }
                    )
            record = {
                "kind": kind,
                "created_at": _now_iso(),
                "files": files,
                "manifest": [f["filename"] for f in files],
                "notice": None,
            }

        return record

    def lock_job(self, job_id: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = payload or {}
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if job.get('status') == 'running':
                raise InvalidJobStateError('预览正在生成，请完成后再审核锁定。', 409)
            expected = payload.get('expected_rig_version', job.get('rig_build_count'))
            canvas = bool(job.get('canvas_mode'))
        self._acquire_serial(job_id, wait=True)
        try:
            if canvas:
                self._remeasure_for_authorization(job_id, expected, purpose='lock')
            with self._state_lock, self.batch_manager.transaction():
                return self._lock_job_version(job_id, expected, payload, measured=canvas)
        finally:
            self._release_serial()

    @staticmethod
    def _agent_review_status(job):
        manual = (job or {}).get('general_rig_selfcheck') or {}
        reviews = (manual.get('reviews') or {}) if manual.get('rig_version') == (job or {}).get('rig_build_count') else {}
        executor = (reviews.get('executor') or {}).get('passed') is True
        lead = (reviews.get('lead') or {}).get('passed') is True
        names = {str((reviews.get(role) or {}).get('reviewer') or '').strip().casefold()
                 for role in ('executor', 'lead') if (reviews.get(role) or {}).get('passed') is True}
        if executor and lead and len(names) == 2:
            return 'reviewed'
        if executor:
            return 'awaiting_lead'
        return 'awaiting_executor'

    @staticmethod
    def _preview_progress_label(gates, unmeasured):
        pending = list(unmeasured or [])
        measured = sum(type(value) is bool for value in gates.values())
        human = sum(value is None and key not in pending for key, value in gates.items())
        words = '零一二三四五六七八九'
        def count(value):
            if value == 2:
                return '两'
            return words[value] if 0 <= value < len(words) else str(value)
        parts = []
        if measured:
            parts.append(f'{count(measured)}项已测')
        if pending:
            parts.append(f'{count(len(pending))}项签收时复测')
        if human:
            parts.append(f'{count(human)}项待人工复核')
        return '；'.join(parts)

    @staticmethod
    def _human_preview_result(job):
        from src.gates.human_preview import (READY_LABEL, REVIEW_POLICY, has_contour_backing_limit,
                                             review_gates, review_warnings)

        diagnostics = (job or {}).get('canvas_diagnostics') or {}
        policy = diagnostics.get('review_policy', None)
        if policy not in (None, REVIEW_POLICY) and 'general_rig_gates' not in diagnostics:
            measured = review_gates(diagnostics)
            pending = ('no_gaps', 'no_deformation', 'one_object_per_part')
            gates = {'original_rest': measured.get('original_rest') is True,
                     'independent_motion': measured.get('independent_motion') is True,
                     **{key: None for key in pending}, 'no_visible_effect_cut': None}
            return {'gates': gates, 'passed': False, 'review_roles': [],
                    'unmeasured_gates': list(pending),
                    'label': StudioJobManager._preview_progress_label(gates, pending),
                    'warnings': review_warnings(diagnostics)}
        if 'general_rig_gates' in diagnostics:
            gates = dict(diagnostics['general_rig_gates'])
            if (diagnostics.get('motion_floor') or {}).get('status') != 'pass':
                gates['independent_motion'] = False
            if has_contour_backing_limit(diagnostics):
                gates['no_gaps'] = False
            manual = (job or {}).get('general_rig_selfcheck') or {}
            version = (job or {}).get('rig_build_count')
            current = manual.get('reviews', {}) if manual.get('rig_version') == version else {}
            reviews = {role: current[role] for role in ('executor', 'lead')
                       if role in current and current[role].get('rig_version') == version}
            complete = len(reviews) == 2 and len({record['reviewer'].casefold() for record in reviews.values()}) == 2
            failed_gates = {key for record in reviews.values() for key in record.get('failed_gates', [])}
            for key, result in gates.items():
                observed = [record['gates'].get(key) for record in reviews.values()]
                if result is False or key in failed_gates or False in observed:
                    gates[key] = False
                elif result is None and complete and all(value is True for value in observed):
                    gates[key] = True
            passed = all(value is True for value in gates.values())
            return {'gates': gates, 'passed': passed,
                    'review_roles': list(reviews),
                    'label': READY_LABEL if passed else '六项验收待复核', 'warnings': review_warnings(diagnostics)}
        if diagnostics.get('review_policy') != REVIEW_POLICY:
            return None
        gates = review_gates(diagnostics)
        return {'gates': gates, 'passed': all(gates.values()), 'label': READY_LABEL,
                'warnings': review_warnings(diagnostics)}

    @staticmethod
    def _canvas_checks_allow_review(job):
        current = StudioJobManager._human_preview_result(job)
        checks = job.get('canvas_checks') or {}
        if current is not None:
            machine_clear = not any(value is False for value in (current.get('gates') or {}).values())
            return machine_clear and checks.get('files_complete') is True and checks.get('material_source_valid') is True
        return bool(checks) and all(checks.values())

    @staticmethod
    def _canvas_files_ready(job):
        checks = job.get('canvas_checks') or {}
        return checks.get('files_complete') is True and checks.get('material_source_valid') is True

    @staticmethod
    def _canvas_motion_pass(job):
        from src.gates.human_preview import rest_fidelity_pass
        current = StudioJobManager._human_preview_result(job)
        if current is not None:
            return not any(value is False for value in (current.get('gates') or {}).values())
        diagnostics = job.get('canvas_diagnostics') or {}
        floor = diagnostics.get('motion_floor') or {}
        return (floor.get('status') == 'pass' and floor.get('structure_checked') is True and rest_fidelity_pass(diagnostics)
                and (floor.get('independent_motion_groups') or {}).get('status') == 'pass')

    def _lock_job_version(self, job_id, expected, payload, *, batch_owner=None, measured=False):
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        if type(expected) is not int or expected != job.get("rig_build_count"):
            raise InvalidJobStateError("预览版本已经变化，请刷新后再锁定。", 409)
        if job.get('batch_lock_owner') or self.batch_manager.find_item_by_job_id(job_id, locked_only=True):
            raise InvalidJobStateError('该任务已有批次锁定，请在批量验收台操作。', 409, code='JOB_LOCKED')
        if not job.get('canvas_mode'):
            self._require_contour_backing_within_limit(job)
            self._require_signoff_gate_evidence(job)
        if job.get("canvas_mode"):
            if job["status"] not in ("canvas_preview", "ready"):
                raise InvalidJobStateError("当前没有可确认锁定的动画预览。")
            self._recheck_canvas_authorization(job, accept_human=True, measured=measured, purpose='lock')
            if type(payload.get('expected_rig_version')) is not int:
                raise InvalidJobStateError('请从当前版本提交锁定确认。', 409)
            try:
                self._require_signoff_gate_evidence(job)
                self._require_canvas_material_source(job)
                if not self._canvas_files_ready(job):
                    raise InvalidJobStateError("四项基础检查全部通过后才能确认锁定。")
                self._check_canvas_pressure(job)
            except Exception as exc:
                self._revoke_signoff_authorization(job, exc)
                raise
        elif job["status"] != "ready":
            raise InvalidJobStateError("任务未就绪，无法确认锁定。")
        if job.get("locked"):
            return self._public_view(job)
        evidence = self._human_review_attestation(job, payload)
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='microseconds')
        if job.get("canvas_mode"):
            self._record_canvas_signoff(job, evidence)
        job["locked"] = True
        job["batch_lock_owner"] = list(batch_owner) if batch_owner else None
        job["locked_at"] = now
        job["locked_revision"] = job.get("canvas_revision")
        job["locked_rig_version"] = job.get("rig_build_count")
        job["updated_at"] = now
        self._persist_job_meta(job)
        return self._public_view(job)

    def unlock_job(self, job_id: str) -> Dict[str, Any]:
        self._acquire_serial(job_id)
        try:
            with self._state_lock, self.batch_manager.transaction():
                job = self._jobs.get(job_id) or {}
                if job.get('batch_lock_owner') or self.batch_manager.find_item_by_job_id(job_id, locked_only=True):
                    raise InvalidJobStateError('该角色由批次锁定，请在批量验收台解锁。', 409, code='JOB_LOCKED')
                return self._unlock_job_version(job_id)
        finally:
            self._release_serial()

    def _unlock_job_version(self, job_id):
        job = self._jobs.get(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        job["locked"] = False
        job["batch_lock_owner"] = None
        job["locked_at"] = None
        job['locked_revision'] = None
        job['locked_rig_version'] = None
        job["updated_at"] = _now_iso()
        self._persist_job_meta(job)
        return self._public_view(job)

    @staticmethod
    def _gate_contract_for_item( job: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
        """Locate the gate contract of the exact artifact under review.

        The production copy (canvas-rN) is the byte-exact artifact the user
        signed; it is consulted first. The source production directory is a
        read-only fallback — rewrite there never mutates the signed copy, so
        a contract found only in the production directory still describes
        the same immutable spine bytes (verified via spine_sha256)."""
        if not job:
            return None, None
        candidates = []
        output = job.get('canvas_output')
        if output:
            candidates.append(Path(output) / 'gate-contract.json')
        review_source = job.get('review_source') or {}
        production_dir = review_source.get('production_dir')
        if production_dir:
            candidates.append(Path(production_dir) / 'gate-contract.json')
        for candidate in candidates:
            try:
                if candidate.is_file() and not candidate.is_symlink():
                    return json.loads(candidate.read_text(encoding='utf-8')), candidate
            except (OSError, ValueError):
                return {'error': 'unreadable'}, candidate
        return None, None

    @staticmethod
    def _rest_signoff_exception(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """H1 sign-off exception for the exact artifact under recheck/export.

        Binds the exported artifact directly: the signoff lives inside the
        exported revision (immutable canvas-rN evidence), the revision and
        rig_version binding is enforced downstream, and the hard-check digest
        — recomputed by remeasure in the same recheck — must equal what the
        user signed. Locked items only; human override must be documented
        with the machine findings visible.
        """
        if not job.get('locked'):
            return None
        signoff_path = job.get('canvas_signoff')
        if not signoff_path:
            return None
        signoff = Path(signoff_path)
        try:
            if not signoff.is_file() or signoff.is_symlink():
                return None
            evidence = json.loads(signoff.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if evidence.get('decision') != 'pass' or not evidence.get('human_override'):
            return None
        machine = evidence.get('machine_findings') or {}
        warnings = machine.get('warnings') or []
        if not ((machine.get('review_gates') or {}).get('original_rest') is False
                or any('original_rest' in str(warning) for warning in warnings)):
            return None
        try:
            from src.studio.signoff_recheck import hard_check_digest
            diagnostics = job.get('canvas_diagnostics') or {}
            if evidence.get('hard_check_sha256') != hard_check_digest(diagnostics):
                return None
        except Exception:
            return None
        return {'quote': evidence.get('user_quote') or '', 'date': evidence.get('date') or ''}

    @staticmethod
    def _signoff_exception( item: Dict[str, Any], job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """A locked item whose signed artifact is unchanged keeps the user's
        explicit sign-off as a documented exception: never green, but labelled
        instead of treated as an unsigned failure. Two binding chains, either
        is sufficient: the production-copy sha chain (legacy registration
        artifacts) or the digest/revision-anchored chain on the exact revision
        under review (batch items whose rigs legitimately bake motion tweaks).
        Returns None when neither chain proves the signed artifact."""
        if not (item.get('locked') or job.get('locked')):
            return None
        signoff_path = job.get('canvas_signoff')
        if not signoff_path:
            return None
        signoff = Path(signoff_path)
        review_source = job.get('review_source') or {}
        recorded_sha = review_source.get('spine_sha256')
        try:
            if not signoff.is_file() or signoff.is_symlink():
                return None
            evidence = json.loads(signoff.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if evidence.get('decision') != 'pass' or not evidence.get('human_override'):
            return None
        production_chain_ok = False
        digest_chain_ok = False
        rig_dir = signoff.parent / 'rig'
        try:
            build = json.loads((rig_dir / 'rig-build-report.json').read_text(encoding='utf-8'))
            spine_name = build.get('spineFile')
            spine = rig_dir / spine_name
            if spine.is_file() and not spine.is_symlink():
                current_sha = hashlib.sha256(spine.read_bytes()).hexdigest()
                # Chain 1 (legacy production copy): the spine under review is
                # byte-identical to the registration copy the user signed.
                if recorded_sha and current_sha == recorded_sha:
                    production_chain_ok = True
                # Chain 2 (digest-anchored exact revision): the signoff binds
                # this revision/rig_version, the hard-check digest recomputed
                # from live diagnostics matches, and the signoff's own
                # recorded spine hash matches the artifact bytes.
                if (evidence.get('revision') == job.get('canvas_revision')
                        and evidence.get('rig_version') == job.get('rig_build_count')):
                    try:
                        from src.studio.signoff_recheck import hard_check_digest
                        if evidence.get('hard_check_sha256') == hard_check_digest(job.get('canvas_diagnostics') or {}):
                            recorded = evidence.get('spine_sha256')
                            if isinstance(recorded, str) and recorded and recorded == current_sha:
                                digest_chain_ok = True
                    except Exception:
                        digest_chain_ok = False
        except (OSError, ValueError, TypeError):
            return None
        if not (production_chain_ok or digest_chain_ok):
            return None
        return {'quote': evidence.get('user_quote') or '', 'date': evidence.get('date') or ''}

    def _compute_item_traffic_light(self, item: Dict[str, Any], job: Optional[Dict[str, Any]]) -> Tuple[str, str]:
        from src.gates.preview_diagnostics import primary_pressure_status
        locked = item.get('locked') or (job or {}).get('locked')
        # Gate-contract precedence (merged plan): when a contract exists for
        # the artifact under review, it is the single source of truth for the
        # traffic light. Contracts that errored or lack a verdict never yield
        # green; red on a user-signed unchanged artifact is labelled as the
        # documented sign-off exception instead of an unsigned failure.
        diag_gate = ((job or {}).get('canvas_diagnostics') or {}).get('gate_contract') or {}
        if isinstance(diag_gate, dict) and diag_gate.get('error'):
            return 'yellow', '门禁契约评估出错（{}），不给绿灯'.format(diag_gate['error'])
        contract, contract_path = StudioJobManager._gate_contract_for_item(job)
        if contract is not None:
            traffic = contract.get('traffic_light')
            hard_failures = contract.get('hard_failures') or []
            warns = contract.get('warn') or []
            if contract.get('error') or not traffic:
                return 'yellow', '门禁契约未测或出错（{}），不给绿灯'.format(
                    contract.get('error') or '缺 traffic_light')
            if traffic == 'red':
                if job:
                    # Two binding chains for the documented sign-off exception:
                    # the production-copy sha chain (unchanged legacy), or the
                    # job artifact chain (rest exception: digest-anchored
                    # signoff on the exact revision under review) — the batch
                    # items bake motion tweaks after registration, so their
                    # exported rig legitimately differs from the production
                    # registration copy while remaining exactly what the user
                    # signed (digest binding). Either chain must prove the
                    # artifact the user signed is the one under review.
                    exception = (StudioJobManager._signoff_exception(item, job)
                                 or StudioJobManager._rest_signoff_exception(job))
                    if exception is not None:
                        return 'red', '已签收例外：{}（用户 {} 签收；缺项：{}）'.format(
                            exception['quote'] or '按当前机器警告锁定',
                            (exception['date'] or '')[:10] or '此前',
                            '、'.join(hard_failures) or '见门禁契约')
                return 'red', '门禁硬门未过：' + ('、'.join(hard_failures) or '见门禁契约')
            if traffic == 'yellow':
                first = warns[0].get('detail') if warns and isinstance(warns[0], dict) else ''
                return 'yellow', first or '门禁黄灯（详见契约）'
            return 'green', '门禁全绿'

        if not locked and item.get('motion_floor_required') and job:
            current = StudioJobManager._human_preview_result(job)
            rejected = job.get('human_preview_failure')
            if rejected:
                return 'red', rejected['reason']
            if item.get('status') == 'needs_fix' and current is not None:
                return 'yellow', f"待修改：{item.get('fix_note') or ''}"
            if current is not None and job.get('canvas_mode'):
                if StudioJobManager._canvas_checks_allow_review(job):
                    return 'green', current['label']
                warnings = (job.get('canvas_diagnostics') or {}).get('cleanup', {}).get('warnings', [])
                residue_parts = sorted({warning['layer'] for warning in warnings
                                        if warning.get('code') == 'visible_layer_residue' and warning.get('layer')})
                if residue_parts:
                    return 'red', '可见残留待调整：' + '、'.join(residue_parts)
                return 'red', '静帧或独立运动未通过，或预览证据不完整'
        if item.get("status") == "failed" or (job and job.get("status") == "failed"):
            return "red", item.get("error") or "处理失败"
        motion_floor = ((job or {}).get("canvas_diagnostics") or {}).get("motion_floor") or {}
        enforce_motion = bool(item.get('motion_floor_required') or (motion_floor and not locked))
        if enforce_motion and motion_floor.get("status") == "fail":
            return "yellow", "官网幅度基准未达标（motion_floor 黄灯）：请查看静帧、独立运动组和动作幅度证据"
        if item.get("status") == "needs_fix":
            return "yellow", f"待修改：{item.get('fix_note') or ''}"
        if job is None or job.get("status") in ("running", "awaiting_analysis", "awaiting_rig_confirmation"):
            return "pending", "等待分层预览"
        if job.get("canvas_mode"):
            checks = job.get("canvas_checks") or {}
            diag = job.get("canvas_diagnostics") or {}
            stress = diag.get("exposure_stress") or {}
            pressure = primary_pressure_status(stress)
            ghost = primary_pressure_status(diag.get('dynamic_silhouette_ghost'), optional=True)
            warnings = diag.get("cleanup_warnings") or []
            fatal = [w for w in warnings if w.get("code") in ("canvas_original_rgb_drift", "duplicate_layer_silhouette")]
            unapproved_override = [w for w in warnings if w.get("code") == "unapproved_per_character_override"]
            severe = [w for w in warnings if w.get("code") in ("local_layer_pixel_bleed", "separated_soft_islands")]
            cleanup_rep = diag.get("cleanup") or {}
            source_flags = StudioJobManager._canvas_source_check(job)
            if any(flag is False for flag in source_flags):
                return "red", "分层来源或原图、贴图摘要不符"
            rec_px = int(cleanup_rep.get("recovered_pixel_count") or 0)
            rec_cnt = int(cleanup_rep.get("recovered_region_count") or 0)
            if not all(checks.values()) or pressure == 'fail' or ghost == 'fail':
                return "red", "基础或压力体检未通过"
            if unapproved_override:
                return "red", "存在未经用户审核批准的单张特调，禁止擅自亮绿（须先征得用户同意并写入 approved_by_user=true 与 approval_note）"
            if fatal:
                return "red", "拆层与原图严重失真或存在重影层，禁止采用"
            if rec_px > 12_000 or rec_cnt > 12:
                return "red", f"漏认补缺过多（{rec_cnt}块/{rec_px}px），存在碎渣错粘风险"
            if severe or pressure != 'pass':
                return "yellow", "存在串层/软层或边缘告警"
            if any(flag is not True for flag in source_flags):
                return "yellow", "历史预览缺少分层来源校验，未按本轮规则认证"
            if enforce_motion and not StudioJobManager._canvas_motion_pass(job):
                return "yellow", "本版缺少动作底线体检，请重新生成预览。"
            return "green", "自动检查通过，待用户审核" if not item.get("locked") else "体检全绿（0露底）"
        if enforce_motion and motion_floor.get('status') != 'pass':
            return 'yellow', '本版缺少动作底线体检，请重新生成预览。'
        if job.get("status") == "ready":
            return "green", "就绪"
        return "yellow", str(job.get("status"))

    def list_batches(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "batches": self.batch_manager.list_batches(),
            "export_catalog": export_catalog_metadata(),
        }

    def create_or_rescan_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        source_dir = payload.get("source_dir")
        if not source_dir or not str(source_dir).strip():
            raise ValueError("请提供本地文件夹路径 source_dir。")
        batch = self.batch_manager.create_or_rescan_batch(
            str(source_dir),
            name=payload.get("name"),
            batch_id=payload.get("batch_id"),
            export_profile=payload.get("export_profile"),
        )
        return self.get_batch_view(batch["batch_id"])

    def get_batch_view(self, batch_id: str) -> Dict[str, Any]:
        from src.gates.motion_floor import requires_motion_floor
        batch = self.batch_manager.reload_batch(batch_id)
        enriched_items: List[Dict[str, Any]] = []
        counts = {
            "total": 0, "pending": 0, "matted": 0, "prepared": 0,
            "preview_ready": 0, "needs_fix": 0, "approved_locked": 0,
            "exported": 0, "failed": 0, "locked": 0,
            "green": 0, "yellow": 0, "red": 0,
        }
        for item in batch.get("items") or []:
            jid = item.get("job_id")
            with self._state_lock:
                job = self._jobs.get(jid) if jid else None
            if job is None and jid and (self.work_dir / jid / "job-status.json").is_file():
                self._restore_persisted_jobs()
                with self._state_lock:
                    job = self._jobs.get(jid)
            pub_job = self._public_view(job) if job else None
            motion_required = requires_motion_floor(batch_id, item.get('character')) or (pub_job or {}).get('motion_floor_required', False)
            light, summary_text = self._compute_item_traffic_light(dict(item, motion_floor_required=motion_required), job)

            thumb_url = None
            if job and job.get("matted_url"):
                thumb_url = job["matted_url"]
            elif item.get("matted_path"):
                mp = Path(item["matted_path"]).resolve()
                try:
                    rel = mp.relative_to(self.work_dir / "batches" / batch_id)
                    thumb_url = f"/batches/{batch_id}/{rel.as_posix()}"
                except ValueError:
                    pass

            enriched = copy.deepcopy(item)
            enriched["traffic_light"] = light
            enriched["traffic_summary"] = summary_text
            enriched["thumb_url"] = thumb_url
            enriched["job_status"] = pub_job["status"] if pub_job else None
            enriched["canvas_checks"] = pub_job.get("canvas_checks") if pub_job else None
            enriched['human_preview'] = pub_job.get('human_preview') if pub_job else None
            display_diagnostics = (pub_job.get('canvas_diagnostics') or {}) if pub_job else {}
            enriched['canvas_diagnostics'] = {
                'review_policy': display_diagnostics.get('review_policy'),
                'review_warnings': list(display_diagnostics.get('review_warnings') or []),
            }
            enriched["exposure_stress"] = ((pub_job.get("canvas_diagnostics") or {}).get("exposure_stress") if pub_job else None)
            enriched['dynamic_silhouette_ghost'] = ((pub_job.get('canvas_diagnostics') or {}).get('dynamic_silhouette_ghost') if pub_job else None)
            enriched['reference_comparison_url'] = pub_job.get('reference_comparison_url') if pub_job else None
            enriched["motion_floor"] = ((pub_job.get("canvas_diagnostics") or {}).get("motion_floor") if pub_job else None)
            enriched["motion_floor_required"] = motion_required
            enriched["canvas_revision"] = pub_job.get("canvas_revision") if pub_job else None
            enriched["rig_build_count"] = pub_job.get("rig_build_count") if pub_job else None
            enriched["source_size"] = ((pub_job.get("preprocess") or {}).get("new_size") if pub_job else None)
            enriched["recheck_done"] = (pub_job or {}).get("recheck_done")
            enriched["hard_red"] = (pub_job or {}).get("hard_red") is True
            enriched["tweak_state"] = copy.deepcopy((pub_job or {}).get("tweak_state"))
            enriched["signoff_state"] = copy.deepcopy((pub_job or {}).get("signoff_state"))
            enriched_items.append(enriched)

            counts["total"] += 1
            st = str(item.get("status") or "pending")
            if st in counts:
                counts[st] += 1
            if item.get("locked"):
                counts["locked"] += 1
            if light in ("green", "yellow", "red"):
                counts[light] += 1

        overview_url = None
        if batch.get("matte_overview_path") and Path(batch["matte_overview_path"]).is_file():
            overview_url = f"/batches/{batch_id}/matte-overview.jpg"

        with self._batch_export_lock:
            exp_progress = copy.deepcopy(self._batch_export_states.get(batch_id))
        adjustments = self._single_adjustments(batch_id, batch['items'])

        return {
            "ok": True,
            "batch_id": batch["batch_id"],
            "name": batch.get("name"),
            "source_dir": batch.get("source_dir"),
            "created_at": batch.get("created_at"),
            "updated_at": batch.get("updated_at"),
            "export_profile": batch.get("export_profile"),
            "export_catalog": export_catalog_metadata(),
            "matte_overview_url": overview_url,
            "last_batch_export": batch.get("last_batch_export"),
            "export_progress": exp_progress,
            "counts": counts,
            "single_adjustment": self._adjustment_summary(batch_id, adjustments, counts['total']),
            "items": enriched_items,
            "batch_url": f"/?batch={batch['batch_id']}",
        }

    def update_batch_profile(self, batch_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.batch_manager.update_profile(batch_id, payload)
        return self.get_batch_view(batch_id)

    def lock_batch_item(self, batch_id: str, item_id: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = payload or {}
        self.batch_manager.reload_batch(batch_id)
        item = self.batch_manager.get_item(batch_id, item_id)
        jid = item.get("job_id")
        if not jid:
            raise InvalidJobStateError("该角色尚未生成预览，无法确认锁定。")
        expected_job = payload.get('expected_job_id')
        expected_version = payload.get('expected_rig_version')
        if expected_job != jid or type(expected_version) is not int:
            raise InvalidJobStateError('该角色已换用其他预览任务，请重新观看后再锁定。', 409)
        with self._state_lock:
            preview = self._jobs.get(jid)
            if preview is not None and self._tweak_busy(preview):
                raise InvalidJobStateError('新预览还在后台生成中，等生成完成后再验收。', 409)
        self._acquire_serial(jid, wait=True)
        try:
            preview = self._jobs.get(jid)
            if payload.get('human_override') is True:
                with self._state_lock, self.batch_manager.transaction():
                    current = self.batch_manager.get_item(batch_id, item['item_id'])
                    if current.get('job_id') != jid:
                        raise InvalidJobStateError('该角色已换用其他预览任务，请重新观看后再锁定。', 409)
                    self._commit_human_override(jid, payload, batch_id=batch_id, item_id=item['item_id'])
                return self.get_batch_view(batch_id)
            if preview is not None and preview.get('canvas_mode'):
                self._remeasure_for_authorization(jid, expected_version, purpose='lock')
            with self._state_lock, self.batch_manager.transaction():
                current = self.batch_manager.get_item(batch_id, item['item_id'])
                if current.get('job_id') != jid:
                    raise InvalidJobStateError('该角色已换用其他预览任务，请重新观看后再锁定。', 409)
                job = self._jobs.get(jid)
                if job is None:
                    raise JobNotFoundError(jid)
                if expected_version != job.get('rig_build_count'):
                    raise InvalidJobStateError('预览版本已经变化，请刷新后再锁定。', 409)
                if current.get('locked'):
                    self._require_batch_lock_owner(batch_id, current, job)
                else:
                    if job.get('locked'):
                        raise InvalidJobStateError('该任务已单独锁定，请先解除该锁，再从批次审核锁定。', 409, code='JOB_LOCKED')
                    job_view = self._lock_job_version(jid, expected_version, payload, batch_owner=(batch_id, item['item_id']),
                                                     measured=bool(job.get('canvas_mode')))
                    self.batch_manager.lock_item(
                        batch_id, item['item_id'], revision=job_view.get('locked_revision'),
                        rig_version=job_view.get('locked_rig_version'), locked_at=job_view.get('locked_at'),
                    )
        finally:
            self._release_serial()
        return self.get_batch_view(batch_id)

    def unlock_batch_item(self, batch_id: str, item_id: str) -> Dict[str, Any]:
        item = self.batch_manager.get_item(batch_id, item_id)
        jid = item.get("job_id")
        self._acquire_serial(jid or item_id)
        try:
            with self._state_lock, self.batch_manager.transaction():
                current = self.batch_manager.get_item(batch_id, item['item_id'])
                fields = ('job_id', 'locked_at', 'locked_revision', 'locked_rig_version')
                if any(current.get(key) != item.get(key) for key in fields):
                    raise InvalidJobStateError('批次锁定记录已变化，请刷新后再解锁。', 409)
                self._require_batch_lock_owner(batch_id, current, self._jobs.get(jid))
                other_lock = self.batch_manager.find_item_by_job_id(
                    jid, locked_only=True, exclude_item=(batch_id, item['item_id']))
                if not other_lock:
                    self._unlock_job_version(jid)
                self.batch_manager.unlock_item(batch_id, item['item_id'])
        finally:
            self._release_serial()
        return self.get_batch_view(batch_id)

    def reject_batch_item(self, batch_id: str, item_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        note = str((payload or {}).get("fix_note") or (payload or {}).get("note") or "").strip()
        if note:
            from src.pipeline.canvas_layer_rig import PART_CLASSES
            item = self.batch_manager.get_item(batch_id, item_id)
            job = self._jobs.get(item.get('job_id')) or {}
            feedback = job.get('part_class_feedback', {})
            corrections = []
            for module, change in feedback.items():
                if change['rig_version'] != job.get('rig_build_count') or change['original'] == change['corrected']:
                    continue
                row = next((row for row in job.get('canvas_layers', []) if row['module'] == module), None)
                if row:
                    corrections.append(f"{row['label']}：{PART_CLASSES[change['original']]} → {PART_CLASSES[change['corrected']]}")
            if corrections:
                note += '\n分类修正：' + '；'.join(corrections)
        self.batch_manager.reject_item(batch_id, item_id, note)
        return self.get_batch_view(batch_id)

    def get_batch_fix_list(self, batch_id: str) -> Dict[str, Any]:
        batch = self.batch_manager.reload_batch(batch_id)
        items = self._single_adjustments(batch_id, batch['items'])
        return {'ok': True, 'batch_id': batch_id, 'items': items,
                **self._adjustment_summary(batch_id, items, len(batch['items']))}

    @staticmethod
    def _adjustment_summary(batch_id, items, total):
        from src.gates.motion_floor import motion_floor_batch_id

        hard_failures = sum(row.get('hard_gate_failed') is True for row in items)
        general_failures = sum(row.get('general_rig_adjustment') is True for row in items)
        limit = 11 if batch_id == motion_floor_batch_id() else None
        if general_failures and limit is not None:
            return {"count": len(items), "hard_gate_failure_count": general_failures,
                    "hard_gate_failure_limit": 22 // 3, "halt_standard_pass": general_failures * 3 > 22}
        return {"count": len(items),
                "hard_gate_failure_count": hard_failures,
                "hard_gate_failure_limit": limit,
                "halt_standard_pass": hard_failures > limit if limit is not None else len(items) * 2 > total}

    def _single_adjustments(self, batch_id, batch_items):
        from src.gates.motion_floor import requires_motion_floor
        items = []
        for item in batch_items:
            if item.get('locked'):
                continue
            job = self._jobs.get(item.get('job_id')) or {}
            diag = job.get('canvas_diagnostics') or {}
            required = requires_motion_floor(batch_id, item.get('character'))
            light, reason = self._compute_item_traffic_light(dict(item, motion_floor_required=required), job)
            rejected = job.get('human_preview_failure') if required else None
            current = self._human_preview_result(job) if required else None
            failed_hard_gate = bool(rejected or (current is not None and any(
                value is False for value in (current.get('gates') or {}).values())))
            attempted = not required and diag.get('contact_sync') is not None
            if (item['status'] == 'needs_fix' or (required and job.get('status') == 'failed')
                    or failed_hard_gate or (attempted and light in ('red', 'yellow'))):
                row = dict(item, fix_reason=reason, hard_gate_failed=failed_hard_gate)
                if item['status'] == 'needs_fix' and job.get('general_rig_attempts'):
                    row['general_rig_adjustment'] = True
                if rejected:
                    row['problem_image_url'] = rejected.get('problem_image_url')
                elif job.get('canvas_output'):
                    row['problem_image_url'] = self._job_url(job['job_id'], Path(job['canvas_output']).name + '/seam-worst-crops.jpg')
                elif job.get('matted_url'):
                    row['problem_image_url'] = job['matted_url']
                items.append(row)
        return items

    def _export_locked_batch_item(self, batch_id, item, profile, out_root, max_frames):
        jid = item.get('job_id')
        if not jid:
            raise InvalidJobStateError('没有可导出的锁定预览。', 409)
        self._acquire_serial(jid, wait=True)
        try:
            with self._state_lock:
                preview = self._jobs.get(jid)
                if preview is not None:
                    self._require_current_export_job(preview, contour=False)
            override = preview is not None and self._human_override_evidence(preview) is not None
            if preview is not None and preview.get('canvas_mode') and not override:
                self._remeasure_for_authorization(jid, preview.get('rig_build_count'), purpose='export')
            with self._state_lock, self.batch_manager.transaction():
                current = self.batch_manager.get_item(batch_id, item['item_id'])
                job = self._jobs.get(jid)
                fields = ('item_id', 'character', 'display_name', 'job_id', 'locked_at', 'locked_revision', 'locked_rig_version')
                if any(current.get(key) != item.get(key) for key in fields):
                    raise InvalidJobStateError('批量导出排队后锁定项已变化，请重新审核。', 409)
                if job is None:
                    raise JobNotFoundError(jid)
                self._require_current_export_job(job, contour=False)
                if job.get('canvas_mode') and self._human_override_evidence(job) is None:
                    self._recheck_canvas_authorization(job, measured=True, purpose='export')
                if self._human_override_evidence(job) is None:
                    self._require_current_export_job(job)
                else:
                    self._require_override_files(job)
                legacy = self._require_batch_lock_owner(batch_id, current, job)
                if job.get('canvas_mode'):
                    signoff = self._canvas_signoff_path(job, legacy=legacy)
                    rig_dir = signoff.parent/'rig'
                else:
                    rig_dir = Path(job['job_dir'])/'rig'
                    signoff = None
                def before_publish():
                    self._require_current_export_job(job, contour=self._human_override_evidence(job) is None)
                    if self.batch_manager.get_item(batch_id, item['item_id']) != current:
                        raise InvalidJobStateError('导出期间批次条目已变化，请重新发起。', 409)

                char_name = str(current.get('character') or current['item_id'])
                if Path(char_name).name != char_name or char_name in ('.', '..'):
                    raise InvalidJobStateError('无效的批量导出角色目录。')
                destination = out_root/char_name
                with self._staged_export(destination, before_publish) as staging:
                    result = export_job_with_profile(rig_dir, staging, profile, character=char_name,
                        label=str(current.get('display_name') or char_name), user_signoff_path=signoff,
                        max_frames=max_frames, require_approved=True)
                    result['output_dir'] = str(destination)
                    for file in result['files']:
                        file['path'] = str(destination/Path(file['path']).relative_to(staging))
                    if result.get('torchlight_web'):
                        media = result['torchlight_web']['media_json']
                        result['torchlight_web']['media_json'] = str(destination/Path(media).relative_to(staging))
                self.batch_manager.update_item(batch_id, item['item_id'], {'status':'exported', 'last_export':result},
                                               allow_locked=True)
                return result
        finally:
            self._release_serial()

    def _run_batch_export_worker(
        self,
        batch_id: str,
        targets: List[Dict[str, Any]],
        profile: Dict[str, Any],
        out_root: Path,
        max_frames: Optional[int],
    ) -> Dict[str, Any]:
        out_root.mkdir(parents=True, exist_ok=True)
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        total = len(targets)

        for idx, item in enumerate(targets):
            char_name = str(item.get("character") or item["item_id"])
            with self._batch_export_lock:
                self._batch_export_states[batch_id] = {
                    "running": True,
                    "completed": idx,
                    "total": total,
                    "current_character": char_name,
                    "errors": list(errors),
                    "started_at": self._batch_export_states.get(batch_id, {}).get("started_at") or _now_iso(),
                }
            jid = item.get("job_id")
            try:
                res = self._export_locked_batch_item(batch_id, item, profile, out_root, max_frames)
                results.append({"item_id": item["item_id"], "job_id": jid, **res})
            except Exception as exc:
                errors.append({"item_id": item["item_id"], "character": char_name, "error": str(exc)})

        manifest = {
            "version": 1,
            "batch_id": batch_id,
            "exported_at": _now_iso(),
            "output_dir": str(out_root),
            "profile": profile,
            "exported_count": len(results),
            "error_count": len(errors),
            "items": results,
            "errors": errors,
        }
        manifest_path = out_root / "batch-export-manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {
            "exported_at": manifest["exported_at"],
            "output_dir": str(out_root),
            "manifest_path": str(manifest_path),
            "profile": profile,
            "exported_count": len(results),
            "error_count": len(errors),
            "errors": errors,
        }
        self.batch_manager.record_batch_export(batch_id, summary)
        with self._batch_export_lock:
            self._batch_export_states[batch_id] = {
                "running": False,
                "completed": total,
                "total": total,
                "current_character": None,
                "errors": errors,
                "finished_at": manifest["exported_at"],
                "output_dir": str(out_root),
                "manifest_path": str(manifest_path),
            }
        return manifest

    def export_batch(self, batch_id: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = payload or {}
        if payload.get("export_profile"):
            self.batch_manager.update_profile(batch_id, payload["export_profile"])
        batch = self.batch_manager.get_batch(batch_id)
        profile = normalize_export_profile(batch.get("export_profile"))
        out_dir_raw = payload.get("output_dir") or profile.get("output_dir")
        out_root = Path(out_dir_raw).expanduser().resolve() if out_dir_raw else (self.work_dir / "batches" / batch_id / "exports")

        wanted_ids = set(payload.get("item_ids") or [])
        targets = [
            it for it in batch.get("items") or []
            if it.get("locked") and (not wanted_ids or it["item_id"] in wanted_ids)
        ]
        if not targets:
            raise InvalidJobStateError("当前没有已确认锁定的角色可导出；请先过目并锁定至少 1 个角色。")

        with self._batch_export_lock:
            cur = self._batch_export_states.get(batch_id)
            if cur and cur.get("running"):
                raise StudioBusyError(batch_id)
            self._batch_export_states[batch_id] = {
                "running": True,
                "completed": 0,
                "total": len(targets),
                "current_character": targets[0].get("character"),
                "errors": [],
                "started_at": _now_iso(),
            }

        max_frames = int(payload["max_frames"]) if payload.get("max_frames") is not None else None
        async_mode = bool(payload.get("async", False))
        if async_mode:
            t = threading.Thread(
                target=self._run_batch_export_worker,
                args=(batch_id, targets, profile, out_root, max_frames),
                daemon=True,
            )
            t.start()
            return {
                "ok": True,
                "batch_id": batch_id,
                "started": True,
                "total": len(targets),
                "output_dir": str(out_root),
                "profile": profile,
            }

        manifest = self._run_batch_export_worker(batch_id, targets, profile, out_root, max_frames)
        return {"ok": True, "started": False, **manifest}


def _standalone_html_download(job_id: str, html_path: Optional[str], job_url) -> Optional[Dict[str, str]]:
    if not html_path:
        return None
    path = Path(html_path)
    if not path.is_file():
        return None
    return {
        "label": "自包含单文件 HTML 预览",
        "filename": path.name,
        "url": job_url(job_id, "exports/" + path.name),
    }


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Optional[Path]:

    clean = urllib.parse.unquote(rel_path)
    if "\x00" in clean:
        return None
    clean = clean.replace("\\", "/").lstrip("/")
    try:
        base_resolved = base_dir.resolve()
        target = (base_resolved / clean).resolve()
        target.relative_to(base_resolved)
    except (ValueError, OSError):
        return None
    return target




def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    work_dir: Optional[Union[str, Path]] = None,
    *,
    manager: Optional[StudioJobManager] = None,
    vision_connection_path: Optional[Union[str, Path]] = None,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` for Portrait Spine Studio."""
    wdir = Path(work_dir).resolve() if work_dir else (REPO_ROOT / ".studio-work")
    job_manager = manager or StudioJobManager(wdir, vision_connection_path=vision_connection_path)

    class StudioRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server output concise unless debugging
            pass

        def _send_json(self, status: int, data: Dict[str, Any]) -> None:
            raw = (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            connection = getattr(job_manager.vision_provider, "connection_path", None)
            if (connection is not None and path.resolve() == Path(connection).resolve()) or "vision-bridge" in path.parts:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "errorCode": "FORBIDDEN", "message": "内部连接配置不通过网页提供。"})
                return
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "errorCode": "NOT_FOUND", "message": "文件不存在"})
                return
            mime, _ = mimetypes.guess_type(str(path))
            if path.suffix.lower() in (".js", ".mjs"):
                mime = "application/javascript; charset=utf-8"
            elif path.suffix.lower() == ".html":
                mime = "text/html; charset=utf-8"
            elif path.suffix.lower() == ".json":
                mime = "application/json; charset=utf-8"
            elif not mime:
                mime = "application/octet-stream"

            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if path.suffix.lower() == ".zip":
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"请求体 JSON 格式错误：{exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("请求体必须是 JSON 对象")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, job_manager.health())
                return

            if path == "/api/batches":
                self._send_json(HTTPStatus.OK, job_manager.list_batches())
                return

            if path.startswith("/api/batches/"):
                parts = [p for p in path.split("/") if p]
                try:
                    if len(parts) == 3:
                        self._send_json(HTTPStatus.OK, job_manager.get_batch_view(parts[2]))
                        return
                    if len(parts) == 4 and parts[3] == "fix-list":
                        self._send_json(HTTPStatus.OK, job_manager.get_batch_fix_list(parts[2]))
                        return
                except BatchNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "errorCode": "BATCH_NOT_FOUND", "message": str(exc)})
                    return

            if path.startswith("/api/jobs/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 3 and parts[0] == "api" and parts[1] == "jobs":
                    try:
                        self._send_json(HTTPStatus.OK, job_manager.get_job(parts[2]))
                    except JobNotFoundError:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"ok": False, "errorCode": "JOB_NOT_FOUND", "message": f"未找到任务 {parts[2]}"},
                        )
                    return
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs" and parts[3] == "rig-spec":
                    try:
                        self._send_json(HTTPStatus.OK, job_manager.get_rig_spec(parts[2]))
                    except JobNotFoundError:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"ok": False, "errorCode": "JOB_NOT_FOUND", "message": f"未找到任务 {parts[2]}"},
                        )
                    return

            if path == "/" or path == "/index.html":
                self._send_file(WEB_DIR / "index.html")
                return

            if path.startswith("/player/"):
                rel = path[len("/player/") :]
                target = _safe_resolve_under(PLAYER_DIR, rel)
                if target is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "errorCode": "FORBIDDEN", "message": "非法路径"})
                    return
                self._send_file(target)
                return

            if path.startswith("/batches/"):
                rel = path[len("/batches/") :]
                target = _safe_resolve_under(job_manager.work_dir / "batches", rel)
                if target is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "errorCode": "FORBIDDEN", "message": "非法路径"})
                    return
                self._send_file(target)
                return

            if path.startswith("/jobs/"):
                rel = path[len("/jobs/") :]
                target = _safe_resolve_under(job_manager.work_dir, rel)
                if target is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "errorCode": "FORBIDDEN", "message": "非法路径"})
                    return
                if not job_manager.export_download_allowed(rel):
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "errorCode": "EXPORT_REVOKED", "message": "这份导出已经失效。"})
                    return
                self._send_file(target)
                return

            target = _safe_resolve_under(WEB_DIR, path.lstrip("/"))
            if target is not None and target.is_file():
                self._send_file(target)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "errorCode": "NOT_FOUND", "message": f"未知路径：{path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/jobs":
                    res = job_manager.create_job(body)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/batches":
                    self._send_json(HTTPStatus.OK, job_manager.create_or_rescan_batch(body))
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "jobs":
                    job_id, action = parts[2], parts[3]
                    if action == "apply-canvas-layers":
                        self._send_json(HTTPStatus.OK, job_manager.apply_canvas_layers_job(job_id, body)); return
                    if action == "layer-tweaks":
                        self._send_json(HTTPStatus.OK, job_manager.layer_tweaks_job(job_id, body)); return
                    if action == "part-classification":
                        self._send_json(HTTPStatus.OK, job_manager.classify_canvas_part(job_id, body)); return
                    if action == "general-rig-selfcheck":
                        self._send_json(HTTPStatus.OK, job_manager.general_rig_selfcheck_job(job_id, body)); return
                    if action == 'reference-comparison':
                        self._send_json(HTTPStatus.OK, job_manager.reference_comparison_job(job_id, body)); return
                    if action == "user-signoff":
                        self._send_json(HTTPStatus.OK, job_manager.canvas_signoff_job(job_id, body)); return
                    if action == "apply-analysis":
                        self._send_json(HTTPStatus.OK, job_manager.apply_analysis_job(job_id, body))
                        return
                    if action == "refine-mask":
                        res = job_manager.refine_mask_job(job_id, body)
                        status = HTTPStatus.OK if res.get("ok") else HTTPStatus.UNPROCESSABLE_ENTITY
                        self._send_json(status, res)
                        return
                    if action in ("continue", "confirm-rig"):
                        self._send_json(HTTPStatus.OK, job_manager.continue_job(job_id, body))
                        return
                    if action == "rebind":
                        self._send_json(HTTPStatus.OK, job_manager.rebind_job(job_id, body))
                        return
                    if action == "retry":
                        self._send_json(HTTPStatus.OK, job_manager.retry_job(job_id, body))
                        return
                    if action == "discard":
                        self._send_json(HTTPStatus.OK, job_manager.discard_job(job_id))
                        return
                    if action == "adjust":
                        self._send_json(HTTPStatus.OK, job_manager.adjust_job(job_id, body))
                        return
                    if action == "review":
                        self._send_json(HTTPStatus.OK, job_manager.review_job(job_id, body))
                        return
                    if action == "export":
                        self._send_json(HTTPStatus.OK, job_manager.export_job(job_id, body))
                        return
                    if action == "lock":
                        self._send_json(HTTPStatus.OK, job_manager.lock_job(job_id, body))
                        return
                    if action == "unlock":
                        self._send_json(HTTPStatus.OK, job_manager.unlock_job(job_id))
                        return

                if len(parts) == 4 and parts[0] == "api" and parts[1] == "batches":
                    batch_id, action = parts[2], parts[3]
                    if action == "profile":
                        self._send_json(HTTPStatus.OK, job_manager.update_batch_profile(batch_id, body)); return
                    if action == "export":
                        self._send_json(HTTPStatus.OK, job_manager.export_batch(batch_id, body)); return

                if len(parts) == 6 and parts[0] == "api" and parts[1] == "batches" and parts[3] == "items":
                    batch_id, item_id, action = parts[2], parts[4], parts[5]
                    if action == "lock":
                        self._send_json(HTTPStatus.OK, job_manager.lock_batch_item(batch_id, item_id, body)); return
                    if action == "unlock":
                        self._send_json(HTTPStatus.OK, job_manager.unlock_batch_item(batch_id, item_id)); return
                    if action == "reject":
                        self._send_json(HTTPStatus.OK, job_manager.reject_batch_item(batch_id, item_id, body)); return

                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "errorCode": "NOT_FOUND", "message": f"未知接口：{path}"},
                )
            except StudioBusyError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {
                        "ok": False,
                        "errorCode": "STUDIO_BUSY",
                        "message": str(exc),
                        "active_job_id": exc.active_job_id,
                    },
                )
            except (JobNotFoundError, BatchNotFoundError, BatchItemNotFoundError) as exc:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "errorCode": "NOT_FOUND" if isinstance(exc, (BatchNotFoundError, BatchItemNotFoundError)) else "JOB_NOT_FOUND", "message": str(exc)},
                )
            except BatchItemLockedError as exc:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"ok": False, "errorCode": "JOB_LOCKED", "message": str(exc)},
                )
            except InvalidJobStateError as exc:
                status = HTTPStatus.CONFLICT if getattr(exc, "http_status", 400) == 409 else HTTPStatus.BAD_REQUEST
                err_code = getattr(exc, "code", None) or ("INVALID_STATE" if status == 409 else "INVALID_REQUEST")
                body = {"ok": False, "errorCode": err_code, "message": str(exc)}
                if getattr(exc, "failures", None):
                    body["failures"] = exc.failures
                self._send_json(status, body)
            except ValueError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "errorCode": getattr(exc, "code", None) or "INVALID_REQUEST", "message": str(exc)},
                )
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "errorCode": "INTERNAL_ERROR", "message": str(exc)},
                )

    server = ThreadingHTTPServer((host, port), StudioRequestHandler)
    server.daemon_threads = True
    server.job_manager = job_manager  # type: ignore[attr-defined]
    return server


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Portrait Spine Studio 本地离线工具服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--work-dir", default=str(REPO_ROOT / ".studio-work"), help="任务工作目录")
    args = parser.parse_args(argv)

    server = create_studio_server(host=args.host, port=args.port, work_dir=args.work_dir)
    actual_port = server.server_address[1]
    print(f"Portrait Spine Studio 已启动：http://{args.host}:{actual_port}/", flush=True)
    print(f"任务工作目录：{Path(args.work_dir).resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭 Portrait Spine Studio...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
