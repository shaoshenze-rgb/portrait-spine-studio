"""Register an existing production directory as a Studio review job without rewriting it."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path
from typing import Optional

_COPY_DIRS = ('rig', 'rig-spec', 'prepared', 'keyframes', 'contour-backing', 'calibration')
_COPY_FILES = (
    'preview-diagnostics.json', 'motion-plan.json', 'plan.json', 'plan-calibrated.json',
    'all-layers-sheet.jpg', 'seam-worst-crops.jpg', 'stress-150-frame.jpg',
    'contact-sheet-keyframes.jpg', 'produce-state.json',
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_escaped_links(source: Path) -> None:
    root = source.resolve()
    if source.is_symlink():
        raise ValueError('当前版本目录不能是符号链接。')
    for path in [source, *source.rglob('*')]:
        if path.is_symlink():
            raise ValueError('当前版本包含符号链接：' + path.relative_to(source).as_posix())
        if path.is_file():
            try:
                path.resolve().relative_to(root)
            except ValueError as exc:
                raise ValueError('文件越出当前版本目录：' + path.relative_to(source).as_posix()) from exc


def _copy_production(source: Path, destination: Path, character: str) -> None:
    _reject_escaped_links(source)
    destination.mkdir(parents=True)
    for name in _COPY_DIRS:
        folder = source / name
        if folder.is_dir():
            shutil.copytree(folder, destination / name, symlinks=False)
    for name in _COPY_FILES:
        file = source / name
        if file.is_file() and not file.is_symlink():
            shutil.copy2(file, destination / name)
    html = source / f'{character}-standalone-preview.html'
    if not html.is_file() or html.is_symlink():
        raise ValueError('当前版本缺少可打开的独立预览页。')
    shutil.copy2(html, destination / html.name)


def register_review_production(manager, production_dir, *, character: Optional[str] = None) -> dict:
    """Copy the current review output into a new canvas job. The source directory is not modified."""
    from src.studio.server import _canvas_workbench_files, _initial_stages, _now_iso

    source = Path(production_dir)
    if source.is_symlink() or not source.is_dir():
        raise ValueError('找不到要登记的当前版本目录。')
    _reject_escaped_links(source)
    source = source.resolve()
    spec_path = source / 'rig-spec' / 'rig-spec.json'
    parts_path = source / 'prepared' / 'parts' / 'parts.json'
    if not parts_path.is_file():
        parts_path = source / 'parts' / 'parts.json'
    if not spec_path.is_file() or not parts_path.is_file():
        raise ValueError('当前版本缺少骨骼规格或分层清单，不能登记为审核页。')
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    material = json.loads(parts_path.read_text(encoding='utf-8'))
    character = character or spec.get('character') or 'portrait'
    if not isinstance(character, str) or Path(character).name != character or character in ('.', '..'):
        raise ValueError('角色名必须是单个文件名。')
    spine = source / 'rig' / f'{character}.spine.json'
    if not spine.is_file() or spine.is_symlink():
        raise ValueError('当前版本缺少骨骼文件。')
    source_spine_sha = _sha256(spine)
    diagnostics_path = source / 'preview-diagnostics.json'
    diagnostics = json.loads(diagnostics_path.read_text(encoding='utf-8')) if diagnostics_path.is_file() else {}

    job_id = uuid.uuid4().hex[:12]
    job_dir = manager.work_dir / job_id
    destination = job_dir / 'canvas-r1'
    _copy_production(source, destination, character)
    copied_spine = destination / 'rig' / spine.name
    if _sha256(copied_spine) != source_spine_sha or _sha256(spine) != source_spine_sha:
        raise ValueError('登记后的骨骼与当前版本不一致。')
    rows = _canvas_workbench_files(destination, material['parts'], spec, spine.name)
    for row in rows:
        row['thumb_url'] = manager._job_url(job_id, f'canvas-r1/rig/images/{row["name"]}.png')
        row['seam_crops_url'] = manager._job_url(job_id, 'canvas-r1/seam-worst-crops.jpg')
    plan = destination / 'plan-calibrated.json'
    if not plan.is_file():
        plan = destination / 'plan.json'
    if not plan.is_file():
        plan = destination / 'prepared' / 'plan.json'
    now = _now_iso()
    checks = {
        'files_complete': bool(diagnostics.get('files_complete')),
        'loop_seam': (diagnostics.get('loop_seam_max_diff') or 0) <= 2,
        'original_coverage': not (diagnostics.get('cleanup') or {}).get('missing_original_regions'),
        'rigid_no_stretch': ((diagnostics.get('dynamic_checks') or {}).get('rigid_max_singular_deviation') or 0) < 1e-5,
        'original_rest_fidelity': bool((diagnostics.get('review_gates') or {}).get('original_rest')),
        'material_source_valid': bool(((diagnostics.get('cleanup') or {}).get('material_source_policy') or {}).get('passed')),
    }
    health = {'hardGates': {'rest_diff': {'passed': checks['original_rest_fidelity']},
                            'material_source': {'passed': checks['material_source_valid']}},
              'quality': {'overall': {'status': 'pending', 'exportAllowed': False}}}
    (destination / 'rig' / 'health-report.json').write_text(json.dumps(health), encoding='utf-8')
    original = material.get('originalSource')
    if isinstance(original, str) and Path(original).is_file() and not Path(original).is_symlink():
        job_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, job_dir / 'matted.png')
    job = {
        'job_id': job_id,
        'job_dir': str(job_dir),
        'input_path': str(job_dir / 'matted.png'),
        'character': character,
        'filename': character + '.png',
        'status': 'canvas_preview',
        'preset': 'agile_full',
        'gain': 1.0,
        'max_long_edge': 4096,
        'batch_id': None,
        'locked': False,
        'locked_at': None,
        'locked_revision': None,
        'locked_rig_version': None,
        'pause_after_split': False,
        'pause_before_animation': False,
        'created_at': now,
        'updated_at': now,
        'stages': _initial_stages(),
        'resize_notice': None,
        'warnings': [],
        'preprocess': None,
        'health_report': health,
        'rig_url': manager._job_url(job_id, f'canvas-r1/rig/{character}.spine.json'),
        'health_report_url': manager._job_url(job_id, 'canvas-r1/rig/health-report.json'),
        'part_map_url': None,
        'matted_url': manager._job_url(job_id, 'matted.png') if (job_dir / 'matted.png').is_file() else None,
        'stage_error': None,
        'preserved_intermediates': {'review_source': str(source)},
        'adjustment_log': [],
        'exports': {},
        'parts_spec': None,
        'rig_spec': spec,
        'semantic_hints': None,
        'semantic_source': 'review_registration',
        'vision_metadata': {},
        'analysis_request': None,
        'module_contract': None,
        'analysis_issues': [],
        'visual_review': None,
        'review_binding': None,
        'analysis_sha256': None,
        'matting_source': 'registered_review',
        'matting_metadata': {},
        'split_run_count': 0,
        'rig_build_count': 1,
        'canvas_mode': True,
        'canvas_config': {
            'parts_dir': str(destination / 'prepared' / 'parts' if (destination / 'prepared' / 'parts' / 'parts.json').is_file() else parts_path.parent),
            'plan': str(plan),
            'tweaks': {},
        },
        'canvas_output': str(destination),
        'canvas_signoff': None,
        'canvas_revision': 1,
        'canvas_checks': checks,
        'canvas_diagnostics': diagnostics,
        'canvas_layers': rows,
        'canvas_global_motion_scale': 1.0,
        'canvas_preview_html': manager._job_url(job_id, f'canvas-r1/{character}-standalone-preview.html'),
        'canvas_seam_preview': manager._job_url(job_id, 'canvas-r1/seam-worst-crops.jpg'),
        'canvas_live_rig_url': manager._job_url(job_id, 'canvas-r1/rig/live.spine.json'),
        'canvas_diagnostics_url': manager._job_url(job_id, 'canvas-r1/preview-diagnostics.json'),
        'canvas_all_layers_url': manager._job_url(job_id, 'canvas-r1/all-layers-sheet.jpg'),
        'review_source': {
            'production_dir': str(source),
            'character': character,
            'spine_sha256': source_spine_sha,
        },
    }
    if _sha256(spine) != source_spine_sha:
        raise ValueError('登记写到了当前版本目录。')
    with manager._state_lock:
        manager._jobs[job_id] = job
        manager._persist_job_meta(job)
    return manager._public_view(job)
