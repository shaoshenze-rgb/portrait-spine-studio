"""Remember a character's reviewed motion ratios and reuse them on the next render."""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional


def _sha_ok(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in '0123456789abcdef' for ch in value)


def _ratio_ok(value: Any, upper: float) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool) and 0 <= float(value) <= upper


def _character_ok(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', value) is not None


def defaults_file(root: Path, character: str, source_sha256: str) -> Path:
    return Path(root) / 'character-motion-defaults' / f'{character}__{source_sha256}.json'


def store_character_motion_defaults(root: Path, parts_json: Path, requests: Dict[str, Any],
                                    global_motion_scale: Any, *, character: str) -> Optional[Path]:
    """Save non-default ratios for one character and one artwork. Neutral values clear the file."""
    material = json.loads(Path(parts_json).read_text(encoding='utf-8'))
    source_sha = material.get('originalSourceSHA256')
    if not _sha_ok(source_sha) or not _character_ok(character):
        return None
    if not isinstance(requests, dict):
        requests = {}
    modules = {}
    for module_id, ratio in requests.items():
        if not isinstance(module_id, str) or not module_id or not _ratio_ok(ratio, 1.5):
            continue
        modules[module_id] = float(ratio)
    if not _ratio_ok(global_motion_scale, 1.8):
        global_motion_scale = 1.0
    path = defaults_file(root, character, source_sha)
    neutral = abs(float(global_motion_scale) - 1) < 1e-9 and all(abs(value - 1) < 1e-9 for value in modules.values())
    if neutral:
        if path.is_file():
            path.unlink()
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'character': character,
        'source_sha256': source_sha,
        'global_motion_scale': float(global_motion_scale),
        'modules': modules,
        'saved_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
    return path


def load_character_motion_defaults(root: Optional[Path], character: str, source_sha256: str) -> Optional[dict]:
    if root is None or not _sha_ok(source_sha256) or not _character_ok(character):
        return None
    path = defaults_file(Path(root), character, source_sha256)
    if not path.is_file() or path.is_symlink():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    modules = payload.get('modules')
    overall = payload.get('global_motion_scale', 1)
    if (payload.get('character') != character or payload.get('source_sha256') != source_sha256
            or not isinstance(modules, dict) or not _ratio_ok(overall, 1.8)
            or any(not isinstance(key, str) or not _ratio_ok(value, 1.5) for key, value in modules.items())):
        return None
    return {'global_motion_scale': float(overall),
            'modules': {key: float(value) for key, value in modules.items()}}


def merge_saved_motion_tweaks(parts_dir: Path, plan: dict, tweaks: Optional[dict], root: Optional[Path],
                              *, character: str) -> Optional[dict]:
    """Fill only ratios the caller did not set, from this character in one work directory."""
    material_path = Path(parts_dir) / 'parts.json'
    if not material_path.is_file():
        return tweaks
    try:
        source_sha = json.loads(material_path.read_text(encoding='utf-8')).get('originalSourceSHA256')
    except (OSError, ValueError):
        return tweaks
    saved = load_character_motion_defaults(root, character, source_sha)
    if not saved:
        return tweaks
    known = {module['id'] for module in plan.get('modules') or [] if isinstance(module, dict) and module.get('id')}
    tweaks = json.loads(json.dumps(tweaks or {}))
    modules = tweaks.setdefault('modules', {})
    for module_id, ratio in saved['modules'].items():
        if module_id not in known:
            continue
        change = modules.setdefault(module_id, {})
        if 'motion_ratio' in change or 'motion_scale' in change:
            continue
        change['motion_ratio'] = ratio
    if 'global_motion_scale' not in tweaks:
        tweaks['global_motion_scale'] = saved['global_motion_scale']
    return tweaks
