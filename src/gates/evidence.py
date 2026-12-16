"""L3 human-review evidence auto-output (merged-plan stage 1).

For every production preview this module writes the review artifacts a human
needs for the final verdict:

1. one 1:1 full-size image per part texture;
2. backing / foreground side-by-side comparisons (ghost-audit format) when
   hidden backing exists;
3. the pivot and soft-chain direction overview (reuses the rig-mask overlay
   renderer);
4. worst-dislocation-frame closeups covering the complete joint bounding box
   for every measurable parent/child pair — never truncated mid-extent.

No character ids or phenomenon-specific words belong in this module.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def export_part_closeups(rig_dir, out_dir):
    """Copy every rig texture as a 1:1 review image."""
    rig_dir = Path(rig_dir)
    images = rig_dir / 'images'
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for png in sorted(images.glob('*.png')):
        target = dest / png.name
        shutil.copyfile(png, target)
        written.append(png.name)
    return written


def render_joint_closeups(renderer, joint_report, out_dir, *, sample_count=5):
    """Render composite closeups around every measurable joint at its worst
    dislocation time plus evenly spaced loop samples. Crops always cover the
    complete recorded joint ROI so extremities are never clipped."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    duration = 8.0
    try:
        report = json.loads((Path(renderer.rig_dir) / 'rig-build-report.json').read_text(encoding='utf-8'))
        duration = float(report.get('duration') or duration)
    except Exception:
        pass
    frame_cache = {}

    def frame_at(t):
        key = round(float(t), 3)
        if key not in frame_cache:
            frame_cache[key] = renderer.frame(key)
        return frame_cache[key]

    for pair in joint_report.get('pairs', []):
        if not pair.get('measurable') or not pair.get('joint_roi'):
            continue
        times = [duration * i / max(1, sample_count - 1) for i in range(sample_count)]
        worst = pair.get('worst_time')
        if worst is not None and all(abs(worst - t) > 0.25 for t in times):
            times = sorted(times + [worst])
        x0, y0, x1, y1 = pair['joint_roi']
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(renderer.width, x1); y1 = min(renderer.height, y1)
        rows = []
        for t in times:
            frame = frame_at(t)
            crop = frame[y0:y1, x0:x1]
            rows.append((t, crop))
        if not rows:
            continue
        # horizontal strip, labeled by filename; each crop its natural size
        heights = [crop.shape[0] for _, crop in rows]
        width = sum(crop.shape[1] for _, crop in rows)
        strip = np.zeros((max(heights), width, 4), dtype=np.uint8)
        x = 0
        for t, crop in rows:
            strip[:crop.shape[0], x:x + crop.shape[1]] = crop
            x += crop.shape[1]
        name = 'joint-{}-{}.png'.format(pair['child'], pair['parent'])
        Image.fromarray(strip).save(out_dir / name)
        written.append(name)
    return written


def write_evidence_pack(out_dir, *, renderer, rig_dir, joint_report, backing_pairs=None,
                        overlay_image=None, rig_spec=None):
    """Write the full L3 evidence pack into `out_dir/evidence` and return the
    file inventory."""
    out_dir = Path(out_dir)
    ev = out_dir / 'evidence'
    ev.mkdir(parents=True, exist_ok=True)
    inventory = {}
    inventory['parts'] = export_part_closeups(rig_dir, ev / 'parts')
    if joint_report:
        inventory['joints'] = render_joint_closeups(renderer, joint_report, ev / 'joints')
    if backing_pairs:
        # ghost-audit format: the backing texture crop beside the same frame
        # region of the rest composite, aligned on the shared contact bounding
        # box so the reviewer sees exactly what the hidden paint continues.
        bp_dir = ev / 'backing'
        bp_dir.mkdir(exist_ok=True)
        written = []
        for index, entry in enumerate(backing_pairs):
            backing_path, front_path, bbox = entry
            backing = Image.open(backing_path).convert('RGBA')
            front = Image.open(front_path).convert('RGBA')
            x0, y0, x1, y1 = [int(v) for v in bbox]
            margin = 24
            x0 = max(0, x0 - margin); y0 = max(0, y0 - margin)
            x1 = min(backing.width, x1 + margin); y1 = min(backing.height, y1 + margin)
            rear_crop = backing.crop((x0, y0, x1, y1))
            fx1 = min(front.width, x1 + margin); fy1 = min(front.height, y1 + margin)
            front_crop = front.crop((x0, y0, fx1, fy1))
            width = rear_crop.width + front_crop.width
            height = max(rear_crop.height, front_crop.height)
            strip = Image.new('RGBA', (width, height))
            strip.paste(rear_crop, (0, 0))
            strip.paste(front_crop, (rear_crop.width, 0))
            name = 'backing-audit-{:02d}.png'.format(index)
            strip.save(bp_dir / name)
            written.append(name)
        inventory['backing'] = written
    if overlay_image is not None and rig_spec is not None:
        try:
            from src.pipeline.module_rig import render_rig_mask_overlay
            target = ev / 'pivot-chain-overview.png'
            render_rig_mask_overlay(overlay_image, rig_spec, target)
            inventory['pivot_overview'] = target.name
        except Exception as exc:  # evidence must never block production
            inventory['pivot_overview_error'] = str(exc)
    return inventory
