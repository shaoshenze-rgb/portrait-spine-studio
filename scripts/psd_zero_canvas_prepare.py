#!/usr/bin/env python3
"""Prepare a zero-canvas pure artist-PSD intake (generic, spec-driven).

Usage:
  python scripts/psd_zero_canvas_prepare.py PSD SPEC_JSON OUT_DIR [--hide INDEX ...] [--long-edge N]

The spec JSON declares which PSD leaf indices form which part, plus optional
strictly non-overlapping anatomy partitions of fused body leaves:

  {"version": 1,
   "polygon_scale": 0.7654,
   "parts": [
     {"id": "legs", "psd_indices": [8]},
     {"id": "body_leaf", "psd_indices": [13],
      "anatomy": {"members": {
        "arm_l":  [[[1730,790], ...]],
        "arm_r":  [[[2130,770], ...]],
        "torso":  [[[1780,600], ...]]}}}
   ]}

polygon_scale is REQUIRED whenever any part carries anatomy polygons or island
seeds: it declares the PSD-to-frame ratio those coordinates were authored at
(working-frame annotations → the ratio, e.g. 4096/5351 ≈ 0.7654; full-resolution
PSD annotations → 1.0). It only names the coordinate frame — the output working
size still comes from the usual even frame cap or an explicit --scale. Missing
or malformed declarations fail closed: undeclared frames double-shrink polygons
into a corner and the nearest-member fallback then hides the misassignment.

Never write one-off per-portrait Python scripts for this pipeline — extend
the spec JSON instead. See .agents/skills/portrait-spine-idle/SKILL.md.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.psd_zero_canvas import prepare_zero_canvas, MAX_EDGE_PX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('psd', type=Path)
    parser.add_argument('spec', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--hide', type=int, nargs='*', default=[],
                        help='extra PSD leaf indices to hide from the foreground composite')
    parser.add_argument('--long-edge', type=int, default=MAX_EDGE_PX)
    parser.add_argument('--scale', type=float, default=None,
                        help='optional explicit output working-frame scale (rarely needed; the default '
                             'even frame cap is correct in almost every case). Does NOT describe anatomy '
                             'polygon coordinates — those follow the spec top-level polygon_scale')
    parser.add_argument('--canvas-leaf', type=int, default=None,
                        help='PSD leaf index of the fused leaf to split with the Canvas AI; '
                             'the spec part owning exactly this leaf becomes the canvas intake')
    parser.add_argument('--canvas-import', type=Path, default=None,
                        help='canvas_handoff import-layers output directory for the verified '
                             'Canvas split of --canvas-leaf; omit to prepare the intake crop only')
    args = parser.parse_args()
    if args.long_edge > MAX_EDGE_PX:
        parser.error(f'--long-edge must be <= {MAX_EDGE_PX}px (SKILL hard limit)')

    report = prepare_zero_canvas(args.psd, args.spec, args.out_dir,
                                 long_edge=args.long_edge, extra_hide=args.hide, scale=args.scale,
                                 canvas_leaf=args.canvas_leaf, canvas_import=args.canvas_import)
    summary = {
        'work_size': report['work_size'],
        'hidden_layers': report['hidden_layers'],
        'unclaimed_px': report['split'].get('unclaimed_px', report['split'].get('unclaimed')),
        'unclaimed_ratio': report['split']['unclaimed_ratio'],
        'rest_difference_pass': report['rest_difference_pass'],
        'rest_composite': report['rest_composite'],
        'candidate_parts': report['candidate_parts'],
        'ownership': report['ownership'],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
