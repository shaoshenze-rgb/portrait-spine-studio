"""Recheck difficult local tracks in the downloaded Torchlight reference clips."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gates.motion_floor import measure_screen_track

REGIONS = {
    'carino': ('ribbon', (410, 347), ((201, 154), (255, 123), (375, 215))),
    'rehan': ('weapon', (410, 483), ((299, 272), (165, 203), (72, 129))),
}
LIMIT = 2.5


def measure(root, hero, spec):
    name, grid, anchors = spec
    capture = cv2.VideoCapture(str(root / (hero + '.mp4')))
    fps = capture.get(cv2.CAP_PROP_FPS)
    ok, bitmap = capture.read()
    if not ok:
        raise ValueError(f'Missing or unreadable source: {hero}')
    half = bitmap.shape[1] // 2
    source = bitmap[:, :half]
    alpha = cv2.cvtColor(bitmap[:, half:], cv2.COLOR_BGR2GRAY)
    rows = np.flatnonzero((alpha >= 128).sum(axis=1) >= 3)
    height = int(rows[-1] - rows[0] + 1)
    previous = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    centers = np.array(anchors) * (np.array([half, len(alpha)]) / grid)
    seed_groups = []
    yy, xx = np.indices(alpha.shape)
    for cx, cy in centers:
        region = (((xx - cx) ** 2 + (yy - cy) ** 2 <= 50 ** 2) & (alpha >= 155)).astype(np.uint8)
        points = cv2.goodFeaturesToTrack(previous, 26, .008, 7, mask=region)
        if points is None:
            raise ValueError(f'{hero} has no texture near {cx:.1f},{cy:.1f}')
        seed_groups.append(points)
    seeds = np.concatenate(seed_groups)
    pointer = seeds.copy()
    frames = [seeds[:, 0].copy()]
    rejected = np.zeros(len(seeds), dtype=int)
    settings = dict(winSize=(23, 23), maxLevel=2)
    while True:
        ok, bitmap = capture.read()
        if not ok:
            break
        current = cv2.cvtColor(bitmap[:, :half], cv2.COLOR_BGR2GRAY)
        after, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, pointer, None, **settings)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(current, previous, after, None, **settings)
        accepted = (status[:, 0] > 0) & (rev[:, 0] > 0) & (np.linalg.norm(back[:, 0] - pointer[:, 0], axis=1) <= .8)
        rejected += ~accepted
        after[~accepted] = pointer[~accepted]
        frames.append(after[:, 0].copy())
        previous, pointer = current, after
    capture.release()
    tracks = np.array(frames)
    closure = np.linalg.norm(tracks[-1] - tracks[0], axis=1)
    votes, counts, errors = [], [], []
    start = 0
    image = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for points in seed_groups:
        stop = start + len(points)
        group = np.arange(start, stop)
        stable = group[(closure[group] <= LIMIT) & (rejected[group] <= 2)]
        counts.append(len(stable))
        chosen = stable if len(stable) >= 3 else group[rejected[group] <= 2]
        if len(chosen) == 0:
            chosen = group
        votes.append(np.median(tracks[:, chosen] - tracks[0, chosen], axis=1))
        errors.append(round(float(np.linalg.norm(votes[-1][-1])), 3))
        for point_id in group:
            px, py = tracks[0, point_id]
            draw.ellipse((px-4, py-4, px+4, py+4), outline='lime' if point_id in stable else 'orange', width=2)
        start = stop
    image.save(root / (hero + '-recheck-tracks.jpg'), quality=94)
    anchor, base, tip = votes
    offset = tip - anchor
    radius = np.linalg.norm(offset, axis=1)
    metrics = measure_screen_track(anchor, centers[1] + base, centers[2] + tip)
    return {'part': name, 'frames': len(frames), 'fps': fps,
            'angle_peak_to_peak_deg': round(metrics['angle_peak_to_peak_deg'], 2),
            'tip_peak_from_rest_px': round(metrics['tip_peak_from_rest_px'], 2),
            'tip_peak_from_rest_height_pct': round(metrics['tip_peak_from_rest_px'] * 100 / height, 3),
            'tip_peak_to_peak_xy_px': [round(float(value), 2) for value in np.ptp(offset, axis=0)],
            'absolute_tip_peak_from_rest_px': round(metrics['absolute_tip_peak_px'], 2),
            'peak_time_s': round(float(radius.argmax() / fps), 3),
            'closure_px': errors, 'usable_points_per_cluster': counts,
            'confidence': 'usable' if min(counts) >= 3 and max(errors) <= LIMIT else 'review',
            'traces_px': np.round(np.stack(votes, axis=1), 3).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    roots = parser.parse_args().root
    cv2.setNumThreads(2)
    print(json.dumps({hero: measure(roots, hero, spec) for hero, spec in REGIONS.items()}, indent=2))


if __name__ == '__main__':
    main()
