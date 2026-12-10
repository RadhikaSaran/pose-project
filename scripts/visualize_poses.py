"""Qualitative figures: GT box (green) vs each method's box, plus voted keypoints.

Usage:
    python scripts/visualize_poses.py --pvnet-root /path/to/clean-pvnet --n 12
    python scripts/visualize_poses.py --pvnet-root ... --worst 8     # failure cases of pvnet_ours
Writes results/vis/*.png
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.linemod import load_model_points, load_test_frames, read_rgb  # noqa: E402
from pose.results import read_poses  # noqa: E402
from pose.viz import bbox_corners, draw_box, put_text, save_rgb  # noqa: E402

COLORS = [(255, 60, 60), (60, 140, 255), (255, 200, 0), (220, 0, 220)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--methods', nargs='*', default=['pvnet_ours', 'foundationpose_pvnet'])
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--worst', type=int, default=0, help='show the N worst frames (by ADD) of the first method')
    args = ap.parse_args()

    res = os.path.join(PROJECT, 'results')
    frames = {f.idx: f for f in load_test_frames(args.pvnet_root, args.cls)}
    corners = bbox_corners(load_model_points(args.pvnet_root, args.cls))
    methods = {m: read_poses(os.path.join(res, m + '.csv')) for m in args.methods
               if os.path.exists(os.path.join(res, m + '.csv'))}
    if not methods:
        raise SystemExit('No result CSVs found for %s' % args.methods)
    common = sorted(set(frames).intersection(*[set(v) for v in methods.values()]))

    if args.worst:
        first = list(methods)[0]
        df = pd.read_csv(os.path.join(res, first + '.csv'))
        df = df[df['frame'].isin(common)].sort_values('add_m', ascending=False, na_position='first')
        pick, tag = df['frame'].head(args.worst).tolist(), 'worst'
    else:
        pick = [common[i] for i in np.linspace(0, len(common) - 1, min(args.n, len(common))).astype(int)]
        tag = 'vis'

    out_dir = os.path.join(res, 'vis')
    os.makedirs(out_dir, exist_ok=True)
    for idx in pick:
        fr = frames[idx]
        img = read_rgb(fr.rgb_path)
        draw_box(img, fr.pose, corners, fr.K, (0, 230, 0), 3)
        put_text(img, 'frame %d  GT' % idx, (10, 25), (0, 230, 0))
        for k, (c, (m, poses)) in enumerate(zip(COLORS, methods.items())):
            if poses[idx] is not None:
                draw_box(img, poses[idx], corners, fr.K, c, 2)
            put_text(img, m if poses[idx] is not None else m + ' (failed)', (10, 47 + 22 * k), c)
        save_rgb(os.path.join(out_dir, '%s_%06d.png' % (tag, idx)), img)
    print('Saved %d images to %s' % (len(pick), out_dir))


if __name__ == '__main__':
    main()
