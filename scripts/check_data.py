"""STEP 1: sanity-check the data BEFORE running any model.

Checks, on a few frames:
  * the RGB, mask, pose and depth files exist
  * model units (meters) and the cat's size vs its known diameter
  * GT pose projected onto the image lines up with the object (saves overlays)
  * depth from LINEMOD_ORIG matches the GT pose (median depth in the mask vs t_z),
    which proves the depth frame numbers line up with the PVNet frames and that
    units are consistent

Usage:
    python scripts/check_data.py --pvnet-root /path/to/clean-pvnet --cls cat
Overlays are saved to results/check/.
"""
import argparse
import os
import sys

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.linemod import (diameter_m, load_model_points, load_test_frames, read_depth_m,  # noqa
                          read_mask, read_rgb)
from pose.pnp import project  # noqa: E402
from pose.viz import bbox_corners, draw_box, draw_points, put_text, save_rgb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--n', type=int, default=10)
    args = ap.parse_args()

    frames = load_test_frames(args.pvnet_root, args.cls)
    print('test frames: %d (frame numbers %d..%d)' % (len(frames), frames[0].idx, frames[-1].idx))

    pts = load_model_points(args.pvnet_root, args.cls)
    ext = np.ptp(pts, axis=0)
    approx_diam = np.linalg.norm(ext)
    print('model: %d vertices, extent %s m, bbox diagonal %.3f m (known diameter %.3f m)'
          % (len(pts), np.round(ext, 3), approx_diam, diameter_m(args.cls)))

    out_dir = os.path.join(PROJECT, 'results', 'check')
    os.makedirs(out_dir, exist_ok=True)
    corners = bbox_corners(pts)
    pick = np.linspace(0, len(frames) - 1, args.n).astype(int)
    problems = 0
    for i in pick:
        fr = frames[i]
        rgb = read_rgb(fr.rgb_path)
        mask = read_mask(fr.mask_path)
        img = rgb.copy()
        draw_box(img, fr.pose, corners, fr.K, (0, 255, 0))
        draw_points(img, project(fr.kp3d, fr.K, fr.pose), (255, 0, 0))
        line = 'frame %d: t = %s m' % (fr.idx, np.round(fr.t, 3))
        if fr.depth_path and os.path.exists(fr.depth_path):
            depth = read_depth_m(fr.depth_path)
            d = depth[mask & (depth > 0)]
            if len(d):
                med = float(np.median(d))
                # the visible surface is in front of the object's center, by < one radius
                gap = fr.t[2] - med
                ok = -0.02 < gap < diameter_m(args.cls)
                problems += (not ok)
                line += ', median depth in mask %.3f m, t_z - depth = %+.3f m %s' % (
                    med, gap, 'OK' if ok else '<-- CHECK FRAME MAPPING/UNITS')
            else:
                line += ', no valid depth in mask'
        else:
            line += ', depth MISSING (%s)' % fr.depth_path
            problems += 1
        print(line)
        put_text(img, 'frame %d  GT box (green), GT keypoints (red)' % fr.idx)
        save_rgb(os.path.join(out_dir, 'gt_%06d.png' % fr.idx), img)
    print('\nOverlays in %s. Open a few: the green box must hug the cat.' % out_dir)
    print('Depth problems: %d / %d' % (problems, len(pick)))


if __name__ == '__main__':
    main()
