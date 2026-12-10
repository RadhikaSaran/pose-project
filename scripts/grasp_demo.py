"""STEP 6 (any machine): show where the gripper would go under each method's pose.

For every frame and method it computes:
    grasp_pos_err_mm    distance between predicted and true grasp point
    grasp_lateral_mm    offset along the closing axis (decides if fingers miss)
    approach_err_deg    tilt of the approach direction
    would_succeed       within the tolerances in configs/grasp_cat.json
and saves overlay images: GT gripper (green) + each method (other colors).

Usage:
    python scripts/grasp_demo.py --pvnet-root /path/to/clean-pvnet --gt-only --n 4   # check the grasp first
    python scripts/grasp_demo.py --pvnet-root /path/to/clean-pvnet --n 12
Writes results/grasp/*.png, results/grasp_errors.csv, results/grasp_summary.csv
"""
import argparse
import os
import sys

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.grasp import draw_gripper, grasp_error, lateral_error_mm, load_grasp  # noqa: E402
from pose.linemod import load_model_points, load_test_frames, read_rgb  # noqa: E402
from pose.results import CsvWriter, read_poses  # noqa: E402
from pose.viz import put_text, save_rgb  # noqa: E402

COLORS = [(255, 60, 60), (60, 140, 255), (255, 200, 0), (220, 0, 220)]
GT_COLOR = (0, 230, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--grasp', default=os.path.join(PROJECT, 'configs', 'grasp_cat.json'))
    ap.add_argument('--methods', nargs='*', default=['pvnet_ours', 'foundationpose_pvnet'])
    ap.add_argument('--n', type=int, default=12, help='number of overlay images to save')
    ap.add_argument('--gt-only', action='store_true', help='only draw the GT grasp (to check it)')
    args = ap.parse_args()

    res = os.path.join(PROJECT, 'results')
    frames = {f.idx: f for f in load_test_frames(args.pvnet_root, args.cls)}
    pts = load_model_points(args.pvnet_root, args.cls)
    T_og, g = load_grasp(args.grasp, pts)
    tol = g['success_tolerance']

    methods = {}
    if not args.gt_only:
        for m in args.methods:
            p = os.path.join(res, m + '.csv')
            if os.path.exists(p):
                methods[m] = read_poses(p)
            else:
                print('skipping %s (no %s)' % (m, p))
    common = sorted(set(frames).intersection(*[set(v) for v in methods.values()]) if methods
                    else frames)

    if methods:
        writer = CsvWriter(os.path.join(res, 'grasp_errors.csv'))
        stats = {m: [] for m in methods}
        for idx in common:
            fr = frames[idx]
            for m, poses in methods.items():
                pose = poses[idx]
                if pose is None:
                    row = dict(frame=idx, method=m, grasp_pos_err_mm=np.nan, grasp_lateral_mm=np.nan,
                               approach_err_deg=np.nan, would_succeed=False)
                else:
                    pos, ang = grasp_error(pose, fr.pose, T_og)
                    lat = lateral_error_mm(pose, fr.pose, T_og)
                    row = dict(frame=idx, method=m, grasp_pos_err_mm=pos, grasp_lateral_mm=lat,
                               approach_err_deg=ang,
                               would_succeed=bool(lat < tol['lateral_mm'] and ang < tol['approach_deg']))
                writer.write(row)
                stats[m].append(row)
        writer.close()
        sw = CsvWriter(os.path.join(res, 'grasp_summary.csv'))
        print('\nGrasp errors over %d frames:' % len(common))
        for m, rows in stats.items():
            pos = np.array([r['grasp_pos_err_mm'] for r in rows], float)
            lat = np.array([r['grasp_lateral_mm'] for r in rows], float)
            ang = np.array([r['approach_err_deg'] for r in rows], float)
            succ = np.mean([r['would_succeed'] for r in rows]) * 100
            s = dict(method=m, median_pos_err_mm=np.nanmedian(pos), median_lateral_mm=np.nanmedian(lat),
                     median_approach_deg=np.nanmedian(ang), would_succeed_pct=succ)
            sw.write(s)
            print('  %-24s pos %.1f mm | lateral %.1f mm | approach %.1f deg | succeed %.1f%%'
                  % (m, s['median_pos_err_mm'], s['median_lateral_mm'], s['median_approach_deg'], succ))
        sw.close()

    out_dir = os.path.join(res, 'grasp')
    os.makedirs(out_dir, exist_ok=True)
    pick = [common[i] for i in np.linspace(0, len(common) - 1, min(args.n, len(common))).astype(int)]
    for idx in pick:
        fr = frames[idx]
        img = read_rgb(fr.rgb_path)
        draw_gripper(img, fr.pose, T_og, fr.K, g['opening_m'], g['finger_len_m'], GT_COLOR, 3)
        legend = ['GT']
        for c, (m, poses) in zip(COLORS, methods.items()):
            if poses[idx] is not None:
                draw_gripper(img, poses[idx], T_og, fr.K, g['opening_m'], g['finger_len_m'], c, 2)
                pos, _ = grasp_error(poses[idx], fr.pose, T_og)
                legend.append('%s %.0fmm' % (m, pos))
        for k, text in enumerate(legend):
            put_text(img, text, (10, 25 + 22 * k), GT_COLOR if k == 0 else COLORS[k - 1])
        save_rgb(os.path.join(out_dir, 'grasp_%06d.png' % idx), img)
    print('Saved %d overlays to %s' % (len(pick), out_dir))


if __name__ == '__main__':
    main()
