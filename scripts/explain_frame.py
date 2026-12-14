"""Step-by-step picture of the pipeline on REAL LINEMOD frames (one storyboard per frame):

  1 photo -> 2a PVNet's object pixels -> 2b PVNet's arrows -> 3 my voting -> 4 my PnP pose -> 5 grasp

Needs results/pvnet_raw/<frame>.npz (from export_pvnet_outputs.py).

    python scripts/explain_frame.py --pvnet-root /content/clean-pvnet --frames 0 5
    python scripts/explain_frame.py --pvnet-root /content/clean-pvnet --best 1 --worst 1
Writes results/explain/frame_<n>.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
sys.path.insert(0, os.path.join(PROJECT, 'scripts'))

from demo_synthetic import YELLOW, crop_box, dot, grid, panel  # noqa: E402
from pose.grasp import draw_gripper, grasp_error, load_grasp  # noqa: E402
from pose.linemod import diameter_m, load_model_points, load_test_frames, read_mask, read_rgb  # noqa: E402
from pose.metrics import all_errors  # noqa: E402
from pose.pnp import project, solve_pnp  # noqa: E402
from pose.viz import bbox_corners, draw_box  # noqa: E402
from pose.voting import select_object_region, vote_keypoints  # noqa: E402
from run_pvnet_voting import load_raw  # noqa: E402

GREEN, RED = (0, 220, 0), (240, 40, 40)


def storyboard(fr, raw_path, pts, T_grasp, g, cls):
    photo = read_rgb(fr.rgb_path)
    gt_mask = read_mask(fr.mask_path)
    raw_mask, vertex, _ = load_raw(raw_path)
    mask, _ = select_object_region(raw_mask, vertex)
    kp2d, _ = vote_keypoints(mask, vertex)
    pose = solve_pnp(fr.kp3d, kp2d, fr.K)
    err = all_errors(pose, fr.pose, pts, fr.K, diameter_m(cls))
    gt2d = project(fr.kp3d, fr.K, fr.pose)
    crop = crop_box(gt_mask, margin=110)
    iou = (raw_mask & gt_mask).sum() / max((raw_mask | gt_mask).sum(), 1)
    stray = int((raw_mask & ~mask).sum())

    panels = [panel(photo, crop, '(1) Input image, frame %d' % fr.idx,
                    ['LINEMOD test image.'])]

    p = photo.copy()
    p[raw_mask] = (0.45 * p[raw_mask] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    cnts, _ = cv2.findContours(gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(p, cnts, -1, GREEN, 2)
    panels.append(panel(p, crop, '(2a) Segmentation',
                        ['magenta: predicted mask, green: true outline',
                         'IoU %.2f; %d px removed by the region filter' % (iou, stray)]))

    k = 8
    p = photo.copy()
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        if y % 9 == 0 and x % 9 == 0:
            v = vertex[y, x, k]
            v = v / (np.linalg.norm(v) + 1e-8)
            cv2.arrowedLine(p, (int(x), int(y)), (int(x + 8 * v[0]), int(y + 8 * v[1])), YELLOW, 1,
                            cv2.LINE_AA, tipLength=0.4)
    dot(p, gt2d[k], GREEN, 6)
    panels.append(panel(p, crop, '(2b) Direction field, center keypoint',
                        ['Predicted direction at each object pixel;', 'green: true keypoint location.']))

    p = photo.copy()
    for i in range(len(gt2d)):
        dot(p, gt2d[i], GREEN, 6)
        if np.isfinite(kp2d[i]).all():
            dot(p, kp2d[i], RED, 3)
    panels.append(panel(p, crop, '(3) RANSAC voting',
                        ['red: estimated keypoints, green: true', 'mean error %.1f px'
                         % np.nanmean(np.linalg.norm(kp2d - gt2d, axis=1))]))

    p = photo.copy()
    corners = bbox_corners(pts)
    draw_box(p, fr.pose, corners, fr.K, GREEN, 3)
    if pose is not None:
        draw_box(p, pose, corners, fr.K, RED, 2)
    panels.append(panel(p, crop, '(4) PnP pose estimate',
                        ['green: true pose, red: estimated pose', 'error: %.1f deg, %.1f cm (%s)'
                         % (err['rot_err_deg'], err['trans_err_cm'],
                            'ADD-0.1d correct' if err['add_ok'] else 'ADD-0.1d incorrect')]))

    p = photo.copy()
    draw_gripper(p, fr.pose, T_grasp, fr.K, g['opening_m'], g['finger_len_m'], GREEN, 3)
    gtxt = ''
    if pose is not None:
        draw_gripper(p, pose, T_grasp, fr.K, g['opening_m'], g['finger_len_m'], RED, 2)
        gtxt = 'grasp position error %.0f mm' % grasp_error(pose, fr.pose, T_grasp)[0]
    panels.append(panel(p, crop, '(5) Grasp placement',
                        ['green: from true pose, red: from estimate', gtxt]))
    return grid(panels, 3), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--frames', type=int, nargs='*', default=[])
    ap.add_argument('--best', type=int, default=0, help='also show the N most accurate frames (needs pvnet_ours.csv)')
    ap.add_argument('--worst', type=int, default=0, help='also show the N least accurate frames')
    ap.add_argument('--grasp', default=os.path.join(PROJECT, 'configs', 'grasp_cat.json'))
    args = ap.parse_args()

    res = os.path.join(PROJECT, 'results')
    raw_dir = os.path.join(res, 'pvnet_raw')
    frames = {f.idx: f for f in load_test_frames(args.pvnet_root, args.cls)
              if os.path.exists(os.path.join(raw_dir, '%06d.npz' % f.idx))}
    pick = list(args.frames)
    csv = os.path.join(res, 'pvnet_ours.csv')
    if (args.best or args.worst) and os.path.exists(csv):
        import pandas as pd
        d = pd.read_csv(csv).sort_values('add_m', na_position='last')
        pick += d['frame'].head(args.best).tolist() + d['frame'].tail(args.worst).tolist()
    if not pick:
        pick = sorted(frames)[:1]
    pts = load_model_points(args.pvnet_root, args.cls)
    T_grasp, g = load_grasp(args.grasp, pts)
    out_dir = os.path.join(res, 'explain')
    os.makedirs(out_dir, exist_ok=True)
    for idx in pick:
        if idx not in frames:
            print('frame %d: no exported PVNet output, skipping' % idx)
            continue
        img, err = storyboard(frames[idx], os.path.join(raw_dir, '%06d.npz' % idx), pts, T_grasp, g, args.cls)
        path = os.path.join(out_dir, 'frame_%06d.png' % idx)
        cv2.imwrite(path, img[:, :, ::-1])
        print('wrote %s  (rot %.1f deg, trans %.1f cm)' % (path, err['rot_err_deg'], err['trans_err_cm']))


if __name__ == '__main__':
    main()
