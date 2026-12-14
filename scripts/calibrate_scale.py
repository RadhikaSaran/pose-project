"""Depth-scale calibration from held-out TRAINING photos (never the test set).

The fine-tuned network spreads the keypoints slightly too far apart, so every object is
estimated a little too close (scripts/analyze_errors.py). For a pinhole camera that is a
single multiplicative factor on distance, so it can be measured once and divided out:

    bias = median over held-out training photos of  |t_est| / |t_true| - 1
    t_calibrated = t_est / (1 + bias)          (rotation unchanged)

The held-out photos are the ~18 training photos that finetune_pvnet.py kept out of training
(same random split), so the test set is untouched.

Usage (Colab notebook step 9b does all of this):
    python scripts/calibrate_scale.py list  --pvnet-root ...            # -> results/heldout_train.txt
    python scripts/export_pvnet_outputs.py --split train --frames results/heldout_train.txt --out results/pvnet_raw_heldout ...
    python scripts/run_pvnet_voting.py     --split train --raw results/pvnet_raw_heldout --tag _heldout ...
    python scripts/calibrate_scale.py apply --pvnet-root ...            # -> results/pvnet_ours_calibrated.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
from pose.linemod import SYMMETRIC, diameter_m, frames_from_folder, load_model_points, load_test_frames  # noqa: E402
from pose.metrics import all_errors  # noqa: E402
from pose.results import pose_to_cols, row_to_pose  # noqa: E402


def heldout_frames(pvnet_root, cls):
    """Exactly the held-out split of finetune_pvnet.py (same seed, same rule)."""
    frames = frames_from_folder(pvnet_root, cls, 'train')
    perm = np.random.default_rng(123).permutation(len(frames))
    n_val = max(1, len(frames) // 10)
    return [frames[i] for i in perm[:n_val]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=['list', 'apply'])
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--res', default=os.path.join(PROJECT, 'results'))
    ap.add_argument('--method', default='pvnet_ours', help='test-set CSV to calibrate')
    args = ap.parse_args()

    if args.step == 'list':
        fr = heldout_frames(args.pvnet_root, args.cls)
        path = os.path.join(args.res, 'heldout_train.txt')
        os.makedirs(args.res, exist_ok=True)
        with open(path, 'w') as f:
            f.write('\n'.join(str(x.idx) for x in fr) + '\n')
        print('%d held-out training photos -> %s' % (len(fr), path))
        return

    # ---- 1. measure the bias on the held-out training photos
    train = {f.idx: f for f in frames_from_folder(args.pvnet_root, args.cls, 'train')}
    held = pd.read_csv(os.path.join(args.res, args.method + '_heldout.csv'))
    ratios = []
    for _, r in held.iterrows():
        P = row_to_pose(r)
        if P is None or not np.isfinite(P).all():
            continue
        G = train[int(r['frame'])].pose
        ratios.append(np.linalg.norm(P[:, 3]) / np.linalg.norm(G[:, 3]) - 1)
    ratios = np.array(ratios)
    bias = float(np.median(ratios))
    q1, q3 = np.percentile(ratios, [25, 75])
    print('Held-out training photos: %d' % len(ratios))
    print('  distance bias (median): %+.2f%%  (middle half of photos: %+.2f%% to %+.2f%%)'
          % (100 * bias, 100 * q1, 100 * q3))
    print('  -> every test distance is divided by %.4f' % (1 + bias))

    # ---- 2. apply it to the test-set poses and re-score
    test = {f.idx: f for f in load_test_frames(args.pvnet_root, args.cls)}
    pts = load_model_points(args.pvnet_root, args.cls)
    diam, sym = diameter_m(args.cls), args.cls in SYMMETRIC
    src = pd.read_csv(os.path.join(args.res, args.method + '.csv'))
    rows = []
    for _, r in src.iterrows():
        P = row_to_pose(r)
        fr = test[int(r['frame'])]
        if P is not None and np.isfinite(P).all():
            P = P.copy()
            P[:, 3] = P[:, 3] / (1 + bias)
        else:
            P = None
        row = {k: r[k] for k in ('frame', 'mask_px', 'mask_iou', 'raw_mask_iou', 'mean_inlier_ratio') if k in r}
        row.update(all_errors(P, fr.pose, pts, fr.K, diam, sym))
        row.update(pose_to_cols(P))
        rows.append(row)
    out = os.path.join(args.res, args.method + '_calibrated.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    with open(os.path.join(args.res, 'scale_calibration.json'), 'w') as f:
        json.dump({'heldout_photos': int(len(ratios)), 'bias': bias, 'q25': float(q1), 'q75': float(q3)}, f, indent=1)
    before = 100 * src['add_ok'].astype(bool).mean()
    after = 100 * pd.DataFrame(rows)['add_ok'].astype(bool).mean()
    print('Test set (%d photos): ADD-0.1d %.1f%% -> %.1f%% after calibration' % (len(rows), before, after))
    print('Wrote', out)


if __name__ == '__main__':
    main()
