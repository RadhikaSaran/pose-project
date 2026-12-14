"""YOUR keypoint voting + PnP on the exported PVNet outputs (CPU, any machine).

Reads results/pvnet_raw/*.npz (from export_pvnet_outputs.py) and writes:
    results/pvnet_ours<tag>.csv           your voting + EPnP          (one row per frame)
    results/pvnet_ours_weighted<tag>.csv  your voting + uncertainty-weighted PnP (ablation)
    results/keypoint_check<tag>.csv       voted keypoints vs true keypoints, mask quality

Usage:
    python scripts/run_pvnet_voting.py --pvnet-root /content/clean-pvnet
    python scripts/run_pvnet_voting.py --pvnet-root ... --unweighted --tag _unweighted --frames results/subset.txt
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.linemod import SYMMETRIC, diameter_m, load_model_points, load_test_frames, read_mask  # noqa: E402
from pose.metrics import all_errors  # noqa: E402
from pose.pnp import project, solve_pnp, solve_pnp_weighted  # noqa: E402
from pose.results import CsvWriter, pose_to_cols  # noqa: E402
from pose.voting import select_object_region, vote_keypoints  # noqa: E402

G = {}   # per-worker globals


def load_raw(path):
    z = np.load(path)
    h, w = z['shape']
    mask = np.zeros(h * w, bool)
    mask[z['mask_idx']] = True
    vertex = np.zeros((h * w,) + z['vertex'].shape[1:], np.float32)
    vertex[z['mask_idx']] = z['vertex'].astype(np.float32)
    return mask.reshape(h, w), vertex.reshape(h, w, -1, 2), float(z['forward_ms'])


def init_worker(cfg):
    G.update(cfg)
    G['pts'] = load_model_points(cfg['pvnet_root'], cfg['cls'])


def process(fr):
    a = G['args']
    mask, vertex, fwd_ms = load_raw(os.path.join(a['raw'], '%06d.npz' % fr.idx))
    t0 = time.time()
    raw_mask = mask
    if not a['no_blob_filter']:
        mask, _ = select_object_region(mask, vertex)      # drop stray blobs (see pose/voting.py)
    kp2d, ratios, means, covs = vote_keypoints(mask, vertex, return_dist=True, n_hyp=a['n_hyp'],
                                               thresh=a['thresh'], refine_iters=a['refine_iters'],
                                               weighted=not a['unweighted'])
    vote_ms = 1000 * (time.time() - t0)
    t0 = time.time()
    pose = solve_pnp(fr.kp3d, kp2d, fr.K)
    pnp_ms = 1000 * (time.time() - t0)
    pose_w = solve_pnp_weighted(fr.kp3d, kp2d, covs, fr.K) if np.isfinite(kp2d).all() else None

    diam, sym, pts = G['diam'], G['sym'], G['pts']
    gt_mask = read_mask(fr.mask_path)
    iou = lambda m: float((m & gt_mask).sum() / max((m | gt_mask).sum(), 1))
    base = dict(frame=fr.idx, mask_px=int(mask.sum()), mask_iou=iou(mask), raw_mask_iou=iou(raw_mask),
                mean_inlier_ratio=float(np.mean(ratios)))
    row = dict(base, **all_errors(pose, fr.pose, pts, fr.K, diam, sym),
               runtime_ms=fwd_ms + vote_ms + pnp_ms, net_ms=fwd_ms, vote_ms=vote_ms, **pose_to_cols(pose))
    row_w = dict(base, **all_errors(pose_w, fr.pose, pts, fr.K, diam, sym), **pose_to_cols(pose_w))
    gt2d = project(fr.kp3d, fr.K, fr.pose)
    err = np.linalg.norm(kp2d - gt2d, axis=1)
    kp = dict(frame=fr.idx, mask_iou=base['mask_iou'], ours_vs_gt_px=float(np.nanmean(err)),
              **{'kp%d_px' % k: float(e) for k, e in enumerate(err)})
    return row, row_w, kp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--split', default='test', help='test (default) or train')
    ap.add_argument('--raw', default=os.path.join(PROJECT, 'results', 'pvnet_raw'))
    ap.add_argument('--out', default=os.path.join(PROJECT, 'results'))
    ap.add_argument('--frames', default='', help='text file of frame numbers (default: all exported)')
    ap.add_argument('--n-hyp', type=int, default=512)
    ap.add_argument('--thresh', type=float, default=0.99)
    ap.add_argument('--refine-iters', type=int, default=5)
    ap.add_argument('--unweighted', action='store_true',
                    help='plain least-squares refinement (ablation; shows the shrink bias)')
    ap.add_argument('--no-blob-filter', action='store_true',
                    help='use every pixel PVNet marked as object (ablation)')
    ap.add_argument('--tag', default='', help='suffix for output CSVs, e.g. _unweighted')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    frames = [f for f in load_test_frames(args.pvnet_root, args.cls, args.split)
              if os.path.exists(os.path.join(args.raw, '%06d.npz' % f.idx))]
    if args.frames:
        keep = set(int(x) for x in open(args.frames).read().split())
        frames = [f for f in frames if f.idx in keep]
    if args.limit:
        frames = frames[:args.limit]
    if not frames:
        raise SystemExit('No exported frames found in %s. Run export_pvnet_outputs.py first.' % args.raw)
    print('Voting on %d frames with %d workers...' % (len(frames), args.workers))

    cfg = dict(pvnet_root=args.pvnet_root, cls=args.cls, diam=diameter_m(args.cls),
               sym=args.cls in SYMMETRIC, args=vars(args))
    ours = CsvWriter(os.path.join(args.out, 'pvnet_ours%s.csv' % args.tag))
    ours_w = CsvWriter(os.path.join(args.out, 'pvnet_ours_weighted%s.csv' % args.tag))
    kp_check = CsvWriter(os.path.join(args.out, 'keypoint_check%s.csv' % args.tag))
    t0 = time.time()
    if args.workers > 1:
        pool = Pool(args.workers, initializer=init_worker, initargs=(cfg,))
        results = pool.imap(process, frames, chunksize=4)
    else:
        init_worker(cfg)
        pool, results = None, map(process, frames)
    adds = []
    for n, (row, row_w, kp) in enumerate(results):
        ours.write(row)
        ours_w.write(row_w)
        kp_check.write(kp)
        adds.append(row['add_ok'])
        if (n + 1) % 100 == 0 or n + 1 == len(frames):
            print('  %d/%d frames  (ADD accuracy so far %.1f%%, %.0fs)'
                  % (n + 1, len(frames), 100 * np.mean(adds), time.time() - t0))
    if pool:
        pool.close()
    for w in (ours, ours_w, kp_check):
        w.close()
    print('Done -> %s' % args.out)


if __name__ == '__main__':
    main()
