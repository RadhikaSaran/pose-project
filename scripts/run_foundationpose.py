"""STEP 4 (GPU, inside the FoundationPose Docker container).

Runs FoundationPose's model-based REGISTRATION (single-frame, no tracking) on
the same LINEMOD test frames, using the same RGB images PVNet saw plus depth
from LINEMOD_ORIG. Writes results/foundationpose_<mask>.csv.

Mask options (FoundationPose needs an object mask to start from):
    --mask gt     ground-truth mask (best case for FoundationPose)
    --mask pvnet  PVNet's predicted segmentation (fair, same input as PVNet)

Usage (inside the container):
    python scripts/run_foundationpose.py --fp-root /path/to/FoundationPose \
        --pvnet-root /path/to/clean-pvnet --cls cat --mask pvnet \
        --frames results/subset.txt
"""
import argparse
import os
import sys
import time

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.linemod import (SYMMETRIC, diameter_m, load_test_frames, model_path,  # noqa: E402
                          read_depth_m, read_mask, read_rgb, to_meters)
from pose.metrics import all_errors  # noqa: E402
from pose.results import CsvWriter, pose_to_cols  # noqa: E402


def pvnet_mask(raw_dir, idx):
    z = np.load(os.path.join(raw_dir, '%06d.npz' % idx))
    h, w = z['shape']
    m = np.zeros(h * w, bool)
    m[z['mask_idx']] = True
    return m.reshape(h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fp-root', required=True, help='path to the FoundationPose repo')
    ap.add_argument('--pvnet-root', required=True, help='clean-pvnet repo (holds data/linemod*)')
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--mask', choices=['gt', 'pvnet'], default='pvnet')
    ap.add_argument('--frames', default='', help='text file of frame numbers (default: all)')
    ap.add_argument('--raw', default=os.path.join(PROJECT, 'results', 'pvnet_raw'))
    ap.add_argument('--iters', type=int, default=5, help='refinement iterations')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    fp_root = os.path.abspath(args.fp_root)
    sys.path.insert(0, fp_root)
    os.chdir(fp_root)                       # FoundationPose loads weights/ relative to its root
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, dr, set_seed  # noqa
    import trimesh

    set_seed(0)
    frames = load_test_frames(args.pvnet_root, args.cls)
    if args.frames:
        keep = set(int(x) for x in open(args.frames).read().split())
        frames = [f for f in frames if f.idx in keep]
    print('[fp] %d frames, mask=%s' % (len(frames), args.mask))

    mesh = trimesh.load(model_path(args.pvnet_root, args.cls), process=False)
    verts = to_meters(np.asarray(mesh.vertices))
    if not np.allclose(verts, mesh.vertices):
        mesh.vertices = verts                # FoundationPose expects meters
    pts = np.asarray(mesh.vertices, dtype=np.float64)

    est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                         scorer=ScorePredictor(), refiner=PoseRefinePredictor(),
                         glctx=dr.RasterizeCudaContext(), debug=0,
                         debug_dir=os.path.join(PROJECT, 'results', 'fp_debug'))

    out = args.out or os.path.join(PROJECT, 'results', 'foundationpose_%s.csv' % args.mask)
    writer = CsvWriter(out)
    import torch
    diam, sym = diameter_m(args.cls), args.cls in SYMMETRIC
    for n, fr in enumerate(frames):
        if fr.depth_path is None or not os.path.exists(fr.depth_path):
            print('[fp] missing depth for frame %d, skipping' % fr.idx)
            continue
        rgb = read_rgb(fr.rgb_path)
        depth = read_depth_m(fr.depth_path)
        mask = read_mask(fr.mask_path) if args.mask == 'gt' else pvnet_mask(args.raw, fr.idx)

        pose = None
        torch.cuda.synchronize()
        t0 = time.time()
        if mask.sum() > 0:
            T = est.register(K=fr.K, rgb=rgb, depth=depth, ob_mask=mask, iteration=args.iters)
            pose = np.asarray(T)[:3, :4]
        torch.cuda.synchronize()
        ms = 1000 * (time.time() - t0)

        writer.write(dict(frame=fr.idx, mask_px=int(mask.sum()),
                          **all_errors(pose, fr.pose, pts, fr.K, diam, sym),
                          runtime_ms=ms, **pose_to_cols(pose)))
        if n % 20 == 0:
            print('[fp] %d/%d frame %d  %.0f ms' % (n, len(frames), fr.idx, ms))
    writer.close()
    print('[fp] done ->', out)


if __name__ == '__main__':
    main()
