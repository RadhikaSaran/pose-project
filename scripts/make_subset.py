"""Pick a fixed, random subset of test frames so every method is scored on the SAME frames.

Usage:
    python scripts/make_subset.py --pvnet-root /path/to/clean-pvnet --cls cat --n 200
Writes results/subset.txt (one frame number per line). Use --n 0 for all frames.
"""
import argparse
import os
import sys

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
from pose.linemod import load_test_frames  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--pvnet-root', required=True)
ap.add_argument('--cls', default='cat')
ap.add_argument('--n', type=int, default=200)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()

idx = np.array([f.idx for f in load_test_frames(args.pvnet_root, args.cls)])
if args.n and args.n < len(idx):
    idx = np.sort(np.random.RandomState(args.seed).choice(idx, args.n, replace=False))
out = os.path.join(PROJECT, 'results', 'subset.txt')
os.makedirs(os.path.dirname(out), exist_ok=True)
np.savetxt(out, idx, fmt='%d')
print('%d frames -> %s' % (len(idx), out))
