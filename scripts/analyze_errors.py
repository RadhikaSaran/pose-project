"""Error analysis for the report (runs on any machine, from the result CSVs).

1. Where is the translation error?  Splits it into depth (along the camera's viewing
   ray) and sideways, and measures the scale bias  s = t_z(est) / t_z(true) - 1.
   For a pinhole camera an object that looks s% bigger is estimated s% closer.
2. How sensitive is ADD-0.1d to a small depth bias?  Rescales each estimated translation
   by (1 + c) along its viewing ray and recomputes ADD accuracy for a range of c.
   (A sensitivity analysis on the test set, NOT a correction method.)
3. Does ADD predict grasp success?  2x2 table ADD-correct vs grasp-success, and the grasp
   success rate as a function of the gripper's clearance (slack per side).

Usage:
    python scripts/analyze_errors.py --pvnet-root ... --res "pvnet_results (1)/results"
Writes <res>/analysis.md and <res>/fig_*.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
from pose.linemod import diameter_m, load_model_points, load_test_frames  # noqa: E402
from pose.results import row_to_pose  # noqa: E402

LABEL = {'pvnet_ours': 'distance-weighted refinement',
         'pvnet_ours_unweighted': 'unweighted refinement',
         'pvnet_ours_weighted': 'weighted refinement + weighted PnP',
         'pvnet_ours_demo': 'demo checkpoint (not fine-tuned)'}


def load(res, name, frames):
    p = os.path.join(res, name + '.csv')
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    return d[d['frame'].isin(frames)] if frames is not None else d


def add_m(P, G, pts):
    a = pts @ P[:, :3].T + P[:, 3]
    b = pts @ G[:, :3].T + G[:, 3]
    return np.linalg.norm(a - b, axis=1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pvnet-root', required=True)
    ap.add_argument('--cls', default='cat')
    ap.add_argument('--res', default=os.path.join(PROJECT, 'results'))
    ap.add_argument('--grasp-config', default=os.path.join(PROJECT, 'configs', 'grasp_cat.json'))
    args = ap.parse_args()
    res = args.res

    frames = {f.idx: f for f in load_test_frames(args.pvnet_root, args.cls)}
    pts = load_model_points(args.pvnet_root, args.cls)
    pts = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 2000), replace=False)]
    diam = diameter_m(args.cls)
    subset = set(np.loadtxt(os.path.join(res, 'subset.txt'), dtype=int).ravel().tolist())
    out = ['# Error analysis (LINEMOD %s)\n' % args.cls]

    # ---- 1. depth vs sideways error, scale bias
    out.append('## 1. Where the translation error is (200-frame ablation subset)\n')
    out.append('| variant | ADD-0.1d (%) | depth err mean (cm) | depth err median (cm) | sideways err median (cm) '
               '| share of error that is depth (%) | scale bias median (%) |')
    out.append('|---|---|---|---|---|---|---|')
    depth = {}
    for name in ['pvnet_ours', 'pvnet_ours_unweighted', 'pvnet_ours_weighted', 'pvnet_ours_demo']:
        d = load(res, name, subset)
        if d is None:
            continue
        dz, dxy, sc, share = [], [], [], []
        for _, r in d.iterrows():
            P, G = row_to_pose(r), frames[int(r['frame'])].pose
            e = P[:, 3] - G[:, 3]
            ray = G[:, 3] / np.linalg.norm(G[:, 3])
            along = e @ ray
            side = np.linalg.norm(e - along * ray)
            dz.append(100 * along)
            dxy.append(100 * side)
            sc.append(100 * (np.linalg.norm(P[:, 3]) / np.linalg.norm(G[:, 3]) - 1))
            share.append(along ** 2 / max(e @ e, 1e-12))
        depth[name] = np.array(dz)
        out.append('| %s | %.1f | %+.2f | %+.2f | %.2f | %.0f | %+.2f |' % (
            LABEL[name], 100 * d['add_ok'].astype(bool).mean(), np.mean(dz), np.median(dz),
            np.median(dxy), 100 * np.mean(share), np.median(sc)))
    out.append('\nNegative depth error = object estimated closer than it is (keypoints spread too far apart).\n')

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    bins = np.linspace(-6, 4, 61)
    for name in ['pvnet_ours', 'pvnet_ours_unweighted']:
        if name in depth:
            ax.hist(depth[name], bins=bins, alpha=0.55, label=LABEL[name])
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('depth error (cm), negative = too close')
    ax.set_ylabel('test images')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(res, 'fig_depth_error.png'), dpi=200)
    plt.close(fig)

    # ---- 2. ADD sensitivity to a depth (scale) bias, all test frames
    out.append('## 2. ADD-0.1d accuracy if every estimated distance were scaled by (1 + c)\n')
    cs = np.linspace(-0.01, 0.03, 41)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for name, use_subset in [('pvnet_ours', False), ('pvnet_ours_unweighted', True)]:
        d = load(res, name, subset if use_subset else None)
        if d is None:
            continue
        poses = [(row_to_pose(r), frames[int(r['frame'])].pose) for _, r in d.iterrows()]
        acc = []
        for c in cs:
            ok = 0
            for P, G in poses:
                Q = P.copy()
                Q[:, 3] = P[:, 3] * (1 + c)
                ok += add_m(Q, G, pts) < 0.1 * diam
            acc.append(100 * ok / len(poses))
        acc = np.array(acc)
        best = cs[np.argmax(acc)]
        out.append('- %s (%d frames): ADD %.1f%% as estimated; max %.1f%% at c = %+.1f%%; %.1f%% at c = +1%%' % (
            LABEL[name], len(poses), acc[np.argmin(abs(cs))], acc.max(), 100 * best, acc[np.argmin(abs(cs - 0.01))]))
        ax.plot(100 * cs, acc, label='%s (%d img)' % (LABEL[name], len(poses)))
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('distance rescaled by c (%)')
    ax.set_ylabel('ADD-0.1d accuracy (%)')
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(res, 'fig_add_vs_depth_scale.png'), dpi=200)
    plt.close(fig)
    out.append('\nThis uses the test set, so it shows sensitivity only; it is not a tuned correction.\n')

    # ---- 3. grasp vs ADD
    g = pd.read_csv(os.path.join(res, 'grasp_errors.csv'))
    m = pd.read_csv(os.path.join(res, 'pvnet_ours.csv'))[['frame', 'add_ok', 'add_m', 'proj2d_ok']]
    g = g.merge(m, on='frame')
    with open(args.grasp_config) as f:
        cfg = json.load(f)
    tol = cfg['success_tolerance']
    slack, tilt = tol['lateral_mm'], tol['approach_deg']
    g['grasp_ok'] = (g['grasp_lateral_mm'] < slack) & (g['approach_err_deg'] < tilt)
    a = g['add_ok'].astype(bool)
    s = g['grasp_ok']
    out.append('## 3. Does ADD predict grasp success? (all %d test images, slack %.1f mm, tilt %.0f deg)\n' % (
        len(g), slack, tilt))
    out.append('| | grasp succeeds | grasp fails |')
    out.append('|---|---|---|')
    out.append('| ADD correct | %d | %d |' % ((a & s).sum(), (a & ~s).sum()))
    out.append('| ADD wrong | %d | %d |' % ((~a & s).sum(), (~a & ~s).sum()))
    out.append('\nOf the %d poses ADD rejects, %.1f%% still give a successful grasp.\n' % (
        (~a).sum(), 100 * (s & ~a).sum() / max((~a).sum(), 1)))

    slacks = np.linspace(0, 45, 91)
    rate = [100 * ((g['grasp_lateral_mm'] < x) & (g['approach_err_deg'] < tilt)).mean() for x in slacks]
    rows = []
    for x in (2.5, 5, 10, 15, 20, 42.5):
        rows.append('| %.1f | %.1f |' % (x, 100 * ((g['grasp_lateral_mm'] < x) & (g['approach_err_deg'] < tilt)).mean()))
    out.append('| slack per side (mm) | grasp success (%) |')
    out.append('|---|---|')
    out += rows
    out.append('\nFor reference: ADD-0.1d accuracy %.1f%%, 2D projection %.1f%%. Median lateral error %.1f mm, '
               'median approach tilt %.2f deg.\n' % (100 * a.mean(), 100 * g['proj2d_ok'].astype(bool).mean(),
                                                    g['grasp_lateral_mm'].median(), g['approach_err_deg'].median()))
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(slacks, rate, label='grasp success')
    ax.axhline(100 * a.mean(), color='C1', ls='--', label='ADD-0.1d accuracy')
    ax.axvline(slack, color='k', lw=0.8, ls=':')
    ax.text(slack - 1, 5, 'SO-101 + cat', rotation=90, ha='right', fontsize=7)
    ax.set_xlabel('gripper clearance per side (mm)')
    ax.set_ylabel('test images (%)')
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(res, 'fig_grasp_vs_slack.png'), dpi=200)
    plt.close(fig)

    text = '\n'.join(out)
    with open(os.path.join(res, 'analysis.md'), 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
