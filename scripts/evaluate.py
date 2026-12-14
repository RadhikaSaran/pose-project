"""STEP 5 (any machine): results table + plots from the per-frame CSVs.

Compares only frames present in EVERY method's CSV (and in --subset if given),
so the comparison is always on the same frames.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --methods pvnet_ours pvnet_ours_weighted --published cat
    python scripts/evaluate.py --methods pvnet_ours pvnet_ours_demo --subset results/subset.txt --out ablation
Writes results/<out>.md, results/<out>.csv, results/<out>_cdf_*.png
(with --published: also results/<out>_vs_published.md, our numbers next to the papers')
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJECT, 'results')

LABELS = {
    'pvnet_ours': 'PVNet + my voting',
    'pvnet_ours_weighted': 'PVNet + my voting + weighted PnP',
    'pvnet_ours_unweighted': 'PVNet + my voting (unweighted refinement)',
    'pvnet_ours_demo': 'PVNet demo checkpoint (not fine-tuned) + my voting',
    'pvnet_ours_calibrated': 'PVNet + my voting + scale calibration',
    'pvnet_ours_noblob': 'PVNet + my voting (no blob filter)',
    'pvnet_official': 'PVNet (official voting)',
    'foundationpose_gt': 'FoundationPose (GT mask)',
    'foundationpose_pvnet': 'FoundationPose (PVNet mask)',
}


def summarize(df):
    ok = df['rot_err_deg'].notna()
    s = {
        'frames': len(df),
        'failed': int((~ok).sum()),
        'ADD-0.1d acc (%)': 100 * df['add_ok'].astype(bool).mean(),
        '2D proj <5px acc (%)': 100 * df['proj2d_ok'].astype(bool).mean(),
        '5cm5deg acc (%)': 100 * df['cm5deg5_ok'].astype(bool).mean(),
        'rot err mean (deg)': df.loc[ok, 'rot_err_deg'].mean(),
        'rot err median (deg)': df.loc[ok, 'rot_err_deg'].median(),
        'trans err mean (cm)': df.loc[ok, 'trans_err_cm'].mean(),
        'trans err median (cm)': df.loc[ok, 'trans_err_cm'].median(),
        'ADD median (mm)': 1000 * df.loc[ok, 'add_m'].median(),
    }
    if 'runtime_ms' in df:
        s['runtime median (ms)'] = df['runtime_ms'].median()
    if 'mask_iou' in df:
        s['mask IoU median'] = df['mask_iou'].median()
    return s


def to_markdown(df):
    cols = ['method'] + [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for name, row in df.iterrows():
        lines.append('| ' + ' | '.join([str(name)] + ['%g' % v for v in row.values]) + ' |')
    return '\n'.join(lines)


def cdf(ax, values, label):
    v = np.sort(values[np.isfinite(values)])
    ax.plot(v, np.arange(1, len(v) + 1) / max(len(values), 1), label=label)


def compare_published(table, cls, n_frames, out):
    """Our measured accuracies next to the numbers reported in the papers."""
    with open(os.path.join(PROJECT, 'configs', 'published_linemod.json')) as f:
        pub = json.load(f).get(cls, [])
    cols = ['ADD-0.1d acc (%)', '2D proj <5px acc (%)']
    fmt = lambda v: '-' if v is None or (isinstance(v, float) and np.isnan(v)) else '%.1f' % v
    lines = ['| method | input | source | ' + ' | '.join(cols) + ' |', '|---|---|---|' + '---|' * len(cols)]
    for name, row in table.iterrows():
        lines.append('| %s | RGB | measured here, %d test frames | %s |' % (
            name, n_frames, ' | '.join(fmt(row[c]) for c in cols)))
    notes = []
    for i, p in enumerate(pub, 1):
        lines.append('| %s [%d] | %s | published | %s |' % (
            p['method'], i, p['input'], ' | '.join(fmt(p.get(c)) for c in cols)))
        notes.append('[%d] %s. Protocol: %s' % (i, p['source'], p['protocol']))
    text = '\n'.join(lines) + '\n\n' + '\n\n'.join(notes) + '\n'
    with open(os.path.join(RES, out + '_vs_published.md'), 'w') as f:
        f.write(text)
    print('\nCompared with published results:\n' + text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', nargs='*', default=None)
    ap.add_argument('--subset', default=None, help='frame list (e.g. results/subset.txt) to restrict to')
    ap.add_argument('--out', default='summary', help='output name inside results/')
    ap.add_argument('--published', default=None, metavar='CLS',
                    help='add the published numbers for this object from configs/published_linemod.json')
    args = ap.parse_args()

    names = args.methods or [os.path.basename(p)[:-4] for p in sorted(glob.glob(os.path.join(RES, '*.csv')))
                             if os.path.basename(p)[:-4] in LABELS]
    dfs = {n: pd.read_csv(os.path.join(RES, n + '.csv')) for n in names}
    if not dfs:
        raise SystemExit('No result CSVs found in ' + RES)

    common = set.intersection(*[set(d['frame']) for d in dfs.values()])
    if args.subset:
        common &= set(np.loadtxt(args.subset, dtype=int).ravel().tolist())
    print('Comparing %d methods on %d common frames' % (len(dfs), len(common)))
    dfs = {n: d[d['frame'].isin(common)].sort_values('frame') for n, d in dfs.items()}

    table = pd.DataFrame({LABELS.get(n, n): summarize(d) for n, d in dfs.items()}).T
    table.to_csv(os.path.join(RES, args.out + '.csv'))
    with open(os.path.join(RES, args.out + '.md'), 'w') as f:
        f.write('Evaluated on %d common frames.\n\n' % len(common))
        f.write(to_markdown(table.round(2)) + '\n')
    print(table.round(2).to_string())
    if args.published:
        compare_published(table, args.published, len(common), args.out)

    for col, xlabel, fname, xmax in [('rot_err_deg', 'rotation error (deg)', 'cdf_rotation.png', 20),
                                     ('trans_err_cm', 'translation error (cm)', 'cdf_translation.png', 5),
                                     ('add_m', 'ADD (m)', 'cdf_add.png', None)]:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for n, d in dfs.items():
            cdf(ax, d[col].to_numpy(dtype=float), LABELS.get(n, n))
        ax.set_xlabel(xlabel)
        ax.set_ylabel('fraction of frames')
        if xmax:
            ax.set_xlim(0, xmax)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, fname if args.out == 'summary' else args.out + '_' + fname), dpi=200)
        plt.close(fig)

    kp = os.path.join(RES, 'keypoint_check.csv')
    if os.path.exists(kp):
        k = pd.read_csv(kp)
        print('\nKeypoint check (mean px distance per frame, median over frames):')
        print(k.drop(columns='frame').median().round(2).to_string())
    print('\nWrote %s.md, %s.csv and CDF plots to %s' % (args.out, args.out, RES))


if __name__ == '__main__':
    main()
