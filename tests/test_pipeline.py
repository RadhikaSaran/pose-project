"""Synthetic end-to-end test: no dataset or GPU needed.

Builds a fake object, a known pose and a fake PVNet direction field (true
directions + noise + some outliers), then checks that voting -> PnP recovers
the pose. Run:  python tests/test_pipeline.py   (or: pytest tests)
"""
import os
import sys
import tempfile

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.grasp import grasp_error, load_grasp  # noqa: E402
from pose.linemod import LINEMOD_K  # noqa: E402
from pose.metrics import add, all_errors, rotation_error_deg  # noqa: E402
from pose.pnp import project, solve_pnp, solve_pnp_weighted  # noqa: E402
from pose.results import CsvWriter, pose_to_cols, read_poses  # noqa: E402
from pose.voting import vertex_from_network, vote_keypoints  # noqa: E402

H, W = 480, 640
K = LINEMOD_K


def make_scene(noise_deg=5.0, outlier_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-0.06, 0.06, (2000, 3))                     # ~12 cm object
    kp3d = np.concatenate([rng.uniform(-0.05, 0.05, (8, 3)), [[0, 0, 0]]])
    R, _ = cv2.Rodrigues(np.array([0.4, -0.7, 0.2]))
    pose = np.concatenate([R, [[0.03], [-0.02], [0.7]]], 1)
    kp2d = project(kp3d, K, pose)

    # object mask = pixels covered by the projected model points (dilated)
    uv = np.round(project(pts, K, pose)).astype(int)
    mask = np.zeros((H, W), np.uint8)
    mask[np.clip(uv[:, 1], 0, H - 1), np.clip(uv[:, 0], 0, W - 1)] = 1
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8)).astype(bool)

    ys, xs = np.mgrid[0:H, 0:W]
    pix = np.stack([xs, ys], -1).astype(np.float64)
    vertex = np.zeros((H, W, 9, 2))
    for k in range(9):
        d = kp2d[k] - pix
        ang = np.arctan2(d[..., 1], d[..., 0]) + np.radians(noise_deg) * rng.standard_normal((H, W))
        bad = rng.random((H, W)) < outlier_frac
        ang[bad] = rng.uniform(-np.pi, np.pi, bad.sum())
        vertex[..., k, 0], vertex[..., k, 1] = np.cos(ang), np.sin(ang)
    return pts, kp3d, pose, kp2d, mask, vertex


def test_voting_and_pnp():
    pts, kp3d, pose, kp2d_gt, mask, vertex = make_scene()
    kp2d, ratios, means, covs = vote_keypoints(mask, vertex, return_dist=True)
    err_px = np.linalg.norm(kp2d - kp2d_gt, axis=1)
    print('keypoint error px: mean %.2f max %.2f, inlier ratio %.2f' % (err_px.mean(), err_px.max(), ratios.mean()))
    assert err_px.mean() < 1.5, err_px

    est = solve_pnp(kp3d, kp2d, K)
    e = all_errors(est, pose, pts, K, diameter=0.15)
    print('pose: rot %.2f deg, trans %.2f cm, ADD %.1f mm, 2D %.2f px'
          % (e['rot_err_deg'], e['trans_err_cm'], 1000 * e['add_m'], e['proj2d_px']))
    assert e['add_ok'] and e['proj2d_ok']
    assert e['trans_err_cm'] < 0.3, 'voting is biased (keypoints shrink/grow -> depth error)'

    est_w = solve_pnp_weighted(kp3d, kp2d, covs, K)
    e_w = all_errors(est_w, pose, pts, K, diameter=0.15)
    print('weighted PnP: rot %.2f deg, trans %.2f cm' % (e_w['rot_err_deg'], e_w['trans_err_cm']))
    assert e_w['add_ok']


def test_vertex_layout():
    """Network channels are x0,y0,x1,y1,... -> (H,W,K,2)."""
    chw = np.arange(4 * 2 * 3, dtype=float).reshape(4, 2, 3)     # K=2, H=2, W=3
    hwk2 = vertex_from_network(chw)
    assert hwk2.shape == (2, 3, 2, 2)
    assert hwk2[1, 2, 1, 0] == chw[2, 1, 2] and hwk2[1, 2, 1, 1] == chw[3, 1, 2]


def test_metrics_and_io():
    pts, kp3d, pose, *_ = make_scene()
    assert rotation_error_deg(pose[:, :3], pose[:, :3]) < 1e-3
    assert add(pose, pose, pts) < 1e-12
    R90, _ = cv2.Rodrigues(np.array([0, 0, np.pi / 2]))
    assert abs(rotation_error_deg(R90 @ pose[:, :3], pose[:, :3]) - 90) < 1e-6

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'x.csv')
        w = CsvWriter(p)
        w.write(dict(frame=7, **pose_to_cols(pose)))
        w.write(dict(frame=8, **pose_to_cols(None)))
        w.close()
        back = read_poses(p)
        assert np.allclose(back[7], pose) and back[8] is None

    T, g = load_grasp(os.path.join(PROJECT, 'configs', 'grasp_cat.json'), pts)
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3))
    assert grasp_error(pose, pose, T) == (0.0, 0.0)


if __name__ == '__main__':
    test_vertex_layout()
    test_metrics_and_io()
    test_voting_and_pnp()
    print('ALL TESTS PASSED')
