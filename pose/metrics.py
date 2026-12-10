"""Pose error metrics. Poses are 3x4 [R|t] with t in meters."""
import numpy as np

from .pnp import project


def rotation_error_deg(R, R_gt):
    """Geodesic angle between two rotations."""
    c = (np.trace(R.T @ R_gt) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def translation_error_cm(t, t_gt):
    return float(100.0 * np.linalg.norm(np.asarray(t) - np.asarray(t_gt)))


def add(pose, pose_gt, pts):
    """ADD: mean distance (m) between model points under the two poses."""
    a = pts @ pose[:, :3].T + pose[:, 3]
    b = pts @ pose_gt[:, :3].T + pose_gt[:, 3]
    return float(np.linalg.norm(a - b, axis=1).mean())


def adds(pose, pose_gt, pts, chunk=2048):
    """ADD-S (symmetric objects): mean closest-point distance (m)."""
    a = pts @ pose[:, :3].T + pose[:, 3]
    b = pts @ pose_gt[:, :3].T + pose_gt[:, 3]
    try:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(a).query(b)
        return float(d.mean())
    except ImportError:
        out = []
        for s in range(0, len(b), chunk):
            dd = np.linalg.norm(b[s:s + chunk, None] - a[None], axis=2)
            out.append(dd.min(1))
        return float(np.concatenate(out).mean())


def proj2d(pose, pose_gt, pts, K):
    """Mean 2D reprojection distance (px) of model points."""
    return float(np.linalg.norm(project(pts, K, pose) - project(pts, K, pose_gt), axis=1).mean())


def all_errors(pose, pose_gt, pts, K, diameter, symmetric=False):
    """Everything we report per frame, as a dict (NaNs if pose is None)."""
    if pose is None:
        nan = float('nan')
        return dict(rot_err_deg=nan, trans_err_cm=nan, add_m=nan, proj2d_px=nan,
                    add_ok=False, proj2d_ok=False, cm5deg5_ok=False)
    r = rotation_error_deg(pose[:, :3], pose_gt[:, :3])
    t = translation_error_cm(pose[:, 3], pose_gt[:, 3])
    a = adds(pose, pose_gt, pts) if symmetric else add(pose, pose_gt, pts)
    p = proj2d(pose, pose_gt, pts, K)
    return dict(rot_err_deg=r, trans_err_cm=t, add_m=a, proj2d_px=p,
                add_ok=bool(a < 0.1 * diameter), proj2d_ok=bool(p < 5.0),
                cm5deg5_ok=bool(r < 5.0 and t < 5.0))
