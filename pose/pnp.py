"""2D-3D correspondences -> object pose."""
import cv2
import numpy as np


def solve_pnp(kp3d, kp2d, K, refine=True):
    """EPnP initialization + Levenberg-Marquardt refinement.

    kp3d: Nx3 object-frame keypoints (meters); kp2d: Nx2 pixels; K: 3x3.
    Returns a 3x4 [R|t] (t in meters), or None if it fails.
    """
    good = np.isfinite(kp2d).all(1)
    if good.sum() < 4:
        return None
    obj = kp3d[good].astype(np.float64).reshape(-1, 1, 3)
    img = kp2d[good].astype(np.float64).reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    if refine:
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    return np.concatenate([R, tvec.reshape(3, 1)], 1)


def solve_pnp_weighted(kp3d, kp2d, covs, K, iters=10):
    """Uncertainty-weighted PnP (a simple stand-in for PVNet's uncertainty PnP).

    Minimizes sum_k r_k^T Sigma_k^-1 r_k over pose, where r_k is the reprojection
    residual of keypoint k and Sigma_k its voting covariance. Uses Gauss-Newton
    on (rvec, tvec) with a numeric Jacobian, starting from plain EPnP.
    """
    pose = solve_pnp(kp3d, kp2d, K)
    if pose is None:
        return None
    rvec = cv2.Rodrigues(pose[:, :3])[0].ravel()
    tvec = pose[:, 3].copy()
    # whitening matrices W_k with W_k^T W_k = Sigma_k^-1
    Ws = []
    for c in covs:
        c = c + np.eye(2) * 1e-2
        Ws.append(np.linalg.cholesky(np.linalg.inv(c)).T)
    Ws = np.stack(Ws)

    def residual(x):
        proj, _ = cv2.projectPoints(kp3d, x[:3], x[3:], K, None)
        r = proj.reshape(-1, 2) - kp2d
        return np.einsum('kij,kj->ki', Ws, r).ravel()

    x = np.concatenate([rvec, tvec])
    for _ in range(iters):
        r0 = residual(x)
        J = np.zeros((len(r0), 6))
        for d in range(6):
            dx = np.zeros(6)
            dx[d] = 1e-6
            J[:, d] = (residual(x + dx) - r0) / 1e-6
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        x = x + step
        if np.linalg.norm(step) < 1e-10:
            break
    R, _ = cv2.Rodrigues(x[:3])
    return np.concatenate([R, x[3:].reshape(3, 1)], 1)


def project(pts, K, pose):
    """Project Nx3 object points with a 3x4 pose -> Nx2 pixels."""
    cam = pts @ pose[:, :3].T + pose[:, 3]
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:3]


def to4x4(pose):
    T = np.eye(4)
    T[:3, :4] = pose[:3, :4]
    return T
