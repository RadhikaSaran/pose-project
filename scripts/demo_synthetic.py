"""See every step of the pipeline on a FAKE scene (no dataset, no GPU needed).

A colored box stands in for the cat. We draw it into a fake photo at a known
pose, fake what PVNet's network would output (object pixels + noisy arrows),
then run the REAL voting, PnP, metrics and grasp code from this project.

    python scripts/demo_synthetic.py

Writes demo_output/1_pipeline_steps.png and demo_output/2_pose_error_vs_grasp.png
"""
import os
import sys

import cv2
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from pose.grasp import draw_gripper, grasp_error, lateral_error_mm  # noqa: E402
from pose.linemod import LINEMOD_K as K  # noqa: E402
from pose.metrics import all_errors  # noqa: E402
from pose.pnp import project, solve_pnp  # noqa: E402
from pose.viz import BOX_EDGES  # noqa: E402
from pose.voting import vote_keypoints  # noqa: E402

H, W = 480, 640
HALF = np.array([0.04, 0.025, 0.05])          # box: 8 x 5 x 10 cm
OUT = os.path.join(PROJECT, 'demo_output')
FACE_COLORS = {(0, 1): (220, 80, 60), (0, -1): (150, 50, 40), (1, 1): (70, 160, 90),
               (1, -1): (40, 100, 60), (2, 1): (70, 120, 220), (2, -1): (40, 70, 140)}
GREEN, RED, YELLOW = (0, 200, 0), (235, 40, 40), (255, 215, 0)

# grasp: grab the box around its middle, coming down from the top, fingers closing across the 8 cm side
T_GRASP = np.eye(4)
T_GRASP[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)   # x=closing, z=approach (down)
OPENING, FINGER = 0.10, 0.07                  # 10 cm open, 7 cm fingers
TOL_LATERAL_MM = (OPENING - 2 * HALF[0]) * 1000 / 2   # 10 mm of slack on each side
TOL_ANGLE_DEG = 15.0


def box_corners():
    return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * HALF


def surface_points(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, (n, 3))
    ax = rng.integers(0, 3, n)
    pts[np.arange(n), ax] = np.sign(rng.uniform(-1, 1, n))
    return pts * HALF


def farthest_point_sampling(pts, k):
    idx = [int(np.argmax(np.linalg.norm(pts, axis=1)))]
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[idx[-1]], axis=1))
    return pts[idx]


def render(pose):
    """Fake photo: shaded box on a wooden-ish table. Returns RGB image and object mask."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (196, 170, 135)
    yy = np.arange(H)[:, None]
    img = (img * (0.85 + 0.15 * yy / H)[..., None]).astype(np.uint8)
    mask = np.zeros((H, W), np.uint8)
    R, t = pose[:, :3], pose[:, 3]
    faces = []
    for axis in range(3):
        for sgn in (1, -1):
            n = np.zeros(3)
            n[axis] = sgn
            u, v = [a for a in range(3) if a != axis]
            quad = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u], p[v] = sgn, a, b
                quad.append(p * HALF)
            quad = np.array(quad)
            cam_c = R @ quad.mean(0) + t
            cam_n = R @ n
            if cam_n @ cam_c < 0:                       # facing the camera
                shade = 0.55 + 0.45 * abs(cam_n @ (cam_c / np.linalg.norm(cam_c)))
                faces.append((cam_c[2], quad, np.array(FACE_COLORS[(axis, sgn)]) * shade))
    for _, quad, col in sorted(faces, key=lambda f: -f[0]):
        poly = np.round(project(quad, K, pose)).astype(np.int32)
        cv2.fillPoly(img, [poly], tuple(int(c) for c in col), cv2.LINE_AA)
        cv2.fillPoly(mask, [poly], 1)
        cv2.polylines(img, [poly], True, (30, 30, 30), 1, cv2.LINE_AA)
    return img, mask.astype(bool)


def fake_network_arrows(mask, kp2d, noise_deg=8.0, outliers=0.15, seed=0):
    """What PVNet's network outputs: at each object pixel, an arrow toward each keypoint (noisy)."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:H, 0:W]
    pix = np.stack([xs, ys], -1).astype(float)
    vert = np.zeros((H, W, len(kp2d), 2))
    for k, kp in enumerate(kp2d):
        d = kp - pix
        ang = np.arctan2(d[..., 1], d[..., 0]) + np.radians(noise_deg) * rng.standard_normal((H, W))
        bad = rng.random((H, W)) < outliers
        ang[bad] = rng.uniform(-np.pi, np.pi, bad.sum())
        vert[..., k, 0], vert[..., k, 1] = np.cos(ang), np.sin(ang)
    return vert


def draw_wire(img, pose, color, th=2):
    uv = project(box_corners(), K, pose)
    for a, b in BOX_EDGES:
        cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), color, th, cv2.LINE_AA)


def dot(img, uv, color, r=5):
    cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), r, (0, 0, 0), 1, cv2.LINE_AA)


def crop_box(mask, margin=95):
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    s = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + margin
    x0, y0 = int(max(cx - s, 0)), int(max(cy - s, 0))
    x1, y1 = int(min(cx + s, W)), int(min(cy + s, H))
    return x0, y0, x1, y1


def panel(img, crop, title, lines, size=430):
    x0, y0, x1, y1 = crop
    p = cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    head = np.full((78, size, 3), 255, np.uint8)
    cv2.putText(head, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    for i, ln in enumerate(lines):
        cv2.putText(head, ln, (10, 50 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
    out = np.concatenate([head, p], 0)
    return cv2.copyMakeBorder(out, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def grid(panels, cols):
    rows = [np.concatenate(panels[i:i + cols], 1) for i in range(0, len(panels), cols)]
    return np.concatenate(rows, 0)


def save(name, img):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    cv2.imwrite(path, img[:, :, ::-1])
    print('wrote', path)


def main():
    R, _ = cv2.Rodrigues(np.array([2.1, -0.5, 0.35]))
    pose_gt = np.concatenate([R, [[0.0], [0.01], [0.55]]], 1)
    surf = surface_points()
    kp3d = np.concatenate([farthest_point_sampling(surf, 8), [[0, 0, 0]]])
    kp2d_gt = project(kp3d, K, pose_gt)

    photo, mask = render(pose_gt)
    crop = crop_box(mask)
    vert = fake_network_arrows(mask, kp2d_gt)

    kp2d, ratios = vote_keypoints(mask, vert)
    pose_est = solve_pnp(kp3d, kp2d, K)
    err = all_errors(pose_est, pose_gt, surf, K, diameter=2 * np.linalg.norm(HALF))
    gpos, gang = grasp_error(pose_est, pose_gt, T_GRASP)

    panels = []
    panels.append(panel(photo, crop, '1. The photo (input)',
                        ['One RGB image. The computer only sees pixels.']))

    p2 = photo.copy()
    p2[mask] = (0.45 * p2[mask] + 0.55 * np.array([255, 0, 255])).astype(np.uint8)
    panels.append(panel(p2, crop, '2a. Network: finds the object',
                        ['PVNet (pretrained) paints the object pixels.']))

    k = 3
    p3 = photo.copy()
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys, xs):
        if y % 11 == 0 and x % 11 == 0:
            v = vert[y, x, k]
            cv2.arrowedLine(p3, (int(x), int(y)), (int(x + 9 * v[0]), int(y + 9 * v[1])), YELLOW, 1,
                            cv2.LINE_AA, tipLength=0.4)
    dot(p3, kp2d_gt[k], GREEN, 7)
    panels.append(panel(p3, crop, '2b. Network: arrows to keypoint #4',
                        ['Every object pixel points at where it thinks', 'keypoint #4 is (green). Some are wrong.']))

    p4 = photo.copy()
    for i in range(9):
        dot(p4, kp2d_gt[i], GREEN, 7)
        dot(p4, kp2d[i], RED, 4)
    panels.append(panel(p4, crop, '3. YOUR CODE: voting',
                        ['Where most arrows agree = keypoint.', 'red = voted   green = true (%.1f px off)'
                         % np.linalg.norm(kp2d - kp2d_gt, axis=1).mean()]))

    p5 = photo.copy()
    draw_wire(p5, pose_gt, GREEN, 3)
    draw_wire(p5, pose_est, RED, 1)
    panels.append(panel(p5, crop, '4. YOUR CODE: PnP -> 3D pose',
                        ['9 dots + 3D model = where & how it is turned.', 'off by %.1f deg, %.1f cm'
                         % (err['rot_err_deg'], err['trans_err_cm'])]))

    p6 = photo.copy()
    draw_gripper(p6, pose_gt, T_GRASP, K, OPENING, FINGER, GREEN, 3)
    draw_gripper(p6, pose_est, T_GRASP, K, OPENING, FINGER, RED, 2)
    panels.append(panel(p6, crop, '5. Grasp demo',
                        ['Gripper placed using the pose. green = ideal', 'red = from estimate (%.0f mm, %.0f deg off)'
                         % (gpos, gang)]))
    save('1_pipeline_steps.png', grid(panels, 3))

    # ---- what bigger pose errors do to the grasp ----
    cases = [(2, 0.003, 'small error'), (6, 0.007, 'medium error'), (22, 0.03, 'large error')]
    panels = []
    for deg, shift, name in cases:
        dR, _ = cv2.Rodrigues(np.radians(deg) * np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5]))
        bad = pose_gt.copy()
        bad[:, :3] = dR @ pose_gt[:, :3]
        bad[:, 3] = pose_gt[:, 3] + shift * np.array([0.8, -0.6, 0.0])
        pos, ang = grasp_error(bad, pose_gt, T_GRASP)
        lat = lateral_error_mm(bad, pose_gt, T_GRASP)
        ok = lat < TOL_LATERAL_MM and ang < TOL_ANGLE_DEG
        img = photo.copy()
        draw_wire(img, bad, RED, 1)
        draw_gripper(img, pose_gt, T_GRASP, K, OPENING, FINGER, GREEN, 3)
        draw_gripper(img, bad, T_GRASP, K, OPENING, FINGER, RED, 2)
        panels.append(panel(img, crop, '%s: %s' % (name, 'WOULD GRAB IT' if ok else 'WOULD MISS'),
                            ['pose off by %d deg and %.1f cm' % (deg, 100 * shift),
                             'fingers off by %.0f mm sideways (slack %.0f mm)' % (lat, TOL_LATERAL_MM)]))
    save('2_pose_error_vs_grasp.png', grid(panels, 3))


if __name__ == '__main__':
    main()
