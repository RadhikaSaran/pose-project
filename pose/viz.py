"""Drawing helpers (images are RGB uint8)."""
import cv2
import numpy as np

from .pnp import project

BOX_EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7),
             (4, 5), (4, 6), (5, 7), (6, 7)]


def bbox_corners(pts):
    lo, hi = pts.min(0), pts.max(0)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                     for z in (lo[2], hi[2])])


def draw_box(img, pose, corners, K, color, thickness=2):
    uv = project(corners, K, pose)
    for a, b in BOX_EDGES:
        cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)),
                 color, thickness, cv2.LINE_AA)
    return img


def draw_points(img, uv, color, r=3):
    for u, v in uv:
        if np.isfinite(u) and np.isfinite(v):
            cv2.circle(img, (int(round(u)), int(round(v))), r, color, -1, cv2.LINE_AA)
    return img


def put_text(img, text, org=(10, 25), color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    return img


def save_rgb(path, img):
    cv2.imwrite(path, img[:, :, ::-1])
