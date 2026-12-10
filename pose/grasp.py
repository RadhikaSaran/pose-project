"""A predefined grasp on the object, carried into the image by a pose.

The grasp is a 4x4 transform T_obj_grasp in the OBJECT frame:
    origin  = point between the fingertips (the "TCP")
    +z axis = approach direction (gripper moves along +z to reach the object)
    +x axis = finger closing direction
It is defined once in configs/grasp_cat.json. Under a camera pose T_cam_obj,
the gripper sits at T_cam_grasp = T_cam_obj @ T_obj_grasp.
"""
import json

import cv2
import numpy as np

from .pnp import to4x4


def _orthonormal_frame(approach, closing):
    z = np.asarray(approach, float)
    z /= np.linalg.norm(z)
    x = np.asarray(closing, float)
    x = x - z * (x @ z)                     # make closing perpendicular to approach
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def load_grasp(path, model_pts=None):
    """Read the grasp JSON -> (T_obj_grasp 4x4, params dict)."""
    with open(path) as f:
        g = json.load(f)
    pos = g.get('position_m')
    if pos is None:
        if model_pts is None:
            raise ValueError('position_m is null: pass model points to use the bbox center')
        pos = (model_pts.min(0) + model_pts.max(0)) / 2.0
    T = np.eye(4)
    T[:3, :3] = _orthonormal_frame(g['approach_axis'], g['closing_axis'])
    T[:3, 3] = np.asarray(pos, float)
    return T, g


def gripper_wireframe(opening_m, finger_len_m, palm_depth_m=0.03):
    """Line segments (Mx2x3) of a simple parallel-jaw gripper in the grasp frame."""
    w = opening_m / 2.0
    L = finger_len_m
    segs = [
        [[-w, 0, -L], [-w, 0, 0]],          # left finger (tip at z=0)
        [[w, 0, -L], [w, 0, 0]],            # right finger
        [[-w, 0, -L], [w, 0, -L]],          # palm
        [[0, 0, -L], [0, 0, -L - palm_depth_m]],  # wrist
    ]
    return np.array(segs, float)


def grasp_in_camera(pose_3x4, T_obj_grasp):
    return to4x4(pose_3x4) @ T_obj_grasp


def grasp_error(pose, pose_gt, T_obj_grasp):
    """Position error (mm) of the grasp point and angle error (deg) of the approach axis."""
    A = grasp_in_camera(pose, T_obj_grasp)
    B = grasp_in_camera(pose_gt, T_obj_grasp)
    pos_mm = 1000.0 * np.linalg.norm(A[:3, 3] - B[:3, 3])
    c = np.clip(A[:3, 2] @ B[:3, 2], -1.0, 1.0)
    return float(pos_mm), float(np.degrees(np.arccos(c)))


def lateral_error_mm(pose, pose_gt, T_obj_grasp):
    """Grasp-point offset along the closing axis (what decides if fingers miss)."""
    A = grasp_in_camera(pose, T_obj_grasp)
    B = grasp_in_camera(pose_gt, T_obj_grasp)
    return float(1000.0 * abs((A[:3, 3] - B[:3, 3]) @ B[:3, 0]))


def draw_gripper(img, pose, T_obj_grasp, K, opening_m, finger_len_m, color, thickness=2):
    """Draw the gripper wireframe + TCP dot onto an RGB image (in place)."""
    T = grasp_in_camera(pose, T_obj_grasp)
    segs = gripper_wireframe(opening_m, finger_len_m)
    pts = segs.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    uv = pts @ K.T
    uv = (uv[:, :2] / uv[:, 2:3]).reshape(-1, 2, 2)
    for a, b in uv:
        cv2.line(img, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b),
                 color, thickness, cv2.LINE_AA)
    tcp = K @ T[:3, 3]
    cv2.circle(img, (int(round(tcp[0] / tcp[2])), int(round(tcp[1] / tcp[2]))), 4, color, -1,
               cv2.LINE_AA)
    return img
