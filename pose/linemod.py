"""Reading LINEMOD frames as clean-pvnet prepares them.

Layout (inside the clean-pvnet repo, after `python run.py --type linemod cls_type cat`):

    data/linemod/cat/test.json          COCO-style annotations (one per test frame)
    data/linemod/cat/JPEGImages/000123.jpg
    data/linemod/cat/mask/0123.png
    data/linemod/cat/pose/pose123.npy    3x4 [R|t], t in METERS
    data/linemod/cat/cat.ply             object model, METERS
    data/linemod_orig/cat/data/depth123.dpt   raw depth, MILLIMETERS

All paths inside test.json are relative to the clean-pvnet root, so every
function here takes `pvnet_root`.
"""
import json
import os
import re

import numpy as np

# Object diameters in centimeters (from clean-pvnet lib/utils/linemod/linemod_config.py).
DIAMETERS_CM = {
    'cat': 15.2633, 'ape': 9.74298, 'benchvise': 28.6908, 'cam': 17.1593,
    'can': 19.3416, 'driller': 25.9425, 'duck': 10.7131, 'eggbox': 17.6364,
    'glue': 16.4857, 'holepuncher': 14.8204, 'iron': 30.3153, 'lamp': 28.5155,
    'phone': 20.8394,
}
SYMMETRIC = {'eggbox', 'glue'}

LINEMOD_K = np.array([[572.4114, 0., 325.2611],
                      [0., 573.57043, 242.04899],
                      [0., 0., 1.]])


class Frame(object):
    """One annotated test frame."""

    def __init__(self, idx, rgb_path, mask_path, depth_path, K, pose, kp3d):
        self.idx = idx                # LINEMOD frame number (e.g. 123)
        self.rgb_path = rgb_path
        self.mask_path = mask_path
        self.depth_path = depth_path
        self.K = K                    # 3x3
        self.pose = pose              # 3x4 ground truth [R|t], meters
        self.kp3d = kp3d              # 9x3 keypoints in object frame (8 FPS + center), meters

    @property
    def R(self):
        return self.pose[:, :3]

    @property
    def t(self):
        return self.pose[:, 3]


def _frame_idx(path):
    return int(re.findall(r'(\d+)', os.path.basename(path))[-1])


def load_test_frames(pvnet_root, cls='cat', split='test'):
    """Return the list of Frames, sorted by LINEMOD frame number.

    Uses clean-pvnet's test.json if it exists, otherwise reads the LINEMOD
    folder directly (so `run.py --type linemod`, which needs OpenGL, is optional).
    """
    ann_file = os.path.join(pvnet_root, 'data', 'linemod', cls, split + '.json')
    if not os.path.exists(ann_file):
        return frames_from_folder(pvnet_root, cls, split)
    with open(ann_file) as f:
        coco = json.load(f)
    images = {im['id']: im for im in coco['images']}
    frames = []
    for ann in coco['annotations']:
        if ann.get('type', 'real') != 'real':
            continue
        im = images[ann['image_id']]
        rgb_path = os.path.join(pvnet_root, im['file_name'])
        # The keypoint order MUST match the network: 8 FPS points, then the center.
        kp3d = np.concatenate([np.array(ann['fps_3d']), np.array([ann['center_3d']])], 0)
        frames.append(Frame(
            idx=_frame_idx(rgb_path),
            rgb_path=rgb_path,
            mask_path=os.path.join(pvnet_root, ann['mask_path']),
            depth_path=os.path.join(pvnet_root, ann['depth_path']) if 'depth_path' in ann else None,
            K=np.array(ann['K'], dtype=np.float64),
            pose=np.array(ann['pose'], dtype=np.float64),
            kp3d=kp3d.astype(np.float64),
        ))
    frames.sort(key=lambda fr: fr.idx)
    return frames


def frames_from_folder(pvnet_root, cls='cat', split='test'):
    """Same Frames as clean-pvnet's linemod_to_coco.py (record_real_ann), built directly:
    frame list from <split>.txt, poses from pose/pose<i>.npy, 8 keypoints from
    farthest.txt + the model's bounding-box center."""
    root = os.path.join(pvnet_root, 'data', 'linemod', cls)
    with open(os.path.join(root, split + '.txt')) as f:
        inds = [_frame_idx(line.strip()) for line in f if line.strip()]
    fps_3d = np.loadtxt(os.path.join(root, 'farthest.txt'))
    pts = load_model_points(pvnet_root, cls)
    center_3d = (pts.min(0) + pts.max(0)) / 2.0
    kp3d = np.concatenate([fps_3d, center_3d[None]], 0).astype(np.float64)
    frames = []
    for ind in inds:
        frames.append(Frame(
            idx=ind,
            rgb_path=os.path.join(root, 'JPEGImages', '%06d.jpg' % ind),
            mask_path=os.path.join(root, 'mask', '%04d.png' % ind),
            depth_path=os.path.join(pvnet_root, 'data', 'linemod_orig', cls, 'data', 'depth%d.dpt' % ind),
            K=LINEMOD_K.copy(),
            pose=np.load(os.path.join(root, 'pose', 'pose%d.npy' % ind)).astype(np.float64),
            kp3d=kp3d,
        ))
    frames.sort(key=lambda fr: fr.idx)
    return frames


def read_rgb(path):
    """HxWx3 uint8, RGB order."""
    import cv2
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr[:, :, ::-1].copy()


def read_mask(path):
    """HxW bool ground-truth object mask."""
    import cv2
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    return m != 0


def read_depth_m(path):
    """Depth in METERS (HxW float32). Handles the original LINEMOD .dpt format and PNGs (mm)."""
    if path.endswith('.dpt'):
        with open(path, 'rb') as f:
            h, w = np.fromfile(f, dtype=np.uint32, count=2)
            depth = np.fromfile(f, dtype=np.uint16, count=int(w) * int(h)).reshape(int(h), int(w))
    else:
        import cv2
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return depth.astype(np.float32) / 1000.0


def model_path(pvnet_root, cls='cat'):
    return os.path.join(pvnet_root, 'data', 'linemod', cls, cls + '.ply')


def load_model_points(pvnet_root, cls='cat'):
    """Nx3 model vertices in meters."""
    import trimesh
    mesh = trimesh.load(model_path(pvnet_root, cls), process=False)
    pts = np.asarray(mesh.vertices, dtype=np.float64)
    return to_meters(pts)


def to_meters(pts):
    """Guard against unit mix-ups: LINEMOD objects are 10-30 cm, so an extent > 5 means mm."""
    if np.ptp(pts, axis=0).max() > 5.0:
        return pts / 1000.0
    return pts


def diameter_m(cls='cat'):
    return DIAMETERS_CM[cls] / 100.0
