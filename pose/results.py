"""One CSV per method: one row per frame, with the pose and its errors.

Every plot and table is made from these CSVs, so inference never has to be rerun.
"""
import csv
import os

import numpy as np

POSE_COLS = ['r11', 'r12', 'r13', 'tx', 'r21', 'r22', 'r23', 'ty', 'r31', 'r32', 'r33', 'tz']


def pose_to_cols(pose):
    if pose is None:
        return {c: float('nan') for c in POSE_COLS}
    return dict(zip(POSE_COLS, np.asarray(pose, dtype=np.float64)[:3, :4].ravel().tolist()))


def row_to_pose(row):
    vals = np.array([float(row[c]) for c in POSE_COLS])
    if not np.isfinite(vals).all():
        return None
    return vals.reshape(3, 4)


class CsvWriter(object):
    def __init__(self, path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.path = path
        self.f = open(path, 'w', newline='')
        self.w = None

    def write(self, row):
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


def read_poses(path):
    """{frame_idx: 3x4 pose or None}"""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[int(row['frame'])] = row_to_pose(row)
    return out
