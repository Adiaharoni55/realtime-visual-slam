"""Place a SLAM trajectory where the live viewer draws it, to build a backdrop cloud from it.

Usage: python scripts/anchor_trajectory.py <trajectory.txt> <groundtruth.txt> <out.txt>

The viewer (rtvm_run_vo --viz / --rrd) shows SLAM in the ground-truth frame, anchored at the
first frame that has a ground-truth pose (nearest within 0.02 s, as the dataset reader): one
rigid transform, T = T_gt(first) * T_slam(first)^-1, applied to the whole trajectory. This
writes the trajectory moved by that same transform, so `rtvm_export_cloud --poses <out.txt>`
builds a cloud from SLAM's own poses that lies under the path in the viewer. Only that one
pose of the ground truth is used, for placement; the shape is SLAM's.
"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from compare_clouds import associate


def matrices(rows):
    """4x4 poses from TUM rows (timestamp tx ty tz qx qy qz qw)."""
    T = np.tile(np.eye(4), (len(rows), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
    T[:, :3, 3] = rows[:, 1:4]
    return T


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    slam = np.loadtxt(sys.argv[1], comments="#", ndmin=2)
    gt = np.loadtxt(sys.argv[2], comments="#", ndmin=2)
    i, j = associate(slam[:, 0], gt[:, 0])
    if len(i) == 0:
        sys.exit("No SLAM pose has a ground-truth pose within 0.02 s")
    first, first_gt = i[0], j[0]
    T_slam = matrices(slam)
    anchor = matrices(gt[[first_gt]])[0] @ np.linalg.inv(T_slam[first])
    moved = anchor @ T_slam
    out = np.column_stack([slam[:, 0], moved[:, :3, 3],
                           Rotation.from_matrix(moved[:, :3, :3]).as_quat()])
    np.savetxt(sys.argv[3], out, fmt="%.6f", header="timestamp tx ty tz qx qy qz qw")
    print(f"Anchored at frame {first} (t = {slam[first, 0]:.6f}); saved {sys.argv[3]}")


if __name__ == "__main__":
    main()
