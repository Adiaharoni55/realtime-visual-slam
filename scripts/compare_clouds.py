"""Compare a dense cloud built from SLAM poses with one built from ground-truth poses.

Usage: python scripts/compare_clouds.py <slam.ply> <gt.ply> <slam trajectory> <groundtruth.txt>
                                        [--out <prefix>]

The SLAM cloud is in SLAM's own frame (the first camera). For the comparison only, it is moved
into the ground-truth frame by one rigid transform: the best fit (Umeyama, no scale) of the SLAM
camera positions onto the true ones at the same timestamps, as evo --align does. Nothing else
from the ground truth touches the SLAM cloud.

Then, nearest-neighbor distances:
  accuracy:     each SLAM point -> the closest ground-truth point (is the SLAM geometry right?)
  completeness: each ground-truth point -> the closest SLAM point (is anything missing?)
  same pixel:   if both clouds hold the same frames and pixels, each point -> its twin

Writes <prefix>_error.ply (the aligned SLAM cloud colored by its accuracy distance, light gray
0 cm to red 20+ cm), <prefix>_overlay.ply (aligned SLAM cloud orange + ground-truth cloud blue) and
<prefix>_hist.png.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


def read_ply(path):
    """Points (N, 3) and colors (N, 3) from an ASCII PLY written by rtvm_export_cloud."""
    with open(path) as f:
        header = 0
        for line in f:
            header += 1
            if line.strip() == "end_header":
                break
    data = np.loadtxt(path, skiprows=header, dtype=np.float64)
    return data[:, :3], data[:, 3:6].astype(np.uint8)


def write_ply(path, points, colors):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n"
                f"element vertex {len(points)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")


def read_traj(path):
    """Timestamps and positions from a TUM trajectory file."""
    data = np.loadtxt(path, comments="#")
    return data[:, 0], data[:, 1:4]


def associate(t_a, t_b, max_diff=0.02):
    """Index pairs (i, j) with |t_a[i] - t_b[j]| <= max_diff, j the closest in t_b."""
    j = np.clip(np.searchsorted(t_b, t_a), 1, len(t_b) - 1)
    j = np.where(np.abs(t_b[j - 1] - t_a) < np.abs(t_b[j] - t_a), j - 1, j)
    ok = np.abs(t_b[j] - t_a) <= max_diff
    return np.nonzero(ok)[0], j[ok]


def umeyama(src, dst):
    """Rotation R and translation t minimizing |R src + t - dst|^2 (no scale)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cov = (dst - mu_d).T @ (src - mu_s) / len(src)
    U, _, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, mu_d - R @ mu_s


def error_colors(err, max_err=0.20):
    """Heat colors: light gray at 0 cm, redder with the error, pure red at max_err or more."""
    a = np.clip(err / max_err, 0, 1)[:, None]
    return ((1 - a) * np.array([220, 220, 220]) + a * np.array([255, 0, 0])).astype(np.uint8)


def stats(name, d):
    cm = 100 * d
    print(f"{name:<14} median {np.median(cm):5.1f} cm   mean {cm.mean():5.1f} cm   "
          f"RMS {np.sqrt((cm ** 2).mean()):5.1f} cm   "
          f"within 2 / 5 / 10 cm: {100 * (cm <= 2).mean():4.1f} / {100 * (cm <= 5).mean():4.1f}"
          f" / {100 * (cm <= 10).mean():4.1f} %")


def main():
    args = sys.argv[1:]
    prefix = "output/cloud_compare"
    if "--out" in args:
        i = args.index("--out")
        prefix = args[i + 1]
        del args[i:i + 2]
    if len(args) != 4:
        print(__doc__)
        sys.exit(1)
    slam_ply, gt_ply, slam_traj, gt_traj = args

    slam_pts, slam_rgb = read_ply(slam_ply)
    gt_pts, _ = read_ply(gt_ply)
    print(f"SLAM cloud: {len(slam_pts)} points, ground-truth cloud: {len(gt_pts)} points")

    # One rigid transform, SLAM frame -> ground-truth frame, from the camera paths.
    t_s, p_s = read_traj(slam_traj)
    t_g, p_g = read_traj(gt_traj)
    i, j = associate(t_s, t_g)
    R, t = umeyama(p_s[i], p_g[j])
    ate = np.sqrt((np.linalg.norm(p_s[i] @ R.T + t - p_g[j], axis=1) ** 2).mean())
    print(f"Alignment: {len(i)} matched camera positions, trajectory ATE {100 * ate:.1f} cm")
    slam_aligned = slam_pts @ R.T + t

    acc = cKDTree(gt_pts).query(slam_aligned)[0]
    comp = cKDTree(slam_aligned).query(gt_pts)[0]
    stats("Accuracy", acc)
    stats("Completeness", comp)
    # Same frames and pixels in both clouds (same --every / --step, no missing poses): point k is
    # the same depth pixel in both, so this is the true per-point error. Nearest-neighbor
    # distances above are kinder: a misplaced point can land near some other surface.
    if len(slam_pts) == len(gt_pts):
        stats("Same pixel", np.linalg.norm(slam_aligned - gt_pts, axis=1))
    else:
        print("Same pixel: skipped (the clouds use different frames)")

    # Error-colored SLAM cloud: light gray (0 cm) -> red (20 cm or more).
    write_ply(prefix + "_error.ply", slam_aligned, error_colors(acc))
    overlay_pts = np.vstack([slam_aligned, gt_pts])
    overlay_rgb = np.vstack([np.tile([255, 140, 0], (len(slam_aligned), 1)),
                             np.tile([40, 110, 255], (len(gt_pts), 1))]).astype(np.uint8)
    write_ply(prefix + "_overlay.ply", overlay_pts, overlay_rgb)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 20, 81)
    ax.hist(np.clip(100 * acc, 0, 20), bins=bins, alpha=0.6, label="accuracy (SLAM -> GT)")
    ax.hist(np.clip(100 * comp, 0, 20), bins=bins, alpha=0.6, label="completeness (GT -> SLAM)")
    ax.set_xlabel("distance to the nearest point of the other cloud (cm, 20 = 20 or more)")
    ax.set_ylabel("points")
    ax.legend()
    fig.tight_layout()
    fig.savefig(prefix + "_hist.png", dpi=150)
    print(f"Saved {prefix}_error.ply, {prefix}_overlay.ply, {prefix}_hist.png")


if __name__ == "__main__":
    main()
