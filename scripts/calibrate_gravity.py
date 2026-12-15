"""Calibrate R_cam_acc (accelerometer -> camera axes) once, offline (failure analysis, sec. 15).

Usage: python scripts/calibrate_gravity.py [--window 0.5] [--offset auto|<seconds>]

Mocap is used here only as a lab calibration (like the intrinsics); the running system never
sees ground truth.

Model: in window i, the accelerometer's averaged direction a_i (accelerometer axes) is "up"
in the camera: R_cam_acc a_i = R_wc_i^T u, with R_wc_i the ground-truth camera rotation and u
"up" in the motion-capture frame. u isn't assumed to be the mocap z-axis, so R_cam_acc and u
are solved together, alternating: u fixed -> R_cam_acc by Kabsch (Wahba's problem, SVD);
R_cam_acc fixed -> u = the normalized mean of R_wc_i R_cam_acc a_i. Samples whose length is
more than 1 m/s^2 from 9.81 are dropped (hand motion), the rest averaged over each window.

Fitted on fr1/xyz + fr1/desk; validated on fr1/desk2 and fr1/room (same Kinect, not used to
fit), with R_cam_acc and u from the fit, and also with u refitted (in case the mocap frame
differs between recordings). fr2 (another Kinect) is fitted and checked on its own.
Prints the per-window angle error (median, p95) and the fitted rotation.
"""
import sys

import numpy as np

G = 9.81
DATA = "data/rgbd_dataset_freiburg{}"


def load(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    return np.array(rows, dtype=float)


def quat_to_R(q):   # x y z w
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pairs(seq, window_s, offset_s):
    """(a_i unit, R_wc_i) per window: accelerometer direction and the ground-truth rotation at
    the window's center (nearest ground-truth sample within 10 ms)."""
    acc = load(DATA.format(seq) + "/accelerometer.txt")
    gt = load(DATA.format(seq) + "/groundtruth.txt")
    t, a = acc[:, 0] + offset_s, acc[:, 1:]
    keep = np.abs(np.linalg.norm(a, axis=1) - G) < 1.0
    t, a = t[keep], a[keep]
    out_a, out_R = [], []
    edges = np.arange(t[0], t[-1], window_s)
    idx = np.searchsorted(t, edges)
    for lo, hi in zip(idx[:-1], idx[1:]):
        if hi - lo < 10:
            continue
        u = a[lo:hi] / np.linalg.norm(a[lo:hi], axis=1, keepdims=True)
        m = u.mean(axis=0)
        center = 0.5 * (t[lo] + t[hi - 1])
        j = np.searchsorted(gt[:, 0], center)
        cand = [k for k in (j - 1, j) if 0 <= k < len(gt)]
        k = min(cand, key=lambda k: abs(gt[k, 0] - center))
        if abs(gt[k, 0] - center) > 0.01:
            continue
        out_a.append(m / np.linalg.norm(m))
        out_R.append(quat_to_R(gt[k, 4:8]))
    return np.array(out_a), np.array(out_R)


def kabsch(src, dst):
    """Rotation R minimizing sum |R src_i - dst_i|^2."""
    H = src.T @ dst
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def fit(a, Rwc, iterations=100):
    # Start: u = the mean camera "up" (camera y points down), a common first guess.
    u = np.mean(Rwc @ np.array([0, -1.0, 0]), axis=0)
    u /= np.linalg.norm(u)
    R = np.eye(3)
    for _ in range(iterations):
        R = kabsch(a, np.einsum("nji,j->ni", Rwc, u))           # R_wc^T u per window
        w = np.einsum("nij,nj->ni", Rwc, a @ R.T)               # R_wc R a, world up per window
        u = w.mean(axis=0)
        u /= np.linalg.norm(u)
    return R, u


def refit_u(a, Rwc, R):
    w = np.einsum("nij,nj->ni", Rwc, a @ R.T)
    u = w.mean(axis=0)
    return u / np.linalg.norm(u)


def errors(a, Rwc, R, u):
    pred = a @ R.T
    true = np.einsum("nji,j->ni", Rwc, u)
    return np.degrees(np.arccos(np.clip(np.sum(pred * true, axis=1), -1, 1)))


def report(name, e):
    return f"| {name} | {len(e)} | {np.median(e):.2f} | {np.percentile(e, 95):.2f} |"


def best_offset(seqs, window_s):
    best = None
    for off in np.arange(-0.10, 0.101, 0.01):
        a, R = map(np.concatenate, zip(*[pairs(s, window_s, off) for s in seqs]))
        Rc, u = fit(a, R, 30)
        med = np.median(errors(a, R, Rc, u))
        if best is None or med < best[1]:
            best = (off, med)
    return best[0]


def main():
    args = sys.argv[1:]
    window_s = float(args[args.index("--window") + 1]) if "--window" in args else 0.5
    off_arg = args[args.index("--offset") + 1] if "--offset" in args else "auto"

    for cam, fit_seqs, val_seqs in [("fr1", ["1_xyz", "1_desk"], ["1_desk2", "1_room"]),
                                    ("fr2", ["2_xyz"], ["2_desk"])]:
        offset = best_offset(fit_seqs, window_s) if off_arg == "auto" else float(off_arg)
        a, Rwc = map(np.concatenate, zip(*[pairs(s, window_s, offset) for s in fit_seqs]))
        R, u = fit(a, Rwc)
        print(f"\n## {cam}: fitted on {', '.join(fit_seqs)}, window {window_s} s, "
              f"time offset {offset:+.2f} s")
        print("R_cam_acc =")
        for row in R:
            print("  [" + ", ".join(f"{v:+.6f}" for v in row) + "]")
        tilt = np.degrees(np.arccos(abs(u[2])))
        print(f"u (up in the mocap frame) = ({u[0]:+.4f}, {u[1]:+.4f}, {u[2]:+.4f}), "
              f"{tilt:.2f} deg from the mocap z-axis")
        print("| Sequence | windows | median error deg | p95 deg |")
        print("|---|---|---|---|")
        for s in fit_seqs:
            print(report(f"fr{s} (fit)", errors(*pairs(s, window_s, offset), R, u)))
        for s in val_seqs:
            va, vR = pairs(s, window_s, offset)
            print(report(f"fr{s} (held out)", errors(va, vR, R, u)))
            u2 = refit_u(va, vR, R)
            ang = np.degrees(np.arccos(np.clip(u2 @ u, -1, 1)))
            print(report(f"fr{s} (held out, u refitted: {ang:.2f} deg away)",
                         errors(va, vR, R, u2)))


if __name__ == "__main__":
    main()
