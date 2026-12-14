"""Item 1 of the gravity plan: is TUM's accelerometer data usable?

Usage: python scripts/check_gravity.py [data folder]   (default: data)

For every sequence folder with an accelerometer.txt: number of samples, duration, rate (median
interval and how often there is a gap), units (the median length of the vector should be ~9.81
for m/s^2), the length's spread (motion adds to gravity), the resolution (smallest step
between distinct values) and how many samples are within 1 m/s^2 of 9.81 (kept as gravity).
Also the same per 0.5 s window: how much the averaged direction moves between windows.
"""
import glob
import os
import sys

import numpy as np

G = 9.81


def load(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    return np.array(rows, dtype=float).reshape(-1, 4)


def windows(t, a, window_s=0.5):
    """Mean unit direction of the kept samples (|len - g| < 1) in consecutive windows."""
    keep = np.abs(np.linalg.norm(a, axis=1) - G) < 1.0
    t, a = t[keep], a[keep]
    out = []
    edges = np.arange(t[0], t[-1], window_s)
    idx = np.searchsorted(t, edges)
    for lo, hi in zip(idx[:-1], idx[1:]):
        if hi - lo < 3:
            continue
        u = a[lo:hi] / np.linalg.norm(a[lo:hi], axis=1, keepdims=True)
        m = u.mean(axis=0)
        out.append(m / np.linalg.norm(m))
    return np.array(out)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    print("| Sequence | samples | seconds | rate Hz | gaps > 50 ms | median |a| | "
          "|a| p5 / p95 | kept (±1) | resolution | window step median / p95 (deg) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for d in sorted(glob.glob(os.path.join(root, "rgbd_dataset_*"))):
        name = os.path.basename(d).replace("rgbd_dataset_", "")
        path = os.path.join(d, "accelerometer.txt")
        if not os.path.exists(path):
            print(f"| {name} | no file |||||||||")
            continue
        data = load(path)
        if len(data) == 0:
            print(f"| {name} | 0 (empty file) |||||||||")
            continue
        t, a = data[:, 0], data[:, 1:]
        dt = np.diff(t)
        length = np.linalg.norm(a, axis=1)
        steps = np.diff(np.unique(a[:, 1]))
        resolution = np.min(steps[steps > 1e-6]) if len(steps) else float("nan")
        w = windows(t, a)
        ang = np.degrees(np.arccos(np.clip(np.sum(w[1:] * w[:-1], axis=1), -1, 1)))
        print(f"| {name} | {len(t)} | {t[-1] - t[0]:.1f} | {1 / np.median(dt):.0f} | "
              f"{np.sum(dt > 0.05)} | {np.median(length):.2f} | "
              f"{np.percentile(length, 5):.2f} / {np.percentile(length, 95):.2f} | "
              f"{100 * np.mean(np.abs(length - G) < 1.0):.0f}% | {resolution:.4f} | "
              f"{np.median(ang):.2f} / {np.percentile(ang, 95):.2f} |")


if __name__ == "__main__":
    main()
