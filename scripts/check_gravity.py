"""Is TUM's accelerometer data usable for gravity? (failure analysis, section 15)

Usage: python scripts/check_gravity.py [data folder]   (default: data)

For every sequence folder with an accelerometer.txt: number of samples, duration, real updates
per second (the file repeats each reading several times), gaps, the median length of the
vector (~9.81 means m/s^2), its spread (hand motion adds to gravity) and the share of samples
within 1 m/s^2 of 9.81 (the ones kept as gravity).
"""
import glob
import os
import sys

import numpy as np

G = 9.81


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    print("| Sequence | samples | seconds | updates/s | gaps > 50 ms | median |a| | "
          "|a| p5 / p95 | kept (±1) |")
    print("|---|---|---|---|---|---|---|---|")
    for d in sorted(glob.glob(os.path.join(root, "rgbd_dataset_*"))):
        name = os.path.basename(d).replace("rgbd_dataset_", "")
        path = os.path.join(d, "accelerometer.txt")
        rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")] \
            if os.path.exists(path) else []
        if not rows:
            print(f"| {name} | none |||||||")
            continue
        data = np.array(rows, dtype=float)
        t, a = data[:, 0], data[:, 1:]
        changed = np.any(np.diff(a, axis=0) != 0, axis=1)   # a new reading, not a repeat
        length = np.linalg.norm(a, axis=1)
        print(f"| {name} | {len(t)} | {t[-1] - t[0]:.1f} | "
              f"{changed.sum() / (t[-1] - t[0]):.0f} | {np.sum(np.diff(t) > 0.05)} | "
              f"{np.median(length):.2f} | "
              f"{np.percentile(length, 5):.2f} / {np.percentile(length, 95):.2f} | "
              f"{100 * np.mean(np.abs(length - G) < 1.0):.0f}% |")


if __name__ == "__main__":
    main()
