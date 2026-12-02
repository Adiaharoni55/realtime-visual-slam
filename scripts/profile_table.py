"""Where does a frame's time go? Per-stage timing table from rtvm_run_vo's output/stats.csv.

Usage: python scripts/profile_table.py [stats.csv] [--markdown]

Per stage: mean over all frames, p95 and max over the frames where the stage ran, and its share
of the total time. Stages that run only on some frames (BA, loop detection: keyframes only) have
a small mean but large spikes, so p95 and max matter more than the mean here.
"""
import sys

import numpy as np

# (column, label, runs on every frame?) in pipeline order. ms_track contains the stages
# indented below it, so it's left out of the sum and shown separately.
STAGES = [
    ("ms_load", "image loading"),
    ("ms_segment", "segmentation (+ dilate)"),
    ("ms_orb", "ORB detection"),
    ("ms_match", "matching"),
    ("ms_pnp", "PnP + RANSAC"),
    ("ms_keyframe", "keyframe bookkeeping"),
    ("ms_loop_detect", "loop detection (BoW)"),
    ("ms_loop_verify", "loop verification"),
    ("ms_ba", "local BA"),
    ("ms_viz", "Rerun logging"),
]

args = [a for a in sys.argv[1:] if not a.startswith("--")]
markdown = "--markdown" in sys.argv
path = args[0] if args else "output/stats.csv"
d = np.genfromtxt(path, delimiter=",", names=True)
if "ms_total" not in d.dtype.names:
    sys.exit(f"{path} has no timing columns: rebuild and rerun rtvm_run_vo")

total = d["ms_total"]
n = len(total)
total_sum = total.sum()

rows = []   # (label, frames run, mean, p95, max, share)
timed_sum = np.zeros(n)
for col, label in STAGES:
    x = d[col]
    timed_sum += x
    ran = x > 0
    if not ran.any():
        continue   # stage off in this run (e.g. no --mask)
    rows.append((label, int(ran.sum()), x.mean(), np.percentile(x[ran], 95), x.max(),
                 x.sum() / total_sum))
# Time inside the frame that no stage accounts for (track() overhead, CSV, bookkeeping in the
# app). Should be small; if it isn't, something is untimed.
other = total - timed_sum
rows.append(("other (untimed)", n, other.mean(), np.percentile(other, 95), other.max(),
             other.sum() / total_sum))

# Inside track(): its total vs. the sum of its parts.
track_parts = sum(d[c] for c in ["ms_orb", "ms_match", "ms_pnp", "ms_keyframe",
                                 "ms_loop_detect", "ms_loop_verify", "ms_ba"])

if markdown:
    print("| stage | frames | mean ms | p95 ms | max ms | share |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, runs, mean, p95, mx, share in rows:
        print(f"| {label} | {runs} | {mean:.2f} | {p95:.2f} | {mx:.2f} | {100 * share:.1f}% |")
    print(f"| **total frame** | {n} | **{total.mean():.2f}** | **{np.percentile(total, 95):.2f}** "
          f"| **{total.max():.2f}** | 100% |")
else:
    print(f"{path}: {n} frames")
    print(f"{'stage':<26}{'frames':>7}{'mean ms':>10}{'p95 ms':>10}{'max ms':>10}{'share':>8}")
    print("-" * 71)
    for label, runs, mean, p95, mx, share in rows:
        print(f"{label:<26}{runs:>7}{mean:>10.2f}{p95:>10.2f}{mx:>10.2f}{100 * share:>7.1f}%")
    print("-" * 71)
    print(f"{'total frame':<26}{n:>7}{total.mean():>10.2f}{np.percentile(total, 95):>10.2f}"
          f"{total.max():>10.2f}{100.0:>7.1f}%")

print()
print(f"p95/max for stages: over the frames where the stage ran (keyframes for BA and loops).")
print(f"Effective FPS: {1000.0 / total.mean():.1f} (mean), {1000.0 / np.percentile(total, 95):.1f} "
      f"(at p95)")
print(f"Frames over 33.3 ms (30 FPS budget): {(total > 1000 / 30).sum()} of {n} "
      f"({100 * (total > 1000 / 30).mean():.1f}%)")
print(f"Longest frame: {total.max():.1f} ms (frame {int(total.argmax())})")
print(f"track(): {d['ms_track'].mean():.2f} ms mean, its stages add up to "
      f"{track_parts.mean():.2f} ms")
