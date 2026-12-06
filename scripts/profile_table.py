"""Where does a frame's time go? Per-stage timing table from rtvm_run_vo's output/stats.csv.

Also throughput (frames per second of wall-clock time), latency (one frame, from loading to
pose) and, for --pipeline runs, how full the queues were. Sequentially, throughput is
1 / latency; in the pipeline, the stages overlap, so throughput rises while latency doesn't.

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

total = d["ms_total"]   # per frame: start of loading -> end of tracking (the latency)
names = d.dtype.names
realtime = "frames_dropped" in names and d["frames_dropped"][-1] > 0
# Queues of 1 can look empty at every pop, so --realtime (drops) also counts as pipelined.
pipelined = realtime or ("q1" in names and (d["q1"].sum() + d["q2"].sum()) > 0)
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
# app). Sequentially it should be small; if it isn't, something is untimed. In the pipeline it
# is mostly the time the frame waited in the queues.
other = total - timed_sum
rows.append(("waiting in queues + untimed" if pipelined else "other (untimed)", n, other.mean(), np.percentile(other, 95), other.max(),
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
print("p95/max for stages: over the frames where the stage ran (keyframes for BA and loops).")
print(f"Mode: {'realtime pipeline (frames at their timestamps, drop oldest)' if realtime else 'pipeline' if pipelined else 'sequential'}")
print(f"Latency (load -> pose): mean {total.mean():.1f} ms, p95 {np.percentile(total, 95):.1f} ms, "
      f"max {total.max():.1f} ms")
if "ms_done" in names:
    done = d["ms_done"]
    # Throughput: frames per second of wall-clock time. The gaps between consecutive finished
    # frames are what a robot sees: a long gap = no pose for that long (a stall).
    gaps = np.diff(np.concatenate([[0.0], done]))
    print(f"Throughput: {1000.0 * n / done[-1]:.1f} FPS ({done[-1] / 1000:.1f} s for {n} frames)")
    print(f"Time between poses: mean {gaps.mean():.1f} ms, p95 {np.percentile(gaps, 95):.1f} ms, "
          f"max {gaps.max():.1f} ms (longest stall, frame {int(gaps.argmax())})")
    print(f"Gaps over 33.3 ms (30 FPS budget): {(gaps > 1000 / 30).sum()} of {n} "
          f"({100 * (gaps > 1000 / 30).mean():.1f}%)")
else:
    print(f"Effective FPS: {1000.0 / total.mean():.1f} (mean), "
          f"{1000.0 / np.percentile(total, 95):.1f} (at p95)")
if pipelined:
    q1, q2 = d["q1"], d["q2"]
    print(f"Queue fill when a frame reached tracking: q1 mean {q1.mean():.2f}, "
          f"q2 mean {q2.mean():.2f}; q2 empty in {100 * (q2 == 0).mean():.0f}% of frames, "
          f"full (4) in {100 * (q2 >= 4).mean():.0f}%")
    print("  q2 mostly empty: tracking waits for segmentation (segmentation is the bottleneck);"
          " q2 mostly full: tracking is.")
print(f"track(): {d['ms_track'].mean():.2f} ms mean, its stages add up to "
      f"{track_parts.mean():.2f} ms")
if "ba_delay" in names and (d["ba_delay"] >= 0).any():
    # Async BA (--backend async): "local BA" above is then only the snapshot and applying a
    # result on the tracking thread; the solve runs on the back end.
    delay = d["ba_delay"][d["ba_delay"] >= 0]
    print(f"Async BA: {len(delay)} results applied, {int(d['ba_dropped'].sum())} jobs dropped "
          f"(replaced by a newer one); delay from keyframe to applied result: mean "
          f"{delay.mean():.1f} frames, p95 {np.percentile(delay, 95):.0f}, max {delay.max():.0f}")
    print("  (the result of the last job is applied by finish(), after the last frame: not counted)")
if realtime:
    # --realtime: frames arrive at their timestamps; one that finds a full queue replaces the
    # frame waiting there. Throughput above is then of the tracked frames only.
    dropped = int(d["frames_dropped"][-1])
    print(f"Realtime: {n} frames tracked, {dropped} dropped "
          f"({100 * dropped / (n + dropped):.1f}% of {n + dropped})")
