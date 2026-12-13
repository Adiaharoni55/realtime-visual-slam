"""Real-time benchmark: the README's real-time table, before vs. after.

Usage: python scripts/bench_realtime.py [runs] [name filter]   (from the repo root, after a Release build)

Runs every configuration below `runs` times (default 5) and prints a Markdown table:
  timings (throughput, latency, gaps between poses, frames over 33 ms, peak memory): the median
  over the runs; ATE: mean ± std over the runs.
Must run on AC power (macOS): on battery the Mac slept in the middle of runs, which turns one gap
between poses into minutes. A run with a gap over 2 s is redone anyway (up to 3 tries).
Raw numbers go to output/bench_realtime.csv.
"""
import csv
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np

FR2 = ["data/rgbd_dataset_freiburg2_desk", "configs/tum_fr2.yaml"]
FR3 = ["data/rgbd_dataset_freiburg3_walking_xyz", "configs/tum_fr3.yaml"]
VOCAB = ["--vocab", "models/orb_vocab.bin"]
MASK = ["--mask", "models/deeplabv3_mobilenet.onnx"]

# (name, sequence + camera, arguments)
CONFIGS = [
    ("sequential (fr2, BA)", FR2, ["--ba", "--backend", "sync"] + VOCAB),
    ("pipeline (fr2, BA)", FR2, ["--ba", "--backend", "sync", "--pipeline"] + VOCAB),
    ("async BA (fr2)", FR2, ["--ba", "--backend", "async"] + VOCAB),
    ("pipeline + async BA (fr2)", FR2, ["--ba", "--backend", "async", "--pipeline"] + VOCAB),
    ("pipeline + async BA + map reuse (fr2)", FR2,
     ["--ba", "--backend", "async", "--pipeline", "--map-reuse"] + VOCAB),
    ("sequential (fr3 + mask)", FR3, MASK + VOCAB),
    ("realtime 30 FPS (fr3 + mask)", FR3, MASK + VOCAB + ["--realtime"]),
]

STALL_MS = 2000.0   # a gap this long between two poses means the machine slept


def on_ac_power():
    if sys.platform != "darwin":
        return True
    return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def ate(sequence_dir):
    out = subprocess.run(["evo_ape", "tum", f"{sequence_dir}/groundtruth.txt", "output/trajectory.txt",
                          "--align"], capture_output=True, text=True).stdout
    return float(re.search(r"rmse\s+([\d.]+)", out).group(1))


def run_once(sequence, args):
    # /usr/bin/time -l (macOS) prints "maximum resident set size" in bytes; -v (Linux) in KB.
    time_flag = "-l" if sys.platform == "darwin" else "-v"
    cmd = ["caffeinate", "-i"] if sys.platform == "darwin" else []
    cmd += ["/usr/bin/time", time_flag, "./build/release/rtvm_run_vo"] + sequence + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{proc.stderr[-2000:]}")
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    peak_mb = int(m.group(1)) / 2**20 if m else (
        int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", proc.stderr).group(1)) / 1024)

    d = np.genfromtxt("output/stats.csv", delimiter=",", names=True)
    n = len(d)
    done = d["ms_done"]
    gaps = np.diff(np.concatenate([[0.0], done]))
    dropped = int(d["frames_dropped"][-1])
    return {
        "fps": 1000.0 * n / done[-1],
        "latency_mean": d["ms_total"].mean(),
        "latency_p95": np.percentile(d["ms_total"], 95),
        "gap_p95": np.percentile(gaps, 95),
        "gap_max": gaps.max(),
        "over_33": int((gaps > 1000.0 / 30).sum()),
        "frames": n,
        "dropped_pct": 100.0 * dropped / (n + dropped),
        "peak_mb": peak_mb,
        "ate": ate(sequence[0]),
    }


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    name_filter = sys.argv[2] if len(sys.argv) > 2 else ""
    if not on_ac_power():
        sys.exit("On battery: plug in first (the Mac sleeps mid-run on battery, and the timings are useless).")

    results = {}
    for name, sequence, args in CONFIGS:
        if name_filter not in name:
            continue
        results[name] = []
        for r in range(runs):
            for attempt in range(3):
                res = run_once(sequence, args)
                if res["gap_max"] < STALL_MS:
                    break
                print(f"  {name} run {r + 1}: a {res['gap_max'] / 1000:.0f} s gap (slept?), redoing")
            results[name].append(res)
            print(f"{name} run {r + 1}: {res['fps']:.1f} FPS, gap max {res['gap_max']:.1f} ms, "
                  f"ATE {res['ate']:.4f} m, dropped {res['dropped_pct']:.1f}%, {res['peak_mb']:.0f} MB",
                  flush=True)

    Path("output").mkdir(exist_ok=True)
    with open("output/bench_realtime.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(next(iter(results.values()))[0].keys())
        w.writerow(["config", "run"] + keys)
        for name, rs in results.items():
            for i, res in enumerate(rs):
                w.writerow([name, i + 1] + [res[k] for k in keys])

    med = lambda rs, k: st.median(r[k] for r in rs)
    print()
    print(f"Median of {runs} runs for timings and memory; ATE mean ± std over the same {runs} runs.")
    print()
    print("| Config | Throughput | Latency mean / p95 | Pose gap p95 / worst | Frames > 33 ms "
          "| Frames dropped | ATE | Peak memory |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, rs in results.items():
        ates = [r["ate"] for r in rs]
        std = st.stdev(ates) if len(ates) > 1 else 0.0
        frames = med(rs, "frames")
        print(f"| {name} | {med(rs, 'fps'):.1f} FPS | {med(rs, 'latency_mean'):.0f} / "
              f"{med(rs, 'latency_p95'):.0f} ms | {med(rs, 'gap_p95'):.0f} / {med(rs, 'gap_max'):.0f} ms "
              f"| {med(rs, 'over_33'):.0f} of {frames:.0f} | {med(rs, 'dropped_pct'):.1f}% "
              f"| {1000 * st.mean(ates):.1f} ± {1000 * std:.1f} mm | {med(rs, 'peak_mb'):.0f} MB |")


if __name__ == "__main__":
    main()
