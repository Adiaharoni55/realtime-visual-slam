"""Async BA accuracy: where does the gap to sync BA come from?

Usage: python scripts/async_ba_runs.py <setting> [--jobs N]
         setting: sync            BA on the tracking thread (the accuracy reference)
                  async           --pipeline --backend async (the real-time configuration)
                  async_follow    the same with --ba-follow (keyframes made after a job's
                                  snapshot move with its result)
                  async_rt        async with --realtime (a simulated 30 FPS camera: results
                                  arrive fewer frames late than when frames come as fast as
                                  tracking runs)
                  async_follow_rt both
       python scripts/async_ba_runs.py --table

BA + loop closure on fr2/desk, fr2/xyz, fr1/desk and fr1/room, --start 0..4. Async runs aren't
deterministic, so each is one sample. Reports ATE (cm), rotation (deg), the BA result delay
(frames after the job's keyframe), dropped jobs and, with --realtime, dropped camera frames.
Results: output/async_ba/<setting>.csv
"""
import concurrent.futures
import csv
import os
import re
import subprocess
import sys

import numpy as np

SEQUENCES = [
    ("fr2/desk", "data/rgbd_dataset_freiburg2_desk", "configs/tum_fr2.yaml"),
    ("fr2/xyz", "data/rgbd_dataset_freiburg2_xyz", "configs/tum_fr2.yaml"),
    ("fr1/desk", "data/rgbd_dataset_freiburg1_desk", "configs/tum_fr1.yaml"),
    ("fr1/room", "data/rgbd_dataset_freiburg1_room", "configs/tum_fr1.yaml"),
]
BASE = ["--ba", "--vocab", "models/orb_vocab.bin"]
ASYNC = ["--pipeline", "--backend", "async"]
SETTINGS = {
    "sync": ["--ceres-threads", "1"],
    "async": ASYNC,
    "async_follow": ASYNC + ["--ba-follow"],
    "async_rt": ASYNC + ["--realtime"],
    "async_follow_rt": ASYNC + ["--ba-follow", "--realtime"],
}
STARTS = [0, 1, 2, 3, 4]
OUT = "output/async_ba"
FIELDS = ["setting", "sequence", "start", "ate_cm", "rot_deg", "delay", "jobs_dropped",
          "frames_dropped_pct"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def rmse(evo_output):
    return float(re.search(r"rmse\s+([\d.]+)", evo_output).group(1))


def one_run(setting, seq_name, seq, camera, start):
    out_dir = f"{OUT}/runs/{setting}_{seq_name.replace('/', '_')}_{start}"
    out = run(["./build/release/rtvm_run_vo", seq, camera, *BASE, *SETTINGS[setting],
               "--start", str(start), "--out", out_dir])
    traj, gt = f"{out_dir}/trajectory.txt", f"{seq}/groundtruth.txt"
    ate = rmse(run(["evo_ape", "tum", gt, traj, "--align"]))
    rot = rmse(run(["evo_ape", "tum", gt, traj, "--align", "--pose_relation", "angle_deg"]))
    m = re.search(r"async: (\d+) jobs dropped.*?applied on average ([\d.]+) frames", out)
    d = re.search(r"\(([\d.]+)%\)", out) if "--realtime" in SETTINGS[setting] else None
    return {"setting": setting, "sequence": seq_name, "start": start, "ate_cm": 100 * ate,
            "rot_deg": rot, "delay": float(m.group(2)) if m else 0.0,
            "jobs_dropped": int(m.group(1)) if m else 0,
            "frames_dropped_pct": float(d.group(1)) if d else 0.0}


def measure(setting, jobs):
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    tasks = [(setting, n, s, c, start) for n, s, c in SEQUENCES for start in STARTS]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(lambda t: one_run(*t), tasks):
            rows.append(row)
            print(f"{setting:<16}{row['sequence']:<10}start {row['start']}: "
                  f"ATE {row['ate_cm']:5.2f} cm  rot {row['rot_deg']:4.2f}°  "
                  f"delay {row['delay']:4.1f} frames  jobs dropped {row['jobs_dropped']}  "
                  f"frames dropped {row['frames_dropped_pct']:.1f}%", flush=True)
    with open(f"{OUT}/{setting}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {OUT}/{setting}.csv")


def table():
    data = {}
    for setting in SETTINGS:
        path = f"{OUT}/{setting}.csv"
        if os.path.exists(path):
            with open(path) as f:
                data[setting] = list(csv.DictReader(f))
    print("| Sequence | Setting | ATE cm | rot ° | delay (frames) | jobs dropped | frames dropped % |")
    print("|---|---|---|---|---|---|---|")
    for n, _, _ in SEQUENCES:
        for setting, rows in data.items():
            sel = [r for r in rows if r["sequence"] == n]
            if not sel:
                continue
            v = {k: np.array([float(r[k]) for r in sel]) for k in FIELDS[3:]}
            print(f"| {n} | {setting} | {v['ate_cm'].mean():.2f} ± {v['ate_cm'].std(ddof=1):.2f} | "
                  f"{v['rot_deg'].mean():.2f} | {v['delay'].mean():.1f} | "
                  f"{v['jobs_dropped'].mean():.0f} | {v['frames_dropped_pct'].mean():.1f} |")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--table"]:
        table()
        sys.exit(0)
    if not args or args[0] not in SETTINGS:
        print(__doc__)
        sys.exit(1)
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 2
    measure(args[0], jobs)
