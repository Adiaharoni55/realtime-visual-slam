"""Map-point reuse: accuracy and map statistics of one stage, over repeated runs.

Usage: python scripts/map_reuse_runs.py <stage> [--jobs N] [--timing]
         stage: base (--no-map-reuse) or A (--map-reuse). Stages B and C (measured worse,
         removed) are in the tag exp/map-reuse-bc, with this script's version that runs them.
       python scripts/map_reuse_runs.py --table      (all stages measured so far, side by side)

For fr1/xyz, fr1/desk, fr2/desk and fr1/room, with BA and with BA + loop closure, runs
rtvm_run_vo with --start 0..4 (N runs at a time, each into its own output folder) and measures:
  ATE (cm) and rotation ATE (deg): evo_ape --align, translation / angle_deg
  RPE (cm): evo_rpe --align, 30 frames, all pairs (as noise_runs.py)
  observations per map point, the share of points seen by 3+ keyframes, loops, failed frames
Accuracy runs use --ceres-threads 1: multithreaded Ceres sums in a varying order, so repeated
runs could differ slightly.
--timing: also runs --start 0 of each configuration alone (one at a time, default Ceres
threads) for ms per frame.
Results: output/map_reuse/<stage>.csv; --table prints mean ± std per stage.
"""
import concurrent.futures
import csv
import os
import re
import subprocess
import sys

import numpy as np

SEQUENCES = [
    ("fr1/xyz", "data/rgbd_dataset_freiburg1_xyz", "configs/tum_fr1.yaml"),
    ("fr1/desk", "data/rgbd_dataset_freiburg1_desk", "configs/tum_fr1.yaml"),
    ("fr2/desk", "data/rgbd_dataset_freiburg2_desk", "configs/tum_fr2.yaml"),
    ("fr1/room", "data/rgbd_dataset_freiburg1_room", "configs/tum_fr1.yaml"),
]
MODES = [("BA", ["--ba"]), ("BA+loops", ["--ba", "--vocab", "models/orb_vocab.bin"])]
STARTS = [0, 1, 2, 3, 4]
STAGES = ["base", "A"]
OUT = "output/map_reuse"
FIELDS = ["stage", "sequence", "mode", "start", "ate_cm", "rot_deg", "rpe_cm", "obs_per_point",
          "share_3plus", "loops", "failed", "ms_per_frame"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def rmse(evo_output):
    return float(re.search(r"rmse\s+([\d.]+)", evo_output).group(1))


def one_run(stage, seq_name, seq, camera, mode, extra, start, threads=["--ceres-threads", "1"]):
    out_dir = f"{OUT}/runs/{stage}_{seq_name.replace('/', '_')}_{mode}_{start}"
    flags = ["--no-map-reuse"] if stage == "base" else ["--map-reuse"]
    out = run(["./build/release/rtvm_run_vo", seq, camera, *extra, *flags, *threads,
               "--start", str(start), "--out", out_dir])
    traj, gt = f"{out_dir}/trajectory.txt", f"{seq}/groundtruth.txt"
    ate = rmse(run(["evo_ape", "tum", gt, traj, "--align"]))
    rot = rmse(run(["evo_ape", "tum", gt, traj, "--align", "--pose_relation", "angle_deg"]))
    rpe = rmse(run(["evo_rpe", "tum", gt, traj, "--align", "--delta", "30", "--delta_unit", "f",
                    "--all_pairs"]))
    m = re.search(r"Map: (\d+) points, (\d+) observations .* (\d+) seen by 3\+", out)
    points, obs, three = int(m.group(1)), int(m.group(2)), int(m.group(3))
    loops = int(re.search(r"\((\d+) loops\)", out).group(1))
    failed = int(re.search(r"Failed frames: (\d+)", out).group(1))
    ms = float(re.search(r"Average time per frame: ([\d.]+) ms", out).group(1))
    return {"stage": stage, "sequence": seq_name, "mode": mode, "start": start,
            "ate_cm": 100 * ate, "rot_deg": rot, "rpe_cm": 100 * rpe,
            "obs_per_point": obs / points, "share_3plus": 100 * three / points, "loops": loops,
            "failed": failed, "ms_per_frame": ms}


def measure(stage, jobs, timing):
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    tasks = [(stage, n, s, c, mode, extra, start) for n, s, c in SEQUENCES
             for mode, extra in MODES for start in STARTS]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(lambda t: one_run(*t), tasks):
            rows.append(row)
            print(f"{stage:<5}{row['sequence']:<10}{row['mode']:<10}start {row['start']}: "
                  f"ATE {row['ate_cm']:6.2f} cm  rot {row['rot_deg']:5.2f}°  "
                  f"RPE {row['rpe_cm']:5.2f} cm  obs/pt {row['obs_per_point']:.2f}  "
                  f"3+ {row['share_3plus']:4.1f}%  loops {row['loops']}", flush=True)
    if timing:   # alone, so the time isn't shared with other runs
        for n, s, c in SEQUENCES:
            for mode, extra in MODES:
                ms = one_run(stage, n, s, c, mode, extra, 0, [])["ms_per_frame"]
                for row in rows:
                    if row["sequence"] == n and row["mode"] == mode:
                        row["ms_per_frame"] = ms   # every start: the alone-measured time
                print(f"timing {n} {mode}: {ms:.2f} ms per frame", flush=True)
    with open(f"{OUT}/{stage}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {OUT}/{stage}.csv")


def table():
    data = {}
    for stage in STAGES:
        path = f"{OUT}/{stage}.csv"
        if os.path.exists(path):
            with open(path) as f:
                data[stage] = list(csv.DictReader(f))
    cols = [("ate_cm", "ATE cm"), ("rot_deg", "rot °"), ("rpe_cm", "RPE cm"),
            ("obs_per_point", "obs/pt"), ("share_3plus", "3+ %"), ("loops", "loops"),
            ("ms_per_frame", "ms/frame")]
    print("| Sequence | Mode | Stage | " + " | ".join(c[1] for c in cols) + " |")
    print("|---" * (3 + len(cols)) + "|")
    for n, _, _ in SEQUENCES:
        for mode, _ in MODES:
            for stage, rows in data.items():
                sel = [r for r in rows if r["sequence"] == n and r["mode"] == mode]
                if not sel:
                    continue
                cells = []
                for key, _ in cols:
                    v = np.array([float(r[key]) for r in sel])
                    if key in ("ate_cm", "rot_deg", "rpe_cm"):
                        cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}")
                    elif key == "loops":
                        cells.append(f"{v.mean():.1f}")
                    else:
                        cells.append(f"{v.mean():.2f}")
                print(f"| {n} | {mode} | {stage} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--table"]:
        table()
        sys.exit(0)
    if not args or args[0] not in STAGES:
        print(__doc__)
        sys.exit(1)
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 4
    measure(args[0], jobs, "--timing" in args)
