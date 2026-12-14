"""Local BA window: accuracy and BA problem size of one window choice, over repeated runs.

Usage: python scripts/ba_window_runs.py <setting> [--jobs N]
         setting: base   the newest 10 keyframes in a row (the default)
                  cov10  the newest keyframe + its 10 most covisible
                  cov15  the newest keyframe + its 15 most covisible
                  cov10r3  cov10 plus the 3 newest
                  base_oracle, cov10_oracle  the same, with loop edges replaced by the
                           ground truth (diagnostics, BA + loops only)
       python scripts/ba_window_runs.py --table      (all settings measured so far)

For fr1/xyz, fr1/desk, fr2/desk and fr1/room, with BA and with BA + loop closure, runs
rtvm_run_vo with --start 0..4 (--ceres-threads 1, so repeated runs are deterministic) and
measures ATE (cm), rotation ATE (deg) and RPE (cm) as map_reuse_runs.py does, plus from ba.csv
the BA problem size (keyframes, free keyframes, observations per problem) and solve time
(mean and 95th percentile, ms; runs share the CPU, so compare times only between settings
measured with the same --jobs).
Results: output/ba_window/<setting>.csv; --table prints mean ± std per setting.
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
SETTINGS = {
    "base": [],
    "cov10": ["--ba-covisible", "10", "--ba-recent", "1"],
    "cov15": ["--ba-covisible", "15", "--ba-recent", "1"],
    "cov10r3": ["--ba-covisible", "10", "--ba-recent", "3"],
    # Diagnostics: loop edges replaced by the ground truth (BA + loops only).
    "base_oracle": ["--oracle-loops"],
    "cov10_oracle": ["--ba-covisible", "10", "--ba-recent", "1", "--oracle-loops"],
}
OUT = "output/ba_window"
FIELDS = ["setting", "sequence", "mode", "start", "ate_cm", "rot_deg", "rpe_cm", "loops",
          "ba_runs", "ba_poses", "ba_free", "ba_obs", "ba_ms", "ba_ms_p95"]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def rmse(evo_output):
    return float(re.search(r"rmse\s+([\d.]+)", evo_output).group(1))


def one_run(setting, seq_name, seq, camera, mode, extra, start):
    out_dir = f"{OUT}/runs/{setting}_{seq_name.replace('/', '_')}_{mode}_{start}"
    out = run(["./build/release/rtvm_run_vo", seq, camera, *extra, *SETTINGS[setting],
               "--ceres-threads", "1", "--start", str(start), "--out", out_dir])
    traj, gt = f"{out_dir}/trajectory.txt", f"{seq}/groundtruth.txt"
    ate = rmse(run(["evo_ape", "tum", gt, traj, "--align"]))
    rot = rmse(run(["evo_ape", "tum", gt, traj, "--align", "--pose_relation", "angle_deg"]))
    rpe = rmse(run(["evo_rpe", "tum", gt, traj, "--align", "--delta", "30", "--delta_unit", "f",
                    "--all_pairs"]))
    loops = int(re.search(r"\((\d+) loops\)", out).group(1))
    ba = np.genfromtxt(f"{out_dir}/ba.csv", delimiter=",", names=True)
    return {"setting": setting, "sequence": seq_name, "mode": mode, "start": start,
            "ate_cm": 100 * ate, "rot_deg": rot, "rpe_cm": 100 * rpe, "loops": loops,
            "ba_runs": len(ba), "ba_poses": ba["poses"].mean(), "ba_free": ba["free"].mean(),
            "ba_obs": ba["observations"].mean(), "ba_ms": ba["ms"].mean(),
            "ba_ms_p95": np.percentile(ba["ms"], 95)}


def measure(setting, jobs):
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    tasks = [(setting, n, s, c, mode, extra, start) for n, s, c in SEQUENCES
             for mode, extra in MODES for start in STARTS
             if not ("--oracle-loops" in SETTINGS[setting] and mode == "BA")]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(lambda t: one_run(*t), tasks):
            rows.append(row)
            print(f"{setting:<8}{row['sequence']:<10}{row['mode']:<10}start {row['start']}: "
                  f"ATE {row['ate_cm']:6.2f} cm  rot {row['rot_deg']:5.2f}°  "
                  f"RPE {row['rpe_cm']:5.2f} cm  loops {row['loops']}  "
                  f"BA {row['ba_free']:.1f}/{row['ba_poses']:.1f} kf, {row['ba_obs']:.0f} obs, "
                  f"{row['ba_ms']:.0f} ms", flush=True)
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
    cols = [("ate_cm", "ATE cm"), ("rot_deg", "rot °"), ("rpe_cm", "RPE cm"), ("loops", "loops"),
            ("ba_free", "free kf"), ("ba_poses", "kf"), ("ba_obs", "obs"), ("ba_ms", "BA ms"),
            ("ba_ms_p95", "BA p95 ms")]
    print("| Sequence | Mode | Setting | " + " | ".join(c[1] for c in cols) + " |")
    print("|---" * (3 + len(cols)) + "|")
    for n, _, _ in SEQUENCES:
        for mode, _ in MODES:
            for setting, rows in data.items():
                sel = [r for r in rows if r["sequence"] == n and r["mode"] == mode]
                if not sel:
                    continue
                cells = []
                for key, _ in cols:
                    v = np.array([float(r[key]) for r in sel])
                    if key in ("ate_cm", "rot_deg", "rpe_cm"):
                        cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}")
                    elif key in ("loops", "ba_free", "ba_poses"):
                        cells.append(f"{v.mean():.1f}")
                    else:
                        cells.append(f"{v.mean():.0f}")
                print(f"| {n} | {mode} | {setting} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--table"]:
        table()
        sys.exit(0)
    if not args or args[0] not in SETTINGS:
        print(__doc__)
        sys.exit(1)
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 4
    measure(args[0], jobs)
