"""Depth scale: TUM's 5000 units per meter vs. TUM's published depth corrections.

Usage: python scripts/depth_scale_runs.py <setting> [--jobs N]
         setting: tum      depth = raw / 5000 for fr2 and fr3 (measured before configs/tum_fr2.yaml
                           got its depth_factor; rerunning it now gives the corrected fr2)
                  fr2ds    fr2 sequences with depth = raw / (5000 * 1.031); fr3 unchanged (ds 1.000)
                  fr1_tum  the fr1 sequences with depth = raw / 5000 (configs/tum_fr1.yaml)
                  fr1ds    the fr1 sequences with depth = raw / (5000 * 1.035)
       python scripts/depth_scale_runs.py --table

fr2 group: fr2/desk (the sequence that showed the problem), fr2/xyz (held out, same camera),
fr3/structure_texture_far (control: TUM's fr3 factor is 1.000, so it must not change).
fr1 group: fr1/desk2 (held out: not used to find the problem), fr1/xyz, fr1/desk, fr1/room.
With BA and with BA + loop closure, --start 0..4, --ceres-threads 1. Besides ATE / rotation /
RPE, reports the scale factor that would best align the trajectory with the ground truth
(evo's Umeyama alignment with scale; 1.000 = no scale error) and the ATE after that alignment.
Results: output/depth_scale/<setting>.csv
"""
import concurrent.futures
import csv
import os
import re
import subprocess
import sys

import numpy as np

SEQUENCES = [
    ("fr2/desk", "data/rgbd_dataset_freiburg2_desk", "fr2"),
    ("fr2/xyz", "data/rgbd_dataset_freiburg2_xyz", "fr2"),
    ("fr3/stf", "data/rgbd_dataset_freiburg3_structure_texture_far", "fr3"),
]
FR1_SEQUENCES = [
    ("fr1/desk2", "data/rgbd_dataset_freiburg1_desk2", "fr1"),
    ("fr1/xyz", "data/rgbd_dataset_freiburg1_xyz", "fr1"),
    ("fr1/desk", "data/rgbd_dataset_freiburg1_desk", "fr1"),
    ("fr1/room", "data/rgbd_dataset_freiburg1_room", "fr1"),
]
SETTINGS = ("tum", "fr2ds", "fr1_tum", "fr1ds")
MODES = [("BA", ["--ba"]), ("BA+loops", ["--ba", "--vocab", "models/orb_vocab.bin"])]
STARTS = [0, 1, 2, 3, 4]
OUT = "output/depth_scale"
# TUM's published depth correction factors ds (file_formats page, "Calibration of the depth
# images"): fr1 1.035, fr2 1.031, fr3 1.000.
FR2_DS = 1.031
FR1_DS = 1.035
FIELDS = ["setting", "sequence", "mode", "start", "ate_cm", "rot_deg", "rpe_cm", "loops",
          "scale", "ate_scaled_cm"]


def camera_config(setting, camera):
    """The camera yaml for this run: the repo's config, or a copy with depth_factor set."""
    path = f"configs/tum_{camera}.yaml"
    ds = {("fr2ds", "fr2"): FR2_DS, ("fr1ds", "fr1"): FR1_DS}.get((setting, camera))
    if ds is None:
        return path
    os.makedirs(OUT, exist_ok=True)
    out = f"{OUT}/tum_{camera}_ds.yaml"
    with open(path) as f, open(out, "w") as g:
        g.write(f.read().rstrip() + f"\ndepth_factor: {5000 * ds:.1f}\n")
    return out


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def rmse(evo_output):
    return float(re.search(r"rmse\s+([\d.]+)", evo_output).group(1))


def one_run(setting, seq_name, seq, camera, mode, extra, start):
    out_dir = f"{OUT}/runs/{setting}_{seq_name.replace('/', '_')}_{mode}_{start}"
    out = run(["./build/release/rtvm_run_vo", seq, camera_config(setting, camera), *extra,
               "--ceres-threads", "1", "--start", str(start), "--out", out_dir])
    traj, gt = f"{out_dir}/trajectory.txt", f"{seq}/groundtruth.txt"
    ate = rmse(run(["evo_ape", "tum", gt, traj, "--align"]))
    rot = rmse(run(["evo_ape", "tum", gt, traj, "--align", "--pose_relation", "angle_deg"]))
    rpe = rmse(run(["evo_rpe", "tum", gt, traj, "--align", "--delta", "30", "--delta_unit", "f",
                    "--all_pairs"]))
    scaled = run(["evo_ape", "tum", gt, traj, "--align", "--correct_scale", "-v"])
    scale = float(re.search(r"Scale correction:\s+([\d.]+)", scaled).group(1))
    loops = int(re.search(r"\((\d+) loops\)", out).group(1))
    return {"setting": setting, "sequence": seq_name, "mode": mode, "start": start,
            "ate_cm": 100 * ate, "rot_deg": rot, "rpe_cm": 100 * rpe, "loops": loops,
            "scale": scale, "ate_scaled_cm": 100 * rmse(scaled)}


def measure(setting, jobs):
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    sequences = FR1_SEQUENCES if setting.startswith("fr1") else SEQUENCES
    for _, _, camera in sequences:
        camera_config(setting, camera)   # write the yaml once, before the threads start
    tasks = [(setting, n, s, c, mode, extra, start) for n, s, c in sequences
             for mode, extra in MODES for start in STARTS]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for row in pool.map(lambda t: one_run(*t), tasks):
            rows.append(row)
            print(f"{setting:<6}{row['sequence']:<10}{row['mode']:<10}start {row['start']}: "
                  f"ATE {row['ate_cm']:6.2f} cm  rot {row['rot_deg']:5.2f}°  "
                  f"RPE {row['rpe_cm']:5.2f} cm  loops {row['loops']}  "
                  f"scale {row['scale']:.3f}  ATE scaled {row['ate_scaled_cm']:5.2f} cm",
                  flush=True)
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
            ("scale", "scale"), ("ate_scaled_cm", "ATE scaled cm")]
    print("| Sequence | Mode | Setting | " + " | ".join(c[1] for c in cols) + " |")
    print("|---" * (3 + len(cols)) + "|")
    for n, _, _ in SEQUENCES + FR1_SEQUENCES:
        for mode, _ in MODES:
            for setting, rows in data.items():
                sel = [r for r in rows if r["sequence"] == n and r["mode"] == mode]
                if not sel:
                    continue
                cells = []
                for key, _ in cols:
                    v = np.array([float(r[key]) for r in sel])
                    if key == "loops":
                        cells.append(f"{v.mean():.1f}")
                    elif key == "scale":
                        cells.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}")
                    else:
                        cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}")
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
