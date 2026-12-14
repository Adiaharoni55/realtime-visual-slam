"""The gravity plan's map numbers for one or more runs of rtvm_export_cloud on fr1/room.

Usage: python scripts/gravity_metrics.py <run folder> [<run folder> ...]

A run folder holds log.txt (rtvm_export_cloud --compare-poses ... --grid <folder>/map.png
--floor) and, optionally, slam_floor.txt (rtvm_export_cloud --poses <the same compared poses>
--floor: the floor fitted on the SLAM cloud alone, for the SLAM map's tilt).

Prints one row per run: the reference floor (normal, d), its angle to the hint (gravity with
--gravity), points more than 5 cm below the floor, the SLAM floor's angle to the reference
floor (tilt), the maps' median max-height difference, the desk heights and the gap between
the two desks in each map, IoU, and the wall offsets and angles.

Desks: the two largest connected groups of reference cells whose max height is 0.6-0.9 m;
each map's desk height is its median max height over those same cells (the maps share one
grid), and the gap is the difference between the two desks.
"""
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage


def floor_of(text):
    m = re.search(r"Floor: n = \(([-\d.]+), ([-\d.]+), ([-\d.]+)\), d = ([-\d.]+)", text)
    return np.array([float(m.group(i)) for i in (1, 2, 3)]), float(m.group(4))


def angle(a, b):
    return np.degrees(np.arccos(np.clip(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b),
                                        -1, 1)))


def below(text):
    """Points in the height histogram's bins below -0.05 m (and below -0.5)."""
    total = 0
    m = re.search(r"below -0.50\s+(\d+)", text)
    total += int(m.group(1)) if m else 0
    for lo, count in re.findall(r"\[\s*(-[\d.]+),\s*-?[\d.]+\)\s+(\d+)", text):
        if float(lo) < -0.05 - 1e-9:   # bins that end at -0.05 or lower
            total += int(count)
    return total


def desks(folder):
    ref = np.array(Image.open(os.path.join(folder, "map_height_mm.png"))).astype(float) / 1000
    cmp_ = np.array(Image.open(os.path.join(folder, "map_compare_height_mm.png"))).astype(float)
    cmp_ /= 1000
    band = (ref > 0.6) & (ref < 0.9)
    lab, k = ndimage.label(band, structure=np.ones((3, 3)))
    sizes = ndimage.sum(band, lab, range(1, k + 1))
    two = np.argsort(sizes)[::-1][:2] + 1
    out = []
    for img in (ref, cmp_):
        hs = []
        for i in two:
            cells = (lab == i) & (img > 0)
            hs.append(float(np.median(img[cells])))
        out.append(hs)
    return out   # [[ref desk 1, ref desk 2], [slam desk 1, slam desk 2]]


def num(pattern, text, group=1):
    m = re.search(pattern, text)
    return m.group(group) if m else "?"


def row(folder):
    log = open(os.path.join(folder, "log.txt")).read()
    n, d = floor_of(log)
    hint_angle = num(r"Angle to hint: ([\d.]+)", log)
    tilt = "–"
    slam_path = os.path.join(folder, "slam_floor.txt")
    if os.path.exists(slam_path):
        sn, _ = floor_of(open(slam_path).read())
        tilt = f"{angle(n, sn):.2f}"
    (r1, r2), (s1, s2) = desks(folder)
    height = 100 * float(num(r"median \|difference\| ([\d.]+)", log))
    iou_exact = num(r"IoU occupied \(exact cells\):\s+([\d.]+)", log)
    iou_near = num(r"Within 1 cell.*IoU ([\d.]+)", log)
    iou_free = num(r"IoU free \(exact cells\):\s+([\d.]+)", log)
    walls = num(r"Matched walls: median ([\d.]+ cm / [\d.]+ deg)", log)
    matched = num(r"precision\): (\d+ of \d+)", log)
    name = os.path.basename(folder.rstrip("/"))
    return (f"| {name} | ({n[0]:+.4f}, {n[1]:+.4f}, {n[2]:.4f}) {d:+.4f} | {hint_angle} | "
            f"{below(log)} | {tilt} | {height:.1f} | "
            f"{100 * r1:.1f} / {100 * r2:.1f} ({100 * abs(r1 - r2):.1f}) | "
            f"{100 * s1:.1f} / {100 * s2:.1f} ({100 * abs(s1 - s2):.1f}) | "
            f"{iou_exact} / {iou_near} | {iou_free} | {walls} ({matched}) |")


def main():
    print("| Run | Floor n, d (reference) | Angle to hint ° | Points < -5 cm | SLAM tilt ° | "
          "Height diff cm | Desks, reference cm (gap) | Desks, SLAM cm (gap) | "
          "IoU occupied exact / 5 cm | IoU free | Walls, median offset (matched) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for folder in sys.argv[1:]:
        print(row(folder))


if __name__ == "__main__":
    main()
