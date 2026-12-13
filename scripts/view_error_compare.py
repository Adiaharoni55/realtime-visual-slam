"""Two SLAM clouds' errors side by side in Rerun: e.g. before and after map reuse.

Usage: python scripts/view_error_compare.py <gt.ply> <groundtruth.txt>
           <before.ply> <before trajectory> <after.ply> <after trajectory>
           [--max-cm N] [--save <file.rrd>]

Each SLAM cloud is moved into the ground-truth frame by its own single rigid transform (as in
compare_clouds.py) and colored by its same-pixel error: light gray at 0 cm, pure red at N cm or
more (default 10). One 3D view: "before" on the left, "after" shifted to its right, so both
turn together. The clouds must hold the same frames and pixels as the ground-truth cloud
(rtvm_export_cloud with the same --every / --step). Without --save, opens the viewer.
"""
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from compare_clouds import associate, error_colors, read_ply, read_traj, umeyama


def pop_option(args, name, default):
    if name in args:
        i = args.index(name)
        value = args[i + 1]
        del args[i:i + 2]
        return value
    return default


def aligned_error(slam_ply, slam_traj, gt_pts, t_g, p_g):
    """The SLAM cloud in the ground-truth frame and each point's distance to its twin."""
    pts, _ = read_ply(slam_ply)
    if len(pts) != len(gt_pts):
        sys.exit(f"{slam_ply}: {len(pts)} points, ground truth {len(gt_pts)}: not the same pixels")
    t_s, p_s = read_traj(slam_traj)
    i, j = associate(t_s, t_g)
    R, t = umeyama(p_s[i], p_g[j])
    aligned = pts @ R.T + t
    return aligned, np.linalg.norm(aligned - gt_pts, axis=1)


def main():
    args = sys.argv[1:]
    save = pop_option(args, "--save", None)
    max_cm = float(pop_option(args, "--max-cm", "10"))
    if len(args) != 6:
        print(__doc__)
        sys.exit(1)
    gt_ply, gt_traj, before_ply, before_traj, after_ply, after_traj = args

    gt_pts, _ = read_ply(gt_ply)
    t_g, p_g = read_traj(gt_traj)
    before, err_b = aligned_error(before_ply, before_traj, gt_pts, t_g, p_g)
    after, err_a = aligned_error(after_ply, after_traj, gt_pts, t_g, p_g)

    for name, err in (("before", err_b), ("after", err_a)):
        cm = 100 * err
        print(f"{name:<7} median {np.median(cm):5.1f} cm   within 5 cm {100 * (cm <= 5).mean():5.1f} %"
              f"   full red (>= {max_cm:g} cm) {100 * (cm >= max_cm).mean():5.1f} %")

    shift = 1.2 * (before[:, 0].max() - before[:, 0].min())
    title = f"Error: left before, right after (gray 0 -> red {max_cm:g}+ cm)"
    blueprint = rrb.Spatial3DView(origin="/", name=title)
    rr.init("rtvm_error_compare")
    if save:
        rr.save(save)
    else:
        rr.spawn()
    rr.send_blueprint(blueprint, make_active=True, make_default=True)

    radius = 0.005
    rr.log("before/cloud", rr.Points3D(before, colors=error_colors(err_b, max_cm / 100),
                                       radii=radius), static=True)
    rr.log("after", rr.Transform3D(translation=[shift, 0.0, 0.0]), static=True)
    rr.log("after/cloud", rr.Points3D(after, colors=error_colors(err_a, max_cm / 100),
                                      radii=radius), static=True)
    if save:
        print(f"Saved {save} (open with: rerun {save})")


if __name__ == "__main__":
    main()
