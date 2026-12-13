"""Show the SLAM cloud and the ground-truth cloud side by side in Rerun.

Usage: python scripts/view_clouds.py <slam.ply> <gt.ply> <slam trajectory> <groundtruth.txt>
                                     [--save <file.rrd>]

Tab "Side by side": one 3D view, the SLAM cloud on the left and the ground-truth cloud shifted
to its right, so both turn together. Tab "Separate views": three 3D views, each with its own
camera: the SLAM cloud (its real colors), the ground-truth cloud, and the SLAM cloud colored by
its per-point error (light gray 0 cm -> red 20+ cm). The SLAM cloud is moved into the
ground-truth frame by the same single rigid transform as compare_clouds.py, so the views line up. Without --save, opens the viewer.
"""
import sys

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from compare_clouds import associate, error_colors, read_ply, read_traj, umeyama


def main():
    args = sys.argv[1:]
    save = None
    if "--save" in args:
        i = args.index("--save")
        save = args[i + 1]
        del args[i:i + 2]
    if len(args) != 4:
        print(__doc__)
        sys.exit(1)
    slam_ply, gt_ply, slam_traj, gt_traj = args

    slam_pts, slam_rgb = read_ply(slam_ply)
    gt_pts, gt_rgb = read_ply(gt_ply)
    t_s, p_s = read_traj(slam_traj)
    t_g, p_g = read_traj(gt_traj)
    i, j = associate(t_s, t_g)
    R, t = umeyama(p_s[i], p_g[j])
    slam_aligned = slam_pts @ R.T + t
    slam_path = p_s @ R.T + t

    # Tab 1: one view, the ground-truth cloud shifted along x next to the SLAM cloud, so both
    # turn together. Tab 2: three separate views (each with its own camera).
    shift = 1.2 * (slam_aligned[:, 0].max() - slam_aligned[:, 0].min())
    blueprint = rrb.Tabs(
        rrb.Spatial3DView(origin="/", contents=["+ /slam/**", "+ /gt/**"],
                          name="Side by side (left SLAM, right ground truth)"),
        rrb.Horizontal(
            rrb.Spatial3DView(origin="slam", name="SLAM poses"),
            rrb.Spatial3DView(origin="gt", name="Ground-truth poses"),
            rrb.Spatial3DView(origin="error", name="SLAM error (gray 0 -> red 20+ cm)"),
            name="Separate views",
        ),
        active_tab=0,
    )
    rr.init("rtvm_clouds")
    if save:
        rr.save(save)
    else:
        rr.spawn()
    # Sent explicitly and made active: otherwise the viewer may keep its own (heuristic) layout,
    # one view with all three clouds on top of each other.
    rr.send_blueprint(blueprint, make_active=True, make_default=True)

    radius = 0.005
    rr.log("slam/cloud", rr.Points3D(slam_aligned, colors=slam_rgb, radii=radius), static=True)
    rr.log("slam/path", rr.LineStrips3D([slam_path], colors=[255, 140, 0]), static=True)
    # Only moves the ground truth in the side-by-side tab: its own view has its own camera.
    rr.log("gt", rr.Transform3D(translation=[shift, 0.0, 0.0]), static=True)
    rr.log("gt/cloud", rr.Points3D(gt_pts, colors=gt_rgb, radii=radius), static=True)
    rr.log("gt/path", rr.LineStrips3D([p_g], colors=[40, 110, 255]), static=True)
    if len(slam_pts) == len(gt_pts):   # same frames and pixels: point k is the same pixel
        err = np.linalg.norm(slam_aligned - gt_pts, axis=1)
        rr.log("error/cloud", rr.Points3D(slam_aligned, colors=error_colors(err), radii=radius),
               static=True)
    if save:
        print(f"Saved {save} (open with: rerun {save})")


if __name__ == "__main__":
    main()
