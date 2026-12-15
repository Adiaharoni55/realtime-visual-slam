"""Viewer layouts (Rerun blueprints) for the demo recordings.

Usage: python scripts/make_blueprint.py [out_dir]     (default: output/blueprints)
       rerun output/fr2_desk.rrd output/blueprints/slam.rbl
       rerun output/fr1_room_map.rrd output/blueprints/map.rbl

Writes two blueprints for application id "rtvm" (rerun-sdk must match the C++ SDK version):

  slam.rbl  for rtvm_run_vo recordings (fr2_desk, fr3_walking): the 3D scene large on the
            left (the dense map growing one keyframe patch at a time, the path, keyframes,
            gray ground truth); the camera image (keypoints, mask) and the event log on the
            right; the plots below, one view each. Plays on the "playback" timeline, so the loop-closure
            snap is animated.
  map.rbl   for rtvm_export_cloud --rrd recordings (fr1_room_map): the 3D map on the left,
            the 2D map (labels, walls, path) on the right.
"""
import os
import sys

import rerun.blueprint as rrb

out_dir = sys.argv[1] if len(sys.argv) > 1 else "output/blueprints"
os.makedirs(out_dir, exist_ok=True)

slam = rrb.Blueprint(
    rrb.Vertical(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/world", name="3D scene"),
            rrb.Vertical(
                rrb.Spatial2DView(origin="/world/camera/image", name="camera"),
                rrb.TextLogView(origin="/events", name="events"),
                row_shares=[2, 1],
            ),
            column_shares=[2, 1],
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(origin="/plots/inliers", name="PnP inliers"),
            rrb.TimeSeriesView(origin="/plots/position_error_cm", name="position error (cm)"),
            rrb.TimeSeriesView(origin="/plots/frame_ms", name="frame time (ms)"),
        ),
        row_shares=[3, 1],
    ),
    # Plays on open, looping: the viewer would otherwise open at the end, the map already built.
    rrb.TimePanel(timeline="playback", play_state="playing", loop_mode="all"),
    collapse_panels=True,
)
slam.save("rtvm", os.path.join(out_dir, "slam.rbl"))

room_map = rrb.Blueprint(
    rrb.Horizontal(
        # Steeply from above (south side), so the height boxes rise toward the viewer and the
        # bottleneck ring at the narrow passage isn't hidden behind the middle desk.
        rrb.Spatial3DView(
            origin="/world",
            name="3D map",
            eye_controls=rrb.EyeControls3D(
                position=[0.3, -3.0, 6.5], look_target=[0.0, -0.3, 0.0], eye_up=[0.0, 0.0, 1.0]
            ),
            # The raw cloud starts hidden (it covers the map); its eye icon shows it.
            overrides={"world/cloud": rrb.EntityBehavior(visible=False)},
        ),
        rrb.Spatial2DView(origin="/map", name="2D map: labels, walls, path"),
        column_shares=[3, 2],
    ),
    collapse_panels=True,
)
room_map.save("rtvm", os.path.join(out_dir, "map.rbl"))

print(f"Saved {out_dir}/slam.rbl and {out_dir}/map.rbl")
