# Tour of the Rerun recordings

Four recordings show the system at work. Each opens in its own layout.

```bash
pip install rerun-sdk==0.44.0          # the viewer; must match the recordings' version
rerun fr2_desk.rrd
```

Or open them in the browser with the links at the top of the README; nothing to install.
The commands that build them: [reproduce.md](reproduce.md#rerun-recordings). The SLAM recordings start playing when opened; if one opens at the end, press ⏮ then ▶.

In the three SLAM recordings, keep the timeline (bottom left) on **playback**: on that timeline
the loop-closure correction is animated.

## fr2_desk.rrd: tracking and loop closure

A handheld camera circles a desk (TUM fr2/desk, 2,965 frames).

- **3D scene:** shown in SLAM's own frame (the first camera, turned Z up). The estimated
  camera path (blue) against motion-capture ground truth (gray, moved into SLAM's frame at the
  first frame, for comparison only),
  keyframes (orange arrows), and the dense map: each new keyframe adds a colored patch from
  its depth image, placed by its SLAM pose. When BA or a loop closure moves a keyframe, its
  patch moves with it.
- **Camera:** ORB features, green = agree with the estimated pose, red = rejected match,
  gray = unmatched.
- **Plots:** inliers per frame, position error, processing time per frame.
- **Look at playback ~2550–2700.** The camera returns to its start, a loop closure is found
  (yellow line) and the pose graph is optimized: the path slides onto the ground truth, and
  the error drops from about 11 cm to 1 cm. The faded blue line is the path before the
  correction. Watch the desk: before the snap its edges are doubled (the drifted patches
  don't line up with the first ones); during the snap they slide together.
- The straight gray segment on the right is a gap in the motion-capture data, not the
  camera's path.

## fr3_walking.rrd: people in the scene

Two people walk in front of a desk (TUM fr3/walking_xyz).

- **Magenta:** people found by the segmentation network; no features and no dense-map
  points are taken there, so the people leave no trails in the 3D scene (the dense map leaves
  people out in every recording when the model is there, also without `--mask`).
- **Look at frames 150–400.** When people fill most of the view, too few static features
  remain: inliers drop, frames fail (see the events log), and the error jumps. A documented
  limit; see the [failure analysis](failure-analysis.md).

## fr1_room.rrd: a whole room

The handheld camera goes once around TUM fr1/room, an office, and back to where it started.

- **The dense map** grows keyframe by keyframe; at each accepted loop (47) the drifted part
  snaps back onto the rest of the room.
- **Compare with the gray path** (motion capture): this run's error is 6.9 cm (ATE).
- The poses of this run are the ones `fr1_room_map.rrd` is built from.

## fr1_room_map.rrd: the room map

A static map of TUM fr1/room, built from the depth images and SLAM's own poses (5 cm cells),
turned so the walls run along the axes.

- **3D:** the floor the camera saw; obstacles as boxes up to their height (capped at 1.2 m),
  colored by furniture label (red: chairs, green: plant); walls (teal); an A* path (green)
  for a round robot of 14 cm radius; light orange floor is too close to obstacles for it.
- **Magenta ring:** the narrowest point of the route, 0.141 m from an obstacle. A wider
  robot can't pass.
- **2D:** the same map from above.
- Turn on `world/cloud` (eye icon) to compare with the raw point cloud.
