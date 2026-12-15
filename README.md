# Real-Time Visual SLAM

**Camera tracking and robot-vacuum-style room maps, shown live in 3D.**

[![CI](https://github.com/Adiaharoni55/realtime-visual-slam/actions/workflows/ci.yml/badge.svg)](https://github.com/Adiaharoni55/realtime-visual-slam/actions/workflows/ci.yml)

https://github.com/user-attachments/assets/58341253-a5f9-4778-b37c-4a737bf82112

*Loop closure on TUM fr2/desk: back at its start, the camera recognizes the place, and the pose graph pulls the drifted path (blue) onto the ground truth (gray), and the dense map, built live from SLAM's keyframes, pulls together with it. The live position error drops from 11 cm to 1 cm.*

![The room map of TUM fr1/room in Rerun: obstacles rise to their height, colored by furniture label (red: chairs), walls in teal, an A* path in green for a 14 cm robot, and the narrowest point (magenta ring). Right: the same map from above.](docs/images/fr1_room_map_rerun.png)

*The room map of TUM fr1/room in Rerun: obstacles at their height, colored by furniture label (red: chairs), walls in teal, an A\* path for a 14 cm robot, and the narrowest point (magenta ring); right, the same map from above.*

**Open the recordings in your browser** (Rerun web viewer, nothing to install):

- [fr2/desk: tracking and the loop-closure snap](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr2_desk.rrd) (26 MB)
- [fr3/walking_xyz: people masked out, and where tracking fails](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr3_walking.rrd) (14 MB)
- [fr1/room: the occupancy map with labels, walls, heights and an A\* path](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr1_room_map.rrd) (9 MB)

What to look at in each: [tour of the recordings](docs/tour.md).

A real-time C++17 SLAM system that tracks an RGB-D camera and maps a room, the way a robot vacuum does: a top-down occupancy map of walls, furniture and free floor, with paths planned around obstacles. A deep-learning model (ONNX Runtime in C++) segments people, so tracking ignores them, and furniture, so the map is labeled. Every stage is shown in [Rerun](https://rerun.io), and everything is evaluated against TUM RGB-D ground truth.

## Key results

| What | Result |
| --- | --- |
| Loop closure (fr2/desk, held out from the vocabulary) | ATE 7.1 → 3.2 cm (2.2×); with BA 1.9 cm |
| fr2 depth calibration (TUM's published correction) | held-out fr2/xyz ATE 1.33 → 0.46 cm (2.9×); fr2/desk 5.8 → 1.9 cm |
| BA + loop closure (fr1/room) | ATE 30.3 → 6.9 cm (4.4×) |
| Map-point reuse (fr1/room, BA + loop closure) | ATE 9.3 → 6.9 cm, rotation 4.8° → 2.6° |
| Person masking (fr3/walking_xyz) | 2× the correct loops (12 → 23, none wrong); ATE not reliably better |
| Room map vs. motion-capture map (fr1/room) | Occupied cells IoU 0.96 within 5 cm (0.91 before map-point reuse) |
| Real time (fr2/desk, BA + loop closure) | 38 → 118 FPS, worst pause 222 → 16 ms, 0 frames over 33 ms |
| With masking, simulated 30 FPS camera (fr3) | 23 FPS tracked, 21% of frames dropped, 87 ms latency |
| Tested | 187 unit tests; CI on Linux, macOS and Windows, plus ThreadSanitizer; a Docker image that runs the tracking table |

## How it works

- **Tracking:** ORB features (outside the person mask) matched to the current keyframe; PnP + RANSAC on depth-backprojected points gives the pose in metric scale. A new keyframe after 5 cm, 5° or too few inliers; a sanity check rejects impossible jumps.
- **Local bundle adjustment:** the newest 10 keyframes and their map points (Ceres, Huber loss, reprojection and depth residuals), optionally solved on a background thread on a copy of the window.
- **Map-point reuse:** each new keyframe re-finds the points of its local map (covisible and recent keyframes) by projection and descriptor matching, so a point is observed by more keyframes instead of being created again; observations BA can't fit are dropped.
- **Loop closure:** an ORB vocabulary trained with DBoW2 (own tool, binary format), bag-of-words place recognition, PnP verification, a consistency check against odometry, and an SE(3) pose graph.
- **Person masking:** DeepLabV3-MobileNetV3 exported to ONNX (max difference to PyTorch 1.6e-5) and run from C++ with ONNX Runtime. No keypoints inside the dilated person mask; the same model labels the furniture in the room map.
- **Occupancy map:** floor plane by sequential RANSAC, a log-odds grid with ray casting, furniture labels from per-frame votes, heights, Manhattan walls, A\* paths with the robot's radius, and a cell-by-cell comparison of two maps (IoU).
- **Real-time threads:** loading, segmentation and tracking as a pipeline over bounded queues; bundle adjustment on a background thread (snapshot, solve, apply); a simulated camera that drops the oldest frame when it can't keep up.
- **Visualization:** live or recorded in Rerun, built from SLAM's own output in its own frame (ground truth is only the gray comparison path): camera image with keypoint roles and mask, trajectory against ground truth, keyframes, map points, loop edges, plots, and the loop-closure correction animated.
- **Evaluation and testing:** ATE/RPE with evo, several runs wherever a single one can mislead, a [failure analysis](docs/failure-analysis.md); GoogleTest with synthetic scenes of known answer, ASan/UBSan, ThreadSanitizer, CI on three systems, Docker.

Architecture, threads and ownership, and each design decision with the measurement behind it: [docs/design.md](docs/design.md).

## Quick start

You need the code, one TUM RGB-D sequence, and an ORB vocabulary (trained from the data: 7 s from one sequence, 15 s from three). Then either Docker or a native build.

**1. Code and data.** fr1/xyz is the smallest sequence (450 MB); fr2/desk (1.9 GB) is the one with the big loop.

```bash
git clone https://github.com/Adiaharoni55/realtime-visual-slam.git && cd realtime-visual-slam
mkdir -p data models && cd data
curl -LO https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz && tar -xzf rgbd_dataset_freiburg1_xyz.tgz
cd ..
```

Other sequences come from the [TUM download page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) the same way (`freiburg2/rgbd_dataset_freiburg2_desk.tgz`, ...). The results below use fr1/xyz, fr1/desk, fr1/room and fr2/desk, plus the fr3 sequences walking_xyz, sitting_xyz and structure_texture_far for dynamic scenes.

**2a. With Docker** ([Docker Desktop](https://www.docker.com/products/docker-desktop/), or colima on a Mac; nothing else to install). The first build compiles OpenCV and Ceres, 15–60 min depending on the machine, and runs the unit tests:

```bash
docker build -t rtvm .
# The vocabulary. One sequence works; the README's numbers use fr1/xyz, fr1/desk and fr1/room
docker run --rm --entrypoint rtvm_train_vocab -v "$PWD/data:/data" -v "$PWD/models:/models" rtvm \
    /models/orb_vocab.bin /data/rgbd_dataset_freiburg1_xyz
# Run the four configurations of the tracking table and compare with this README
docker run --rm -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/output:/output" rtvm fr1_xyz
```

The last argument can be `fr1_xyz`, `fr1_desk`, `fr2_desk`, `fr1_room`, `fr3_walking` or `all` (every sequence found in `data/`). The data and models are mounted, never copied into the image. Linux results differ slightly from this README's macOS numbers: see [Reproducibility](#reproducibility).

**2b. Native build.** Needs a C++17 compiler (Clang, GCC or MSVC), CMake ≥ 3.25, Ninja, [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set (on macOS also `brew install pkg-config`), and `pip install evo` for the evaluation. vcpkg builds the dependencies on the first configure.

```bash
cmake --preset release && cmake --build --preset release
ctest --test-dir build/release --output-on-failure
./build/release/rtvm_train_vocab models/orb_vocab.bin data/rgbd_dataset_freiburg1_xyz
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_xyz configs/tum_fr1.yaml
evo_ape tum data/rgbd_dataset_freiburg1_xyz/groundtruth.txt output/trajectory.txt --align
```

**Optional: the segmentation model** (for `--mask` and the map's furniture labels, which turn on by themselves once it's there): `pip install torch torchvision onnx onnxruntime pillow`, then `python scripts/export_segmentation.py` writes `models/deeplabv3_mobilenet.onnx` (44 MB) and checks it against PyTorch.

## Usage

### Tracking: `rtvm_run_vo`

```bash
./build/release/rtvm_run_vo <TUM folder> <camera yaml> [options]
```

The camera file matches the sequence: `configs/tum_fr1.yaml`, `tum_fr2.yaml` or `tum_fr3.yaml`. By default it runs the full system, for the best accuracy: tracking, local bundle adjustment, and loop closure with `models/orb_vocab.bin` (off, with a message, if the file isn't there).

| Option | What it does | When to use it |
| --- | --- | --- |
| `--realtime` | Frames arrive at their recorded times, like a 30 FPS camera, and the oldest is dropped when behind; loading, masking and tracking run on their own threads, BA in the background | To see how the system behaves live: no frame waits for BA (0 frames over 33 ms on fr2/desk). On fast motion (fr1) it's a little less accurate |
| `--mask` | Ignores keypoints on people (needs `models/deeplabv3_mobilenet.onnx`) | Scenes with people walking (fr3/walking); it costs ~40 ms per frame |
| `--no-ba`, `--no-loops` | Turn off bundle adjustment or loop closure | Only to compare (the tracking table) |
| `--viz`, `--rrd <file>` | Show the run live in Rerun, or save a recording to share (build with `-DRTVM_WITH_RERUN=ON`; viewer: `pip install rerun-sdk==0.44.0`) | To watch the map and the loop-closure snap |
| `--start <n>` | Skip the first n frames | Repeated runs (n = 0..4): almost the same data, different keyframes |
| `--out <dir>`, `--models <dir>` | Where results go (default `output`) and where the vocabulary and model are (default `models`) | Several runs at once; Docker |

**Output** (in `output/`): `trajectory.txt` (after loop closure) and `trajectory_vo.txt` (before), both in TUM format for evo; `stats.csv` (per frame: matches, inliers, keyframes, loops, the time of each stage); `loops.csv` (accepted loops). `python scripts/profile_table.py` turns `stats.csv` into a timing table, `python scripts/plot_stats.py` into a plot.

### Room map: `rtvm_export_cloud`

Builds the top-down occupancy map of a room from the depth images and SLAM's camera poses, so run `rtvm_run_vo` on the sequence first. The example needs the fr1/room sequence:

```bash
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --robot-radius 0.14 --path 2.6 0.1 -0.2 2.6
```

Like `rtvm_run_vo`, it never needs ground truth. By default it uses SLAM's poses (`output/trajectory.txt`), finds the floor with gravity from the accelerometer (when the camera file has `R_cam_acc` and the sequence has `accelerometer.txt`: fr1), labels the furniture (when `models/deeplabv3_mobilenet.onnx` is there), turns the map so the walls run along the image axes, and plans a path from the first camera position to the farthest free cell. It writes `output/map/`: the map images (`map*.png`: grid, heights, labels, walls, path) and the colored point cloud (`cloud.ply`).

| Option | What it does | When to use it |
| --- | --- | --- |
| `--poses <file>` | Builds the map from these poses instead (any TUM-format trajectory) | Another run's trajectory, or `<TUM folder>/groundtruth.txt` for the reference map |
| `--compare-poses <file>` | Also builds the map from these poses, on the same grid and floor, and compares the two (IoU, heights, walls) | To measure what SLAM's pose errors do to the map ([docs/reproduce.md](docs/reproduce.md#occupancy-map)) |
| `--path x0 y0 x1 y1`, `--robot-radius <m>` | The path's start and goal on the floor (meters), and the robot's radius (default 0.2) | Planning a specific route |
| `--rrd <file>` | Also saves the map in 3D as a Rerun recording | To look around the room |
| `--no-gravity` | Takes "up" from the cameras' orientation instead of the accelerometer | Only to compare with the old behavior |
| `--out <dir>`, `--models <dir>` | Output folder (default `output/map`) and model folder (default `models`) | |

The commands behind every table and image are in [docs/reproduce.md](docs/reproduce.md).

## Results

All on [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), release build on an Apple M4 Pro. ATE is the RMSE of the absolute trajectory error after a best-fit alignment ([evo](https://github.com/MichaelGrupp/evo) `--align`), in cm.

### Tracking and loop closure

| Sequence | Odometry | + local BA | + loop closure | + BA + loop closure |
| --- | --- | --- | --- | --- |
| fr1/xyz* | 5.0 | 1.6 | **1.3** | 1.4 |
| fr1/desk* | 6.5 | 3.7 | 4.1 | **3.0** |
| fr2/desk† | 7.1 | 4.5 | 3.2 | **1.9** |
| fr1/room* | 30.3 | 21.8 | 9.8 | **6.9** |

\* in the ORB vocabulary's training set; fr2/desk is held out.
† with TUM's published fr2 depth correction ([Depth calibration](#depth-calibration-fr2)); before it: 13.3, 8.6, 4.6, 5.8.

Loop closure alone cuts the error by 2.2× on fr2/desk and 3.1× on fr1/room (3.8× and 4.4× with BA). PnP verification rejected all 12 false loop candidates on fr1/room. On a scene with repeating texture (fr3/structure_texture_far), one false loop still passed with 51 inliers and pushed ATE to 41.7 cm; a consistency check against odometry now rejects it, without rejecting any loop on the four sequences above. Before the fr2 depth correction, BA + loop closure was worse than loop closure alone on fr2/desk (5.8 vs. 4.6 cm); most of that was a 3% scale error in the depth, which no back end can remove ([failure analysis, section 13](docs/failure-analysis.md#13-the-largest-remaining-error-depth-scale-not-the-back-end)). On fr3/structure_texture_far, BA + loop closure is still worse than BA alone, because its loop edges are imprecise and the pose graph weights all edges equally.

![Accepted loop candidates on the true path of fr2/desk](docs/images/fr2_desk_loop_pairs.png)
![fr2/desk with loop closure: the loop closes](docs/images/fr2_desk_map_loop.png)

### Map-point reuse

Before v1.1, each keyframe matched only its predecessor, so a point seen again later was created again: points had 1.3 observations on average, and only 5–10% were seen by 3 or more keyframes, which gives bundle adjustment little to work with. Now each new keyframe re-finds the points of its local map, and points are seen by 1.8–2.5 keyframes (20–26% by 3 or more). BA + loop closure, mean ± std over 5 runs (starting at frames 0–4):

| Sequence | ATE before | ATE after | Rotation before | Rotation after |
| --- | --- | --- | --- | --- |
| fr1/xyz | 1.38 ± 0.01 cm | 1.40 ± 0.02 cm | 1.73° | 1.86° |
| fr1/desk | 3.63 ± 0.01 cm | 2.97 ± 0.02 cm | 3.91° | 3.15° |
| fr2/desk† | 2.34 ± 0.01 cm | 1.89 ± 0.01 cm | 2.05° | 1.75° |
| fr1/room | 9.34 ± 0.22 cm | 6.90 ± 0.02 cm | 4.79° | 2.60° |

† with the fr2 depth correction; before it: 6.13 ± 0.03 → 5.77 ± 0.03 cm, 1.98° → 1.90°.

With local BA alone, the gain is larger (fr1/room 28.9 → 21.7 cm, fr1/xyz 3.9 → 1.6 cm). The dense cloud of fr1/room built from SLAM poses moves closer to the one from motion-capture poses (median per-pixel distance 10.1 → 6.6 cm). The price is time: each BA window has more observations, so sequential processing takes 27–43 ms per frame instead of 20–26 ms. Two further stages were tried and dropped, refining every frame's pose on the local map (unstable between runs) and merging points after loop closure with a full BA (fr2/desk 6.1 → 7.5 cm, before the depth correction): [map reuse](docs/map-reuse.md), [failure analysis, section 12](docs/failure-analysis.md#12-map-reuse-per-frame-refinement-and-fusion-after-loops-didnt-help).

### Depth calibration (fr2)

Every fr2 trajectory came out 3–4% too large, the same in every run and already before BA and loops. TUM publishes a depth correction per camera (fr2: 1.031) but says the depth images are already corrected; the measurements say fr2's aren't. fr2 now uses depth = raw / (5000 × 1.031) (`depth_factor` in `configs/tum_fr2.yaml`). The factor is TUM's, not fitted, and was judged on fr2/xyz, which wasn't used to find the problem; fr3 is the control. Mean ± std over 5 runs, ATE in cm; "scale" is the factor that would best align the trajectory with the ground truth (1 = no scale error):

| Sequence | Mode | Depth / 5000 | Depth / (5000 × 1.031) | Scale |
| --- | --- | --- | --- | --- |
| fr2/xyz (held out) | BA | 1.12 ± 0.01 | **0.49 ± 0.01** | 0.973 → 1.002 |
| fr2/xyz (held out) | BA + loop closure | 1.33 ± 0.03 | **0.46 ± 0.02** | 0.967 → 0.997 |
| fr2/desk (showed the problem) | BA + loop closure | 5.77 ± 0.03 | 1.89 ± 0.01 | 0.970 → 0.999 |
| fr3/structure_texture_far (control) | BA + loop closure | 6.10 ± 0.05 | unchanged | 1.023 |

With the scale aligned, ATE hardly changes (fr2/xyz 0.47 → 0.45 cm): the gain is calibration, not a new algorithm. Rotation error on fr2/xyz with loops rises slightly (1.59° → 1.71°). fr1 stays uncorrected: its sequences want different factors (1.02–1.05), so there's no defensible constant, and TUM's fr1 factor (1.035) goes the wrong way (held-out fr1/desk2: 4.5 → 6.7 cm). Found by ruling out the back end first: a covisibility window for BA didn't help, and neither did replacing the loop edges with the ground truth (a diagnostic): [failure analysis, section 13](docs/failure-analysis.md#13-the-largest-remaining-error-depth-scale-not-the-back-end).

### Dynamic scenes

TUM fr3 sequences with people walking or sitting, and a static scene as a control. Mean ± std over 5 runs (starting at frames 0–4), in cm; "Loops" is the mean number of accepted loops, none of them wrong against the ground truth.

| Sequence | Configuration | ATE | RPE (30 frames) | Loops | Failed frames |
| --- | --- | --- | --- | --- | --- |
| walking_xyz | odometry | 18.37 ± 0.02 | 12.16 ± 0.01 | – | 107 |
| | odometry + mask | 20.55 ± 0.19 | 11.30 ± 0.01 | – | 107 |
| | loop closure | 12.15 ± 0.03 | 11.27 ± 0.01 | 12 | 107 |
| | loop closure + mask | 13.47 ± 2.96 | 10.56 ± 0.26 | 23 | 107 |
| sitting_xyz | odometry | 19.29 ± 0.03 | 5.07 ± 0.00 | – | 55 |
| | odometry + mask | 13.06 ± 0.01 | 5.47 ± 0.00 | – | 53 |
| | loop closure | 4.21 ± 0.01 | 3.78 ± 0.01 | 39 | 55 |
| | loop closure + mask | 4.87 ± 0.02 | 4.54 ± 0.01 | 84 | 53 |
| structure_texture_far (static) | odometry | 8.54 ± 0.51 | 2.79 ± 0.06 | – | 0 |
| | odometry + mask | 5.41 ± 0.23 | 2.47 ± 0.06 | – | 0 |
| | local BA | 1.13 ± 0.03 | 1.43 ± 0.01 | – | 0 |
| | loop closure | 5.81 ± 0.18 | 4.42 ± 0.04 | 6 | 0 |
| | BA + loop closure | 6.10 ± 0.05 | 3.93 ± 0.01 | 6 | 0 |

Masking doubles the number of correct loops and slightly lowers RPE on walking_xyz, but it doesn't reliably improve ATE: most tracking failures happen while the camera faces the ceiling, which masking can't help. One configuration is bimodal (walking, loop closure + mask: 10.1 or 15.5 cm), which is why these are 5-run statistics. Segmentation takes 35–43 ms per image on the CPU.

### Occupancy map

TUM fr1/room, every 10th frame, 5 cm cells, built from SLAM's own poses (BA + loop closure) and turned so the walls run along the image axes.

![fr1/room: labeled occupancy map with walls (teal) and an A* path (green) for a 0.14 m robot. The magenta ring marks the narrowest point, 0.141 m from an obstacle.](docs/images/fr1_room_map.png)

*Free floor white, obstacles black, unknown gray; chairs red, monitors amber, the plant green; light orange: free floor too close to an obstacle for the robot. Teal: walls; green: an A\* path for a 0.14 m robot; magenta ring: the narrowest point.*

The floor is found by sequential RANSAC (the lowest large horizontal plane, so a desk with more points doesn't win), within 5° of gravity from the Kinect's accelerometer. Every depth point updates a log-odds grid: free along its ray, occupied where it hits something 0.10–1.80 m above the floor. Walls are lines fitted to the faces of tall cells and snapped to the room's right angles; A\* plans with obstacles inflated by the robot's radius. Each occupied cell gets one furniture vote per frame from the segmentation model.

**Gravity finds the floor where the camera's orientation can't.** Without an accelerometer, "up" comes from the cameras' average orientation, but a handheld camera looks down at the desk: that hint is 27–44° from vertical on fr1/xyz, fr1/desk and fr1/desk2, outside the 20° the fit allows, and no floor was found on any of them. With gravity, all three have a floor, with the desks 0.70–0.75 m above it, checked visually in the point clouds. On fr1/room, the floor and the map are unchanged. The original accuracy rule (a better SLAM map on fr1/room) didn't pass; this robustness result was measured afterwards ([failure analysis, section 15](docs/failure-analysis.md#15-gravity-from-the-accelerometer-a-sure-floor-but-no-better-room-map)). fr2 and fr3 have no usable accelerometer calibration, so they still use the cameras' orientation.

**SLAM map vs. reference map** (the same code run on the motion-capture poses, so this measures what SLAM's pose errors do to the map; for this comparison only, the SLAM poses are first aligned to the ground truth with evo):

| Measure | Without map-point reuse | With it (default) |
| --- | --- | --- |
| Occupied cells, IoU | 0.61 exact, 0.91 within 5 cm (one cell) | 0.69 exact, **0.96 within 5 cm** |
| Free cells, IoU | 0.66 | 0.75 |
| Max height, median difference | 8.6 cm | 5.7 cm |
| Walls, median offset | 10.6 cm / 1.2° (8 of 9 matched) | 10.6 cm / 4.8° (5 of 6 matched) |
| Room length | 5.43 m reference, 5.34 m SLAM | 5.44 m reference, 5.33 m SLAM |

The cell errors are mostly shifts of 1–2 cells. The walls are the least stable measure: they're fitted on 5 cm cells of a grid that covers both maps, so a different SLAM map shifts the reference map's cells too, and the reference itself gets 7 walls in one run and 5 in the other. The cell IoUs are the reliable comparison.

### Visualization

With the Rerun build, any run can be watched live or saved as a recording. The three recordings at the top of this page open in the browser, each in its own layout: the 3D scene, the camera image with keypoints and the person mask, the trajectory against ground truth, an event log and plots for SLAM; the map in 3D and 2D for the room.

| Recording | Frames | What it shows |
| --- | --- | --- |
| [fr2/desk](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr2_desk.rrd) | 2,965 | tracking, the dense map growing keyframe by keyframe, and the loop-closure snap |
| [fr3/walking_xyz](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr3_walking.rrd) | 827 | people masked out; tracking fails in frames 150–400 while the camera faces the ceiling |
| [fr1/room (map)](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr1_room_map.rrd) | 137 used | labels, heights, walls, an A\* path and the narrowest point |

The dense map grows live: each keyframe adds a patch of its depth image (every 16th pixel, people masked out), placed by its SLAM pose, and the patch moves whenever BA or a loop closure moves the keyframe. At each loop closure, a copy of the pose graph is optimized and the correction is animated; tracking itself is unchanged (identical trajectories with and without the viewer). Logging takes under 1 ms per frame: the live viewer runs at 82 FPS on fr2/desk with every thread on. Published recordings are compacted from 288 to 26 MB (fr2/desk), mainly by logging images every 4th frame at half size. What to look for in each: [tour of the recordings](docs/tour.md).

### Real-time performance

Median of 5 runs on AC power (ATE: mean ± std). fr2/desk with BA and loop closure; fr3/walking_xyz with loop closure and masking. "Pose gap" is the time between two consecutive poses: the pause a robot would see. Measured with v1.3, where the pipeline and async BA were separate options; `--realtime` now turns both on together, with the simulated 30 FPS camera.

| Config | Throughput | Latency mean / p95 | Pose gap p95 / worst | Frames > 33 ms | Frames dropped | ATE | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr2: sequential | 37.6 FPS | 27 / 112 ms | 112 / 222 ms | 362 of 2965 | – | 1.89 cm | 459 MB |
| fr2: pipeline | 49.8 FPS | 100 / 199 ms | 108 / 240 ms | 362 of 2965 | – | 1.89 cm | 467 MB |
| fr2: async BA | 64.6 FPS | 15 / 19 ms | 19 / 23 ms | 0 of 2965 | – | 2.28 ± 0.05 cm | 477 MB |
| fr2: pipeline + async BA | **118.1 FPS** | 42 / 49 ms | **12 / 16 ms** | **0 of 2965** | – | 2.94 ± 0.14 cm | 478 MB |
| fr3 + mask: sequential | 15.3 FPS | 65 / 71 ms | 71 / 114 ms | 827 of 827 | – | 15.85 cm | 600 MB |
| fr3 + mask: simulated 30 FPS camera | 22.5 FPS | 87 / 106 ms | 56 / 98 ms | 639 of 652 | 21.2% | 12.30 ± 2.53 cm | 558 MB |

Each frame moves through the pipeline's threads and is never shared; bundle adjustment works on a copy of its window in the background, so the only locks are inside the queues. Without map-point reuse, all threaded modes stay within 0.1 mm ATE of the single-threaded code. With it, async BA lands each result a few frames later, so the next keyframes re-find slightly different points, and ATE varies between runs. Here it's worse than sequential (2.3–2.9 cm against 1.9 cm), because the benchmark feeds frames as fast as tracking runs: each BA result lands about 26 frames late, and many jobs are dropped. With the simulated 30 FPS camera (`--realtime`), results land 4–5 frames late and fr2/desk matches sequential: 1.89 ± 0.01 cm. On fr1, where the camera moves faster, a gap remains (fr1/room 8.2 against 6.9 cm). Moving the keyframes made after a BA snapshot along with its result didn't fix it: it made fr1/room worse ([failure analysis, section 14](docs/failure-analysis.md#14-async-ba-the-delay-not-the-method-costs-accuracy)). The pipeline raises throughput, but on its own it also raises latency (frames wait in full queues: Little's law); what removed the pauses was moving bundle adjustment off the tracking thread. With masking, segmentation can't keep up with 30 FPS: the simulated camera drops 21% of frames, with no accuracy loss observed (ATE stays within this sequence's known 9–16 cm spread). Details: [design](docs/design.md).

### Reproducibility

The Docker image runs the tracking table's configurations on Linux with one command ([Quick start](#quick-start)), for arm64 and x86-64. Linux and macOS are each deterministic, but they don't give identical single runs: compiler rounding differences most likely flip a few RANSAC inlier decisions, and the trajectories drift apart. With loop closure, the difference is up to 0.7 cm (fr2/desk, before the depth correction: 6.13 ± 0.03 cm on macOS, 5.80 ± 0.11 cm on Linux over 5 runs); odometry alone, which only accumulates error, differs more (fr1/room: 30.3 vs. 23.0 cm). The conclusions are the same on both. Full comparison (measured with v1.0, before map-point reuse): [failure analysis, section 11](docs/failure-analysis.md#11-linux-and-macos-give-different-single-runs).

## Limitations

- **Recorded data only:** evaluated on TUM RGB-D sequences, with the camera simulated at its recorded timestamps; no live camera.
- **Masking isn't real-time on a CPU:** segmentation (~43 ms) can't keep up with 30 FPS, so 21% of frames are dropped.
- **Masking doesn't reliably improve ATE,** though it doubles the correct loops; most failures on walking_xyz happen while the camera faces the ceiling.
- **BA + loop closure** is worse than BA alone on fr3/structure_texture_far: its loop edges are imprecise, and pose-graph edges are weighted equally, not by their uncertainty.
- **Async BA costs accuracy on fast motion:** at a real 30 FPS, BA results land 4–5 frames late; fr2 matches sequential, fr1 doesn't (fr1/desk 3.2 vs. 3.0 cm, fr1/room 8.2 vs. 6.9 cm). Faster than real time (the 118 FPS benchmark) the delay grows to ~26 frames and fr2/desk drops to 2.9 cm ([failure analysis, section 14](docs/failure-analysis.md#14-async-ba-the-delay-not-the-method-costs-accuracy)).
- **fr1 has a scale error too** (trajectories 1–5% too small), but a different one per sequence, so it isn't corrected. TUM's published fr1 factor (1.035) makes every fr1 sequence worse, also held-out fr1/desk2 (4.5 → 6.7 cm).
- **Single runs differ between Linux and macOS:** by up to 0.7 cm with loop closure, more for odometry alone.
- **The map is compared with a reference map, not ground truth:** the reference uses the motion-capture poses and the same mapping code.
- **No desk class:** the segmentation model (Pascal VOC classes) has none, so desks are unlabeled obstacles.
- **Unknown floor counts as blocked:** the robot's limit can come from what was filmed rather than from the room.
- **Manhattan walls:** walls not at right angles to the room are treated as furniture.
- **People in the map:** keeping them out was only checked on fr1/room, where one person stands in view for about 3 seconds.
- **Background BA** doesn't move keyframes created after its snapshot (no measurable ATE effect).

More, with measurements: [failure analysis](docs/failure-analysis.md).

## Project structure

```
realtime-visual-slam/
├── include/rtvm/   # Public headers
├── src/            # Library implementation
├── apps/           # Programs: rtvm_run_vo (SLAM), rtvm_export_cloud (room map), rtvm_train_vocab
├── tests/          # Unit tests and small test fixtures
├── configs/        # Camera parameters (YAML)
├── scripts/        # Evaluation (reproduce.sh, repeated runs), model export, calibration, plotting
├── docs/           # Design, failure analysis, reproduction commands, tour of the recordings, images
├── CMakeLists.txt
├── CMakePresets.json
├── Dockerfile      # Build + evaluation image (scripts/reproduce.sh)
└── vcpkg.json      # Dependencies
```

## Tech stack

C++17 · std::thread · CMake + presets · vcpkg · Eigen · OpenCV · Ceres · DBoW2 · yaml-cpp · ONNX Runtime · GoogleTest · GitHub Actions · ASan / UBSan / TSan · Rerun · Docker · evo (Python) · PyTorch (model export only)

## References

- J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. (TUM RGB-D dataset)
- R. Mur-Artal, J. M. M. Montiel and J. D. Tardós, *ORB-SLAM: A Versatile and Accurate Monocular SLAM System*, IEEE Transactions on Robotics, 2015.
- C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel and J. D. Tardós, *ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial, and Multimap SLAM*, IEEE Transactions on Robotics, 2021.
- E. Rublee, V. Rabaud, K. Konolige and G. Bradski, *ORB: An Efficient Alternative to SIFT or SURF*, ICCV 2011.
- D. Gálvez-López and J. D. Tardós, *Bags of Binary Words for Fast Place Recognition in Image Sequences*, IEEE Transactions on Robotics, 2012. (DBoW2)
- L.-C. Chen, G. Papandreou, F. Schroff and H. Adam, *Rethinking Atrous Convolution for Semantic Image Segmentation*, arXiv:1706.05587, 2017. (DeepLabV3)
- A. Howard et al., *Searching for MobileNetV3*, ICCV 2019.
- A. Elfes, *Using Occupancy Grids for Mobile Robot Perception and Navigation*, Computer, 1989.
- A. Hornung, K. M. Wurm, M. Bennewitz, C. Stachniss and W. Burgard, *OctoMap: An Efficient Probabilistic 3D Mapping Framework Based on Octrees*, Autonomous Robots, 2013. (the per-scan update rule)
- P. E. Hart, N. J. Nilsson and B. Raphael, *A Formal Basis for the Heuristic Determination of Minimum Cost Paths*, IEEE Transactions on Systems Science and Cybernetics, 1968. (A\*)
- Tools: [Ceres Solver](http://ceres-solver.org), [Rerun](https://rerun.io), [evo](https://github.com/MichaelGrupp/evo), [ONNX Runtime](https://onnxruntime.ai).

## License

MIT

Made by Adi Aharoni · [LinkedIn](https://www.linkedin.com/in/adi-aharoni-4b8550309) · [GitHub](https://github.com/Adiaharoni55)
