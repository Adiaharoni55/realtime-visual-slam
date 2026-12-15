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
- [fr1/room: SLAM around a whole room, the dense map pulled together by 47 loop closures](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr1_room.rrd) (19 MB)
- [fr1/room: the occupancy map with labels, walls, heights and an A\* path](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr1_room_map.rrd) (9 MB)

What to look at in each: [tour of the recordings](docs/tour.md).

A real-time C++17 SLAM system that tracks an RGB-D camera and maps a room, the way a robot vacuum does: a top-down occupancy map of walls, furniture and free floor, with paths planned around obstacles. A deep-learning model (ONNX Runtime in C++) segments people, so tracking ignores them, and furniture, so the map is labeled. It needs no ground truth; the TUM RGB-D ground truth is used only to evaluate it.

## Key results

| What | Result |
| --- | --- |
| Loop closure (fr2/desk, held out from the vocabulary) | ATE 7.1 → 3.2 cm (2.2×); with BA 1.9 cm |
| fr2 depth calibration (TUM's published correction) | held-out fr2/xyz ATE 1.33 → 0.46 cm (2.9×); fr2/desk 5.8 → 1.9 cm |
| BA + loop closure (fr1/room) | ATE 30.3 → 6.9 cm (4.4×) |
| Map-point reuse (fr1/room, BA + loop closure) | ATE 9.3 → 6.9 cm, rotation 4.8° → 2.6° |
| Person masking (fr3/walking_xyz) | 2× the correct loops (12 → 23, none wrong); ATE not reliably better |
| Room map from SLAM poses vs. from motion-capture poses (fr1/room) | Occupied cells IoU 0.96 within 5 cm |
| Floor from the accelerometer's gravity (fr1) | a floor on fr1/xyz, desk and desk2, where the camera's orientation found none |
| Real time (fr2/desk, BA + loop closure) | 38 → 118 FPS, worst pause 222 → 16 ms, 0 frames over 33 ms |
| Tested | 199 unit tests; CI on Linux, macOS and Windows, plus ThreadSanitizer; a Docker image that runs the tracking table |

Every table and measurement: [docs/results.md](docs/results.md).

## Quick start

**1. Code and one sequence.** fr1/xyz is the smallest (450 MB); others come from the [TUM download page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) the same way.

```bash
git clone https://github.com/Adiaharoni55/realtime-visual-slam.git && cd realtime-visual-slam
mkdir -p data models && cd data
curl -LO https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz && tar -xzf rgbd_dataset_freiburg1_xyz.tgz
cd ..
```

**2. Build.** Needs a C++17 compiler (Clang, GCC or MSVC), CMake ≥ 3.25, Ninja and [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` set (on macOS also `brew install pkg-config`). The first configure builds the dependencies.

```bash
cmake --preset release && cmake --build --preset release
ctest --test-dir build/release --output-on-failure
```

**3. Train the ORB vocabulary** (once, ~7 s; loop closure needs it):

```bash
./build/release/rtvm_train_vocab models/orb_vocab.bin data/rgbd_dataset_freiburg1_xyz
```

**4. Track the camera.** Writes the trajectory to `output/trajectory.txt`.

```bash
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_xyz configs/tum_fr1.yaml
evo_ape tum data/rgbd_dataset_freiburg1_xyz/groundtruth.txt output/trajectory.txt --align   # accuracy (pip install evo)
```

**5. Build the room map** from those poses. Writes `output/map/`.

```bash
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_xyz configs/tum_fr1.yaml
```

**Optional extras:**
- **Segmentation model** (for `--mask`, and furniture labels in the map, which then turn on by themselves): `pip install torch torchvision onnx onnxruntime pillow`, then `python scripts/export_segmentation.py` writes `models/deeplabv3_mobilenet.onnx` (44 MB).
- **3D viewer:** build with `cmake --preset release -DRTVM_WITH_RERUN=ON && cmake --build --preset release`, install the viewer with `pip install rerun-sdk==0.44.0`, and add `--viz` to `rtvm_run_vo`.

**With Docker instead** (nothing else to install; the first build takes 15–60 min). It reproduces the tracking table:

```bash
docker build -t rtvm .
docker run --rm --entrypoint rtvm_train_vocab -v "$PWD/data:/data" -v "$PWD/models:/models" rtvm \
    /models/orb_vocab.bin /data/rgbd_dataset_freiburg1_xyz
docker run --rm -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/output:/output" rtvm fr1_xyz
```

The last argument can be `fr1_xyz`, `fr1_desk`, `fr2_desk`, `fr1_room`, `fr3_walking` or `all`. Linux numbers differ slightly from the macOS ones here ([why](docs/results.md#reproducibility)).

## Usage

Both programs take a sequence folder and its camera file (`configs/tum_fr1.yaml`, `tum_fr2.yaml` or `tum_fr3.yaml`). The defaults are the best settings; the options are mostly for comparisons.

### Tracking: `rtvm_run_vo <TUM folder> <camera yaml> [options]`

By default: tracking, local bundle adjustment, and loop closure (when `models/orb_vocab.bin` exists). Loading, segmentation and tracking run on their own threads; every frame is used and waits for BA, so the result is the same as one thread. With the segmentation model, people are always left out of the viewer's dense map (one segmentation per keyframe), with or without `--mask`.

| Option | What it does | When to use it |
| --- | --- | --- |
| `--realtime` | Frames arrive at their recorded times, like a 30 FPS camera (the oldest is dropped when behind); BA in the background | To see live behavior: no frame waits for BA. A little less accurate on fast motion (fr1) |
| `--mask` | Tracking ignores keypoints on people (needs the segmentation model) | Scenes with people walking; ~40 ms per frame |
| `--no-ba`, `--no-loops` | Turn off bundle adjustment or loop closure | Only to compare |
| `--viz`, `--rrd <file>` | Show the run live in Rerun, or save a recording (Rerun build) | To watch the map and the loop-closure snap |
| `--start <n>` | Skip the first n frames | Repeated runs (n = 0..4) |
| `--out <dir>`, `--models <dir>` | Output folder (default `output`), vocabulary and model folder (default `models`) | Several runs at once; Docker |

Output: `trajectory.txt` (final, TUM format), `trajectory_vo.txt` (before loop closure), `stats.csv` (per frame: matches, inliers, timings; `scripts/profile_table.py` and `scripts/plot_stats.py` summarize it) and `loops.csv`.

### Room map: `rtvm_export_cloud <TUM folder> <camera yaml> [options]`

By default: SLAM's poses from `output/trajectory.txt` (run `rtvm_run_vo` first), the floor found with gravity when the sequence has accelerometer data and the camera file is calibrated for it (fr1), otherwise with the cameras' orientation; furniture labels, and people left out of the map and the cloud, when the segmentation model exists; the map turned so the walls run along x and y; a path from the first camera position to the farthest free cell.

| Option | What it does | When to use it |
| --- | --- | --- |
| `--poses <file>` | Build the map from these poses instead (TUM format) | Another run, or `<TUM folder>/groundtruth.txt` for a reference map |
| `--compare-poses <file>` | Also build the map from these poses and compare the two (IoU, heights, walls) | To measure what pose errors do to the map |
| `--path x0 y0 x1 y1`, `--robot-radius <m>` | The path's start and goal on the floor (meters), the robot's radius (default 0.2) | A specific route or robot |
| `--rrd <file>` | Also save the map as a 3D Rerun recording | To look around the room |
| `--no-gravity` | "Up" from the cameras' orientation, not the accelerometer | Only to compare with the old behavior |
| `--out <dir>`, `--models <dir>` | Output folder (default `output/map`), model folder (default `models`) | |

Output: `map.png` (free white, occupied black, unknown gray), `map_height.png`, `map_labels.png`, `map_walls.png`, `map_path.png` and the colored point cloud `cloud.ply`.

### Your own data

- **Sequence folder** in the [TUM format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats): `rgb/` and `depth/` images (depth as 16-bit PNG, registered to the color image), and `rgb.txt` and `depth.txt` (one `timestamp path` per line). `groundtruth.txt` is optional: it's only used to evaluate, and drawn for comparison in the viewer.
- **Camera file** (YAML): `fx`, `fy`, `cx`, `cy`; optional `distortion` (`[k1, k2, p1, p2, k3]`) and `depth_factor` (raw depth units per meter, default 5000).
- **Gravity (optional):** `accelerometer.txt` in the folder (`timestamp ax ay az`) and `R_cam_acc` in the camera file (accelerometer axes → camera axes; `scripts/calibrate_gravity.py` computes it).

## How it works

- **Tracking:** ORB features matched to the current keyframe; PnP + RANSAC on depth-backprojected points gives the pose in metric scale. A new keyframe after 5 cm, 5° or too few inliers.
- **Local bundle adjustment:** the newest 10 keyframes and their map points (Ceres, Huber loss), optionally on a background thread.
- **Map-point reuse:** each new keyframe re-finds the points of its local map, so a point is observed by more keyframes instead of being created again.
- **Loop closure:** an ORB vocabulary (DBoW2) for place recognition, PnP verification, a consistency check against odometry, and an SE(3) pose graph.
- **People and labels:** DeepLabV3-MobileNetV3 exported to ONNX and run from C++; people are left out of the maps (and, with `--mask`, out of tracking), and the same model labels the furniture.
- **Room map:** the floor plane by RANSAC (with gravity when available), a log-odds occupancy grid with ray casting, heights, furniture labels, walls snapped to the room's right angles, and A\* paths for a round robot.
- **Real time:** loading, segmentation and tracking as a pipeline over bounded queues, bundle adjustment on a copy of its window in the background.
- **Visualization:** live or recorded in [Rerun](https://rerun.io), from SLAM's own output ([tour of the recordings](docs/tour.md)).

Architecture, threads, and each design decision with the measurement behind it: [docs/design.md](docs/design.md). What failed and why: [docs/failure-analysis.md](docs/failure-analysis.md).

## Results

On [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), release build, Apple M4 Pro. ATE: RMSE of the absolute trajectory error after a best-fit alignment ([evo](https://github.com/MichaelGrupp/evo) `--align`), in cm.

| Sequence | Odometry | + local BA | + loop closure | + BA + loop closure |
| --- | --- | --- | --- | --- |
| fr1/xyz* | 5.0 | 1.6 | **1.3** | 1.4 |
| fr1/desk* | 6.5 | 3.7 | 4.1 | **3.0** |
| fr2/desk† | 7.1 | 4.5 | 3.2 | **1.9** |
| fr1/room* | 30.3 | 21.8 | 9.8 | **6.9** |

\* in the ORB vocabulary's training set; fr2/desk is held out.
† with TUM's published fr2 depth correction; before it: 13.3, 8.6, 4.6, 5.8.

The room map of fr1/room, from SLAM's own poses: free floor white, obstacles black, unknown gray; chairs red, monitors amber, the plant green; walls teal; an A\* path (green) for a 0.14 m robot, with its narrowest point (magenta ring). Compared with the same map built from the motion-capture poses, the occupied cells have an IoU of 0.96 within one cell (5 cm).

![fr1/room: labeled occupancy map with walls (teal) and an A* path (green) for a 0.14 m robot. The magenta ring marks the narrowest point, 0.141 m from an obstacle.](docs/images/fr1_room_map.png)

More in [docs/results.md](docs/results.md): map-point reuse, the fr2 depth calibration, scenes with people, the occupancy map and gravity, real-time performance, and Linux vs. macOS. The commands behind every number: [docs/reproduce.md](docs/reproduce.md).

## Limitations

- **Recorded data only:** evaluated on TUM RGB-D, with the camera simulated at its recorded timestamps; no live camera yet.
- **Masking isn't real-time on a CPU** (~40 ms per frame, so `--realtime` drops 21% of frames) and doesn't reliably improve ATE, though it doubles the correct loops.
- **Async BA costs accuracy on fast motion:** its results land a few frames late; fr2 matches sequential, fr1 doesn't (fr1/room 8.2 vs. 6.9 cm).
- **Depth scale:** fr1 trajectories are 1–5% too small, by a different factor per sequence, so it isn't corrected.
- **Loop edges are weighted equally** in the pose graph: on fr3/structure_texture_far, BA + loop closure is worse than BA alone.
- **The map:** no desk class in the segmentation model; unknown floor counts as blocked; walls not at right angles count as furniture.
- **Linux and macOS** give slightly different single runs (up to 0.7 cm with loop closure).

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
├── docs/           # Results, design, failure analysis, reproduction commands, tour of the recordings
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
