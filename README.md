# Real-Time Visual SLAM

**Camera tracking and robot-vacuum-style room maps, shown live in 3D.**

[![CI](https://github.com/Adiaharoni55/realtime-visual-slam/actions/workflows/ci.yml/badge.svg)](https://github.com/Adiaharoni55/realtime-visual-slam/actions/workflows/ci.yml)

https://github.com/user-attachments/assets/34d6c002-582b-4097-b41e-c2e86d133bc8

*Loop closure on TUM fr2/desk: back at its start, the camera recognizes the place, and the pose graph pulls the drifted path (blue) onto the ground truth (gray). The live position error drops from 16 cm to 1.5 cm.*

![The room map of TUM fr1/room in Rerun: obstacles rise to their height, colored by furniture label (red: chairs), walls in teal, an A* path in green for a 14 cm robot, and the narrowest point (magenta ring). Right: the same map from above.](docs/images/fr1_room_map_rerun.png)

*The room map of TUM fr1/room in Rerun: obstacles at their height, colored by furniture label (red: chairs), walls in teal, an A\* path for a 14 cm robot, and the narrowest point (magenta ring); right, the same map from above.*

**Open the recordings in your browser** (Rerun web viewer, nothing to install):

- [fr2/desk: tracking and the loop-closure snap](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr2_desk.rrd) (40 MB)
- [fr3/walking_xyz: people masked out, and where tracking fails](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr3_walking.rrd) (14 MB)
- [fr1/room: the occupancy map with labels, walls, heights and an A\* path](https://app.rerun.io/version/0.44.0/?url=https://adiaharoni55.github.io/realtime-visual-slam-demo/fr1_room_map.rrd) (9 MB)

What to look at in each: [tour of the recordings](docs/tour.md).

A real-time C++17 SLAM system that tracks an RGB-D camera and maps a room, the way a robot vacuum does: a top-down occupancy map of walls, furniture and free floor, with paths planned around obstacles. A deep-learning model (ONNX Runtime in C++) segments people, so tracking ignores them, and furniture, so the map is labeled. Every stage is shown in [Rerun](https://rerun.io): the camera view with its features, the trajectory against ground truth, loop closures correcting drift, and the finished map, in recordings that open in a browser. Everything is evaluated against TUM RGB-D ground truth.

## Key results

| What | Result |
| --- | --- |
| Loop closure (fr2/desk, held out from the vocabulary) | ATE 13.3 → 4.6 cm (2.9×) |
| BA + loop closure (fr1/room) | ATE 30.3 → 9.3 cm (3.3×) |
| Person masking (fr3/walking_xyz) | 2× the correct loops (12 → 23, none wrong); ATE not reliably better |
| Room map vs. motion-capture map (fr1/room) | Occupied cells IoU 0.91 within 5 cm; walls 10.6 cm / 1.2° |
| Real time (fr2/desk, BA + loop closure) | 50 → 120 FPS, worst pause 128 → 15 ms, same ATE |
| With masking, simulated 30 FPS camera (fr3) | 23 FPS tracked, 20% of frames dropped, 86 ms latency |
| Tested and reproducible | 181 unit tests; CI on Linux, macOS and Windows, plus ThreadSanitizer; one Docker command for the ATE tables |

## How it works

- **Tracking:** ORB features (outside the person mask) matched to the current keyframe; PnP + RANSAC on depth-backprojected points gives the pose in metric scale. A new keyframe after 5 cm, 5° or too few inliers; a sanity check rejects impossible jumps.
- **Local bundle adjustment:** the newest 10 keyframes and their map points (Ceres, Huber loss, reprojection and depth residuals), solved on a back-end thread on a copy of the window.
- **Loop closure:** an ORB vocabulary trained with DBoW2 (own tool, binary format), bag-of-words place recognition, PnP verification, a consistency check against odometry, and an SE(3) pose graph.
- **Person masking:** DeepLabV3-MobileNetV3 exported to ONNX (max difference to PyTorch 1.6e-5) and run from C++ with ONNX Runtime. No keypoints inside the dilated person mask; the same class map labels the room map.
- **Occupancy map:** floor plane by sequential RANSAC, a log-odds grid with ray casting, furniture labels from per-frame votes, heights, Manhattan walls, A\* paths with the robot's radius, and a cell-by-cell comparison of two maps (IoU).
- **Real-time threads:** loading, segmentation and tracking as a pipeline over bounded queues; BA on a back-end thread (snapshot, solve, apply); a simulated camera that drops the oldest frame when it can't keep up.
- **Visualization:** live or recorded in Rerun: camera image with keypoint roles and mask, trajectory against ground truth, keyframes, map points, loop edges, plots, and the loop-closure correction animated.
- **Evaluation and testing:** ATE/RPE with evo, several runs wherever a single one can mislead, a [failure analysis](docs/failure-analysis.md); GoogleTest with synthetic scenes of known answer, ASan/UBSan, TSan, CI on three systems, Docker.

How it's built and why this way (threads, ownership, design decisions with their measurements): [docs/design.md](docs/design.md).

## Results

### Tracking and loop closure

ATE (RMSE, cm) on TUM RGB-D, evaluated with [evo](https://github.com/MichaelGrupp/evo) (`--align`). Release build, Apple Silicon.

| Sequence | Odometry | + local BA | + loop closure | + BA + loop closure |
| --- | --- | --- | --- | --- |
| fr1/xyz* | 5.0 | 3.9 | **1.3** | 1.4 |
| fr1/desk* | 6.5 | 5.3 | 4.1 | **3.6** |
| fr2/desk | 13.3 | 9.5 | **4.6** | 6.1 |
| fr1/room* | 30.3 | 28.9 | 9.8 | **9.3** |

\* in the ORB vocabulary's training set; fr2/desk is held out.

Speed: odometry alone takes ~15 ms per frame; with BA and loop closure, see [Real-time performance](#real-time-performance).

**Loop closure** alone cuts the error by 2.9× on fr2/desk and 3.1× on fr1/room (3.3× there with BA). Bag-of-words finds the revisited places, and PnP verification rejected all 12 false candidates on fr1/room (0–7 inliers). It isn't sufficient everywhere: on fr3/structure_texture_far, one false loop (2.3 m and 46° wrong) passed with 51 inliers and pushed ATE to 41.7 cm. A consistency check against odometry now rejects it; it rejects no loop on the four sequences above.

![Accepted loop candidates on the true path of fr2/desk](docs/images/fr2_desk_loop_pairs.png)
![fr2/desk with loop closure: the loop closes](docs/images/fr2_desk_map_loop.png)

**BA and loop closure don't simply add up.** Combined, they're best on fr1/desk and fr1/room, but worse than loop closure alone on fr2/desk. All edges in the pose graph are weighted equally, although BA-refined and PnP-measured edges differ in accuracy; weighting edges by their uncertainty is future work. Details in the [failure analysis](docs/failure-analysis.md).

### Dynamic scenes

TUM fr3 sequences with people (walking_xyz, sitting_xyz) and a static control scene (structure_texture_far). 5 runs per configuration, starting at frames 0–4; ATE and RPE (30 frames) in cm as mean ± std. "Loops" is the mean number of accepted loops; none of them was wrong against the ground truth (0.3 m / 10°).

| Sequence | Configuration | ATE | RPE | Loops | Failed frames |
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
| | local BA | 4.55 ± 0.39 | 2.07 ± 0.04 | – | 0 |
| | loop closure | 5.81 ± 0.18 | 4.42 ± 0.04 | 6 | 0 |
| | BA + loop closure | 5.29 ± 0.06 | 4.14 ± 0.02 | 6 | 0 |

Masking reliably doubles the number of correct loops and slightly lowers RPE on walking_xyz, but it doesn't reliably improve ATE. Most tracking failures happen while the camera faces the ceiling, which masking can't help. On the static control scene, the model falsely marks a blurred patch at a depth edge on 71 frames, and masking it improves tracking (8.5 → 5.4 cm): part of the gain may come from removing bad regions rather than people.

Segmentation takes 35 ms per image on its own (CPU; Core ML was slower on this setup) and 43 ms on average inside a full run, where it shares the CPU with tracking: about 65 ms per frame in total (~15 FPS) without threads.

The spreads are mostly small, but one configuration is bimodal (walking with loop closure and mask: 10.1 or 15.5 cm), so single runs can mislead. Details, the noise level and the edge-weighting problem are in the [failure analysis](docs/failure-analysis.md).

### Occupancy map

TUM fr1/room: every 10th frame (137 frames), every 8th pixel, depth up to 4 m (~500,000 points), 5 cm cells.

![fr1/room: labeled occupancy map with walls (teal) and an A* path (green) for a 0.14 m robot. The magenta ring marks the narrowest point: unseen floor.](docs/images/fr1_room_map.png)

Free floor is white, obstacles black, unknown gray; chairs red, monitors amber, the plant green. Light orange is free floor too close to an obstacle for the robot's body.

**How it's built:** sequential RANSAC finds the floor (the lowest horizontal plane with at least 5% of the points, so a desk with more points than the floor doesn't win). Every depth point then updates a 2D log-odds grid: free along its ray, occupied where it hits something between 0.10 and 1.80 m (one update per cell per frame, occupied wins). Walls are straight lines fitted to the faces of tall cells and snapped to the room's right angles. A\* plans on the grid with obstacles inflated by the robot's radius.

**SLAM map vs. reference map:**

| Measure | Result |
| --- | --- |
| Occupied cells, IoU | 0.61 exact, **0.91 within 5 cm** (one cell) |
| Free cells, IoU | 0.66 |
| Walls | 10.6 cm / 1.2° median offset (8 of 9 SLAM walls and 7 of 7 reference walls matched) |
| Room length | 5.43 m reference, 5.34 m SLAM |
| Desk height (median of the max height per cell) | 0.78 m reference, 0.78 m SLAM |

The reference map is built by the same code from the motion-capture poses, on the same grid and the same floor. So these numbers measure what SLAM's pose errors do to the map, not the map's absolute accuracy. The gap between 0.61 and 0.91 is the main result: the SLAM map has the right structure, and its errors are mostly one-cell shifts (the SLAM map is rotated about 2°).

**Labels:** the segmentation model (Pascal VOC classes) labels each depth point, and each occupied cell gets one vote per frame for its most common class. A cell is labeled when a class has votes from at least 3 frames, at least ⅓ of all its votes (background included), and more than any other furniture class. Counting votes per point instead let one blurry frame create a "sofa" out of a desk. Spot-checked by eye against the camera images: chairs, monitors, a plant and a person are correct.

### Visualization

The three recordings at the top of this page. Each opens in its own layout (a Rerun blueprint is merged into the file): the 3D scene, the camera image, an event log and plots for the SLAM recordings; 3D and 2D map for the room.

| Recording | Frames | Size full → published | What it shows |
| --- | --- | --- | --- |
| fr2/desk | 2,965 | 288 → 40 MB | tracking, sparse map, loop-closure snap over the dense desk |
| fr3/walking_xyz | 827 | 96 → 14 MB | person masking; tracking fails in frames 150–400 |
| fr1/room (map) | 137 used | 9 MB | labels, heights, walls, A\* path, narrowest point |

Published recordings use `--viz-light`: images every 4th frame at half size (JPEG quality 70), the map re-logged every 20th keyframe, the trajectory in 100-frame segments. Then `rerun rrd optimize` compacts the file. Logging costs under 1 ms per frame. At each loop closure, a copy of the pose graph is optimized for the animation; tracking doesn't use it (identical trajectories with and without the viewer).

The live view anchors SLAM to the ground truth at the first frame only, so an early heading error stays visible as an offset of 10–20 cm along the loop; the ATE above is after a best-fit alignment of the whole path. The straight gray segment on the right of fr2/desk is a gap in the motion-capture data.

### Real-time performance

Release build, Apple M4 Pro on AC power. Timings and memory: the median of 5 runs; ATE: mean ± std over the same 5 runs. fr2/desk with local BA and loop closure; fr3/walking_xyz with loop closure and person masking. "Pose gap" is the time between two consecutive poses (the pause a robot would see); "frames > 33 ms" are gaps that miss a 30 FPS budget.

| Config | Throughput | Latency mean / p95 | Pose gap p95 / worst | Frames > 33 ms | Frames dropped | ATE | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fr2: sequential | 49.9 FPS | 20 / 55 ms | 55 / 128 ms | 350 of 2965 | – | 6.11 ± 0.00 cm | 411 MB |
| fr2: pipeline | 79.1 FPS | 62 / 98 ms | 48 / 112 ms | 301 of 2965 | – | 6.11 ± 0.00 cm | 417 MB |
| fr2: async BA | 63.1 FPS | 16 / 18 ms | 18 / 21 ms | 0 of 2965 | – | 6.11 ± 0.00 cm | 417 MB |
| fr2: pipeline + async BA | **120.3 FPS** | 34 / 47 ms | **11 / 15 ms** | **0 of 2965** | – | 6.12 ± 0.00 cm | 428 MB |
| fr3 + mask: sequential | 15.5 FPS | 64 / 69 ms | 69 / 91 ms | 827 of 827 | – | 15.85 ± 0.00 cm | 590 MB |
| fr3 + mask: simulated 30 FPS camera | 22.9 FPS | 86 / 106 ms | 53 / 82 ms | 650 of 661 | 20.1% | 9.83 ± 0.41 cm | 549 MB |

**Design.** Loading, segmentation and tracking run as a pipeline: each stage on its own thread, connected by bounded queues, with each frame moved from stage to stage and never shared. Bundle adjustment runs on a back-end thread on a *copy* of its window (snapshot, solve, apply): the back end never sees the map, only the copy and two queues, so the only locks are inside the queue, and tracking applies the result by id at the start of a later frame. With BA solved in place (`--backend sync`), results stay byte-identical to the single-threaded code, and all threaded modes stay within 0.1 mm ATE.

**Throughput isn't latency.** The pipeline overlaps the stages, so throughput rises to the slowest stage's rate (fr2 +59%; fr3 +52%, 15.2 → 23.1 FPS), but read from files, the loader never waits for a camera and every queue stays full: each frame waits behind the ones in front of it, and latency *rises* (fr2: 20 → 62 ms). That's Little's law: latency = frames in flight ÷ throughput. Queues of 1 gave the same throughput as 4 at half the latency. What removed the pauses was moving BA off the tracking thread: the worst gap drops from 128 to 21 ms, below one frame at 30 FPS.

**Is it real-time?** On fr2/desk, yes: 120 FPS, no frame misses 33 ms. On fr3 with person masking, no: segmentation (43 ms) can't keep up with a 30 FPS camera. With `--realtime`, frames arrive at their recorded timestamps and the oldest waiting frame is dropped when a queue is full: 20% of frames are dropped, the rest are tracked at 23 FPS with 86 ms latency (load, segmentation and tracking, plus waiting for the segmenter to finish the previous frame). With 20% of frames dropped, ATE was 9.8 ± 0.4 cm (5 runs), within this sequence's known 10–16 cm spread (see [Dynamic scenes](#dynamic-scenes)); no accuracy loss was observed. (The sequential run's 15.9 cm is the other mode of that spread, so this comparison can't say whether dropping frames helps.)

The live viewer keeps up too: fr2 with `--pipeline --backend async --viz` runs at 82 FPS with logging at 0.8 ms per frame (one frame of 2965 over 33 ms), so logging stays on the tracking thread.

### Reproducibility (Docker)

One command reproduces the ATE tables on Linux, with no vcpkg, Ceres or OpenCV to install (see [Quick start](#quick-start)). [scripts/reproduce.sh](scripts/reproduce.sh) runs the four configurations of the [tracking table](#tracking-and-loop-closure), evaluates them with evo and prints them next to the README's numbers; it also runs natively. The image is multi-stage: one stage compiles and runs the unit tests, and the final image (926 MB) gets only the programs, two shared libraries (ONNX Runtime and DBoW2), the configs and Python with evo. It builds for arm64 (Apple Silicon) and x86-64.

**Linux doesn't give the same numbers as macOS.** Single runs, ATE in cm, macOS / Docker:

| Sequence | Odometry | + local BA | + loop closure | + BA + loop closure |
| --- | --- | --- | --- | --- |
| fr1/xyz | 5.00 / 5.12 | 3.88 / 3.51 | 1.33 / 1.38 | 1.37 / 1.40 |
| fr1/desk | 6.49 / 7.41 | 5.31 / 7.15 | 4.13 / 3.42 | 3.62 / 2.94 |
| fr2/desk | 13.28 / 12.83 | 9.47 / 9.13 | 4.56 / 3.86 | 6.11 / 5.74 |
| fr1/room | 30.34 / 23.01 | 28.90 / 22.39 | 9.83 / 10.13 | 9.27 / 9.26 |

Both platforms are deterministic (repeated runs are byte-identical), and the difference is outside the run-to-run spread: fr2/desk with BA + loop closure, started at frames 0–4, gives 6.13 ± 0.03 cm on macOS and 5.80 ± 0.11 cm on Linux, with no overlap. The cause: on the same frames, ORB matches are identical on both, but `solvePnPRansac` finds different inlier counts from the first frame on (485 vs. 533). The most likely reason is that GCC and Clang round some floating-point operations differently (fused multiply-adds, different math libraries): a point at 1.999 px on one is at 2.001 px on the other, RANSAC keeps a different model, and the trajectories drift apart. Odometry alone, which only accumulates, differs most (fr1/room: 30.3 vs. 23.0 cm); loop closure pulls the platforms back together (9.27 vs. 9.26 cm). The conclusions hold on both: loop closure is the largest gain everywhere, and BA + loop closure is worse than loop closure alone on fr2/desk. This is why the tables report several runs where it matters: a rounding difference in the last digit is enough to move a single run by 0.7 cm.

## Limitations

- **Evaluated on recorded data only:** TUM RGB-D sequences, with the camera simulated at its recorded timestamps; no live camera.
- **Not real-time with masking on a CPU:** segmentation (43 ms) can't keep up with 30 FPS, so 20% of frames are dropped.
- **Masking:** it doubles the correct loops but doesn't reliably improve ATE; most tracking failures on walking_xyz happen while the camera faces the ceiling.
- **BA + loop closure** is worse than loop closure alone on fr2/desk: pose-graph edges are weighted equally, not by their uncertainty.
- **Platform differences:** single runs differ between Linux and macOS by up to 0.7 cm with loop closure, more without (see [Reproducibility](#reproducibility-docker)).
- **The map is compared with a reference map, not with ground truth:** the reference uses motion-capture poses and the same mapping code.
- **No desk class:** Pascal VOC has none, so desks stay unlabeled obstacles (the model calls desks seen from above background).
- **Unknown = blocked:** the robot's limit can come from what was filmed rather than from the room: the widest robot that fits has a radius of 0.141 m, limited by a patch of floor the camera never saw.
- **The room's width isn't measurable:** the right wall was seen above 1.5 m in only 121 cells.
- **Manhattan walls:** segments that don't snap to the room's right angles are treated as furniture.
- **People in the map:** leaving them out was only checked on fr1/room, where one person stands in front of the camera for about 3 seconds (frames 760–840). A sequence with people walking through the room is untested.
- **Async BA:** keyframes created after a BA snapshot aren't moved along with its result (no measurable ATE effect). Loop detection stays on the tracking thread (~2–3 ms), and the pose graph runs once at the end.

More, with measurements: [failure analysis](docs/failure-analysis.md).

## Quick start

```bash
git clone https://github.com/Adiaharoni55/realtime-visual-slam.git && cd realtime-visual-slam
```

### Docker

Reproduces the ATE tables without installing any dependencies. The data and models are mounted, not shipped in the image (TUM's license and size):

```bash
docker build -t rtvm .     # first build ~30-60 min (OpenCV and Ceres from source); unit tests run inside
docker run --rm -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/output:/output" rtvm fr2_desk
```

`fr2_desk` can be `fr1_xyz`, `fr1_desk`, `fr1_room`, `fr3_walking` or `all`. The data and the vocabulary are needed first: see [Data](#data).

### Native build

**Requirements:** a C++17 compiler (Clang, GCC or MSVC), CMake ≥ 3.25, Ninja, and [vcpkg](https://github.com/microsoft/vcpkg) with the `VCPKG_ROOT` environment variable set. On macOS, also `brew install pkg-config`.

```bash
cmake --preset release && cmake --build --preset release      # vcpkg installs dependencies on first run
ctest --test-dir build/release --output-on-failure
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml --ba --vocab models/orb_vocab.bin
evo_ape tum data/rgbd_dataset_freiburg2_desk/groundtruth.txt output/trajectory.txt --align
```

The `debug` preset runs everything under AddressSanitizer and UndefinedBehaviorSanitizer. The commands behind every table and image: [docs/reproduce.md](docs/reproduce.md).

### Data

Download the TUM RGB-D sequences from the [TUM download page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) (tgz) and unpack them into `data/`:

```bash
mkdir -p data && cd data
tar -xzf rgbd_dataset_freiburg1_xyz.tgz
```

The tracking results use `freiburg1_xyz`, `freiburg1_desk`, `freiburg2_desk` and `freiburg1_room`; the dynamic scenes use `freiburg3_walking_xyz`, `freiburg3_sitting_xyz` and `freiburg3_structure_texture_far`. Use `configs/tum_fr1.yaml`, `tum_fr2.yaml` or `tum_fr3.yaml` to match.

Models are not tracked by Git:

- The ORB vocabulary, trained on three fr1 sequences:

  ```bash
  ./build/release/rtvm_train_vocab models/orb_vocab.bin data/rgbd_dataset_freiburg1_xyz data/rgbd_dataset_freiburg1_desk data/rgbd_dataset_freiburg1_room
  # or, with Docker:
  docker run --rm --entrypoint rtvm_train_vocab -v "$PWD/data:/data" -v "$PWD/models:/models" rtvm \
      /models/orb_vocab.bin /data/rgbd_dataset_freiburg1_xyz /data/rgbd_dataset_freiburg1_desk /data/rgbd_dataset_freiburg1_room
  ```

- The segmentation model `models/deeplabv3_mobilenet.onnx`: `python scripts/export_segmentation.py` (needs PyTorch). ONNX Runtime itself is downloaded by CMake.

## Project structure

```
realtime-visual-slam/
├── include/rtvm/   # Public headers
├── src/            # Library implementation
├── apps/           # Programs: rtvm_run_vo, rtvm_export_cloud (maps), rtvm_train_vocab, rtvm_convert_vocab, rtvm_segment_demo
├── tests/          # Unit tests and small test fixtures
├── configs/        # Camera parameters (YAML)
├── scripts/        # Evaluation (reproduce.sh, benchmarks), model export, plotting
├── docs/           # Design, failure analysis, reproduction commands, tour of the recordings, images
├── CMakeLists.txt
├── CMakePresets.json
├── Dockerfile      # Build + evaluation image (scripts/reproduce.sh)
└── vcpkg.json      # Dependencies
```

## Tech stack

C++17 · std::thread (mutexes, condition variables) · CMake + presets · vcpkg · Eigen · OpenCV · Ceres · DBoW2 · yaml-cpp · ONNX Runtime · GoogleTest · GitHub Actions · ASan / UBSan / TSan · Rerun · Docker · evo (Python) · PyTorch (model export only)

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

<details>
<summary>Development history</summary>

| Step | Status |
| --- | --- |
| 1. Project setup: CMake, sanitizers, unit tests, CI on Linux / macOS / Windows | ✅ Done |
| 2. Camera geometry: pinhole model, poses and quaternions, YAML camera config | ✅ Done |
| 3. Visual odometry on TUM RGB-D | ✅ Done (v0.1) |
| 4. Backend: bundle adjustment, pose graph, loop closure | ✅ Done (v0.2) |
| 5. Masking moving objects with a deep-learning model (ONNX Runtime) | ✅ Done (v0.3) |
| 6. Occupancy map of a room: floor plane, log-odds grid, walls, labeled furniture, A\* paths | ✅ Done (v0.4) |
| 7. Visualization and demo: Rerun recordings of three sequences, viewable in the browser | ✅ Done (v0.5) |
| 8. Real-time performance: multithreading, profiling, latency table, live streaming to Rerun | ✅ Done (v0.6) |
| 9. Results: Docker, design document, final README | ✅ Done (v1.0) |

</details>
