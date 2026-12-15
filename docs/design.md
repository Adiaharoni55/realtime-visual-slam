# Design

How the system is built and why this way. The [README](../README.md) says what it does; numbers here link to the [results](results.md).

## Overview

```mermaid
flowchart LR
    subgraph online["Online: rtvm_run_vo"]
        L["loader<br/>(thread)"] -->|q1| S["segmenter<br/>(thread, ONNX)"]
        S -->|q2| T["tracker<br/>(main thread)"]
        T -->|"BA job (copy)"| B["back end<br/>(thread, Ceres)"]
        B -->|"BA result"| T
        T --> LD["loop detection<br/>+ verification"]
        LD --> PG["pose graph<br/>(at the end)"]
        T --> R["Rerun logging"]
    end
    subgraph offline["Offline: rtvm_export_cloud"]
        P["poses + depth"] --> F["floor plane<br/>(gravity)"] --> G["occupancy grid"]
        G --> W["labels, walls"] --> A["A* path"]
    end
    PG -->|trajectory| P
```

With the viewer on, a copy of the pose graph is also optimized at each loop, for display only; tracking doesn't use it. The viewer also segments each keyframe (when the model is there), so people never enter its dense map.

The three threads always run. Without `--realtime`, no frame is dropped and tracking waits for each BA, so the result is byte-identical to running the stages one after another. `--realtime` adds the simulated camera, drop-oldest and async BA; async BA isn't byte-identical, because each result lands a few frames late ([Real-time](results.md#real-time-performance)).

## Modules

| Module | What it does | Main types |
| --- | --- | --- |
| camera / pose | Pinhole projection and back-projection, distortion; TUM poses ↔ 4×4 rigid transforms | `PinholeCamera`, `Pose` |
| dataset | TUM image lists, RGB-depth association by timestamp, optional ground truth | `Frame`, `TimedPose` |
| features / motion | ORB detection and ratio-test matching; PnP + RANSAC on depth-backprojected points | `FrameFeatures`, `MotionEstimate` |
| VO | Frame-to-keyframe tracking, keyframe decisions, local map, sanity checks; owns everything below it | `VisualOdometry`, `VoParams` |
| local map | Covisibility graph (shared points between keyframes), local keyframe selection, projection of map points and guided matching on a grid; used by VO to re-find points at new keyframes | `CovisibilityGraph`, `matchByProjection` |
| BA | Local bundle adjustment over the newest 10 keyframes (reprojection + depth residuals, Huber) | `BundleAdjuster`, `LocalBaJob` |
| pose graph | SE(3) pose graph over keyframes: odometry and loop edges | `PoseGraph` |
| loop detector + vocabulary | DBoW2 bag-of-words place recognition, PnP verification, consistency check against odometry; own vocabulary trainer and binary format | `LoopDetector`, `OrbVocabulary` |
| segmentation | DeepLabV3-MobileNetV3 in ONNX Runtime: a person mask for tracking and the dense map, a class map for the room map | `PersonSegmenter` |
| gravity | "Up" from the accelerometer (fr1): per-frame gravity in the camera, combined into one world up for the floor fit | `GravitySource`, `AccelerometerGravity` |
| mapping | Floor plane (sequential RANSAC), log-odds occupancy grid with ray casting, labels, heights, Manhattan walls | `Plane`, `OccupancyGrid`, `WallSegment` |
| planning | A\* on the grid with the robot's radius inflated; clearance, widest path, narrowest point | `planPath`, `inflate`, `Bottleneck` |
| pipeline / queue | Bounded blocking queue (`pop`, `tryPop`, `pushDropOldest`); a 3-stage pipeline that stops cleanly on errors | `BoundedQueue<T>`, `runPipeline` |
| visualizer | Rerun logging: images, keypoints, trajectory, map points, loop edges, the loop-closure snap | `Visualizer`, `LiveView`, `MapRecorder` |

## Key design decisions

| Decision | Why | Evidence |
| --- | --- | --- |
| **Frame-to-keyframe tracking, PnP on RGB-D depth** (not monocular) | Depth gives each match a metric 3D point, so there's no scale to estimate or drift; tracking against a keyframe adds one link to the chain per keyframe instead of per frame, so errors accumulate more slowly (drift remains: that's what loop closure is for) | ~15 ms/frame for odometry ([Tracking](results.md#tracking-and-loop-closure)) |
| **Local BA + pose graph** (not full BA) | Local BA cost stays fixed (10 keyframes); full BA would grow with a map of 200,000+ points. The pose graph corrects the whole trajectory after a loop, cheaply | BA 44–79 ms per keyframe (v0.2); loop closure 2.2× (fr2/desk) and 3.1× (fr1/room) lower ATE |
| **Loop consistency check** against odometry | PnP verification checks that matches agree with each other, not that they're right: repeating texture gives consistently wrong matches with many inliers | Caught a false loop (51 inliers, 2.34 m wrong): structure_far 41.7 → 5.8 cm, no correct loop rejected on 4 sequences ([failure analysis §7](failure-analysis.md#7-false-loops-from-repeating-texture-fixed)) |
| **Map-point reuse at keyframes only** | A new keyframe re-finds its local map's points (projection + descriptor match), so BA sees each point from more keyframes; tracking itself stays frame-to-keyframe | fr1/room 9.3 → 6.9 cm; refining every frame on the local map and fusing points after loops were measured worse and removed ([map reuse](map-reuse.md), [§12](failure-analysis.md#12-map-reuse-per-frame-refinement-and-fusion-after-loops-didnt-help)) |
| **One grid update per cell per frame, occupied wins** | In a 2D grid, rays from a camera 1.5 m up pass "through" desks to the wall behind; ~100 free updates beat ~6 hits per frame | Desks reappeared: occupied cells 1,721 → 5,295 ([§10](failure-analysis.md#10-three-things-that-broke-in-the-occupancy-map-fixed)) |
| **Fit band vs. claim band** (floor, walls) | A thin band (2 cm) fits the plane or line precisely; a wider slab (±5 cm) claims the whole noisy surface, so a cluttered desk is used up in one round and a thick wall isn't found twice | Floor support 4.7% → 10.2% (over the 5% minimum); synthetic floor test 199 of 200 |
| **Snapshot / solve / apply for async BA** | The back end gets a copy of the window and never sees the map, so the map needs no lock: the only locks are inside the two queues | Worst pose gap 128 → 21 ms; ATE unchanged (6.11 cm), measured with v1.0 ([Real-time](results.md#real-time-performance)) |
| **Queues of 1; drop-oldest for live input** | Little's law: latency = frames in flight ÷ throughput, so bigger queues only add latency. For a live camera, waiting is worse than losing an old frame | Queue 1 = same throughput as 4 at half the latency; fr3 realtime drops 21% at no observed accuracy loss |

## Threading and ownership

Each object belongs to one thread; data moves between threads only through queues (moved, never shared).

| Thread | Owns | Talks through |
| --- | --- | --- |
| loader | image files; each `FramePacket` until it's pushed | `q1` (push) |
| segmenter | the ONNX Runtime session, the mask dilation kernel | `q1` (pop), `q2` (push) |
| main (tracker) | `VisualOdometry` (map, keyframes, pose graph, loop detector), CSV, trajectory, Rerun logging | `q2` (pop); BA jobs (push, drop-oldest), BA results (`tryPop` each frame) |
| back end | one `LocalBaJob` copy at a time, its own Ceres problem | BA jobs (pop), BA results (push) |

Shared read-only: the frame list, the dataset folder, the camera. Errors in any thread travel to the main thread as `std::exception_ptr` and are rethrown there; every thread is joined, also on errors.

## Testing strategy

- **Synthetic scenes with known answers:** projected point grids with known motion (PnP, BA, pose graph), a sliding textured wall (async BA), noisy floors under denser desks (floor RANSAC), point sets along known walls, hand-built grids (A\*, inflation, unknown = blocked).
- **Byte-identical checks when restructuring:** splitting BA into snapshot/solve/apply, adding the viewer and the pipeline each kept trajectories identical to the code before.
- **Sanitizers:** Debug builds run every test under ASan + UBSan; a CI job runs the concurrency tests under ThreadSanitizer. CI builds and tests on Linux, macOS and Windows; a separate workflow builds the Docker image on x86.
- **Several runs for anything start- or timing-dependent:** ATE as mean ± std over 5 start frames; timings as the median of 5 runs on AC power.

## Known limitations

- **No desk class:** Pascal VOC has none, so desks stay unlabeled obstacles.
- **Unknown = blocked:** the planner treats unseen floor as an obstacle, so the robot's limit can come from what was filmed rather than from the room.
- **Manhattan walls:** walls that aren't at right angles to the room are treated as furniture.
- **Async BA:** keyframes created after a BA snapshot aren't moved along with its result (moving them was tried: fr1/room got worse). At a real 30 FPS the results land 4–5 frames late: fr2 matches sync, fr1 doesn't ([failure analysis, section 14](failure-analysis.md#14-async-ba-the-delay-not-the-method-costs-accuracy)).
- **Platform differences:** GCC (Linux) and Clang (macOS) round differently, RANSAC amplifies it, and single runs differ by up to 0.7 cm with loop closure, more without ([failure analysis, section 11](failure-analysis.md#11-linux-and-macos-give-different-single-runs)).
- **Masking:** removing people doubles the correct loops but doesn't reliably improve ATE ([Dynamic scenes](results.md#dynamic-scenes)).
