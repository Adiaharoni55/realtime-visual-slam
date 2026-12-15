# Failure analysis

Options named in the sections below are those of the version that was measured; many were removed later to keep the project small, and are in the git tag `pre-cleanup`.

Sections 1–5 cover the visual odometry, section 6 the backend, sections 7–9 loop closure and dynamic scenes, section 10 the occupancy map, section 11 the difference between Linux and macOS, section 12 the map-reuse stages that didn't help, and section 13 the search for the largest remaining error: a covisibility window for BA (no gain), an oracle test of the loop edges, and the fr2 depth scale; section 14 why async BA was less accurate than sync (the result delay), and section 15 gravity from the accelerometer for the floor and the map.

Frame-to-keyframe RGB-D visual odometry: ORB features, PnP + RANSAC on depth-backprojected points, and a new keyframe after 0.05 m, 5° or fewer than 100 inliers. No backend optimization yet. Evaluated with [evo](https://github.com/MichaelGrupp/evo) (`--align`; RPE over 1-second windows, all pairs).

## Summary

| Sequence | Motion | Frames | Keyframes | ATE | RPE (1 s) | Min inliers | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fr1/xyz | slow, back and forth | 796 | 138 | 5.00 cm | 2.34 cm/s | — | 0 |
| fr2/desk | ~0.19 m/s, 18.9 m loop | 2,965 | 373 | 13.3 cm | 1.62 cm/s | 50 | 0 |
| fr1/desk | ~0.4 m/s, fast handheld | 596 | 172 | 6.49 cm | 3.97 cm/s | 29 | 0 |

Tracking never failed outright. The weaknesses below are where the margin got thin, and where error comes from.

The fr3 sequences of v0.3 (mean ± std over 5 runs, see section 9):

| Sequence | Scene | Frames | Failures | Odometry ATE | Best ATE |
| --- | --- | --- | --- | --- | --- |
| fr3/structure_texture_far | static, repeating texture | 907 | 0 | 8.54 ± 0.51 cm | 4.55 ± 0.39 cm (local BA) |
| fr3/sitting_xyz | two people sitting | 1,219 | 55 | 19.29 ± 0.03 cm | 4.21 ± 0.01 cm (loop closure) |
| fr3/walking_xyz | two people walking | 827 | 107 | 18.37 ± 0.02 cm | 12.15 ± 0.03 cm (loop closure) |

## 1. Ground-truth gaps silently dropped frames (fixed)

The first fr2/desk run gave an ATE of 112 cm, with single-frame jumps of up to 94 cm. The timestamps of the jumps showed the cause: consecutive "frames" were up to 2 seconds apart. The motion-capture ground truth has gaps (one of 12 s), and the dataset loader skipped every frame without a close ground-truth pose, so 705 of 2,965 frames never reached the tracker, which then had to jump across each gap in one step.

**Fix:** ground truth is now optional (`std::optional<Pose>`); a frame needs only RGB and depth to be tracked. Two unit tests guard the behavior.

| fr2/desk | Before | After |
| --- | --- | --- |
| Frames tracked | 2,260 | 2,965 |
| Largest step between frames | 94.1 cm | 3.0 cm |
| ATE | 112 cm | 13.3 cm |
| RPE | 25.2 cm/s | 1.62 cm/s |

**Lesson:** evaluation data must never decide what the system sees. The unit tests passed and no frame "failed"; only measuring against ground truth exposed the bug.

## 2. Motion blur

On fr1/desk, the camera moves about twice as fast as on fr2/desk. Around t ≈ 5–6.5 s the images are visibly blurred, and inliers drop to 29 (from 107 matches). Blur hurts ORB in two ways: fewer sharp corners are detected, and the descriptors of the remaining ones are smeared, so more matches are wrong. The keyframe rate shows the strain: a new keyframe every 3.5 frames on fr1/desk, against about 8 on fr2/desk.

![Blurred frame (fr1/desk, t = 5.1 s)](images/fr1_desk_blur.png)

## 3. Close, thin, repetitive foreground objects

The weakest moment on fr2/desk (t ≈ 66 s) is a plant close to the camera, partly combined with blur. The inlier ratio falls from about 70% (485 of 679) to 36% (50 of 140). Three reasons:

- the plant hides the textured objects on the desk behind it;
- the leaves look alike, so features match the wrong leaf;
- depth is unreliable at the edges of thin objects (pixels mix the leaf and the background), which gives wrong 3D points.

![Plant close to the camera, hiding the desk (fr2/desk, t ≈ 66 s)](images/fr2_desk_plant.png)

![Inliers over time on fr2/desk](images/fr2_desk_stats.png)

## 4. Few inliers does not mean large error

At t ≈ 66 s the ATE curve shows no jump: the error keeps rising slowly, from about 4 cm at t ≈ 52 s to about 10 cm at t ≈ 70 s. The remaining 50 inliers were correct. Few inliers means less margin for the next hard frame, not necessarily a wrong pose.

## 5. Accumulated drift is the main error source

On fr2/desk, the ATE over time is U-shaped: 22–26 cm at the start, about 4 cm in the middle, 16–18 cm at the end. That's the signature of slow drift. The alignment fits the middle of the trajectory best, and the two ends, which drifted in opposite directions, end up furthest from the truth. On the map, the camera's loop around the desk doesn't close. Keyframes already reduce drift (ATE 45.8 → 13.3 cm against frame-to-frame tracking), but odometry alone can't remove error it has already accumulated.

![ATE over time on fr2/desk](images/fr2_desk_ate.png)

## 6. Bundle adjustment and loop closure interact

BA alone improves ATE on all four sequences, and loop closure alone improves it strongly. Combined, the result is better than loop closure alone on fr1/desk and fr1/room, but worse on fr2/desk (4.6 → 6.1 cm).

An experiment explains part of it: without re-measuring the chain edges from the BA-refined poses, the pose graph converges to exactly the loop-closure-only result (identical to 4 decimals). Its solution depends only on the edges, so BA's work is discarded. With re-measured edges, BA counts, but every edge is still weighted equally, although BA-refined chain edges and PnP loop edges differ in accuracy. Weighting edges by their uncertainty, and a global BA after loop closure with merged map points (as in ORB-SLAM), are the next steps.

Later measurement (section 13): most of the fr2/desk gap was a 3% depth scale error. With TUM's fr2 depth correction, BA + loop closure is 1.9 cm, better than loop closure alone (3.2 cm).

## 7. False loops from repeating texture (fixed)

On the static control scene fr3/structure_texture_far, loop closure made ATE worse instead of better: 41.7 cm with loops against 8.7 cm with odometry alone. All 7 accepted loops connected cameras about 1.5 m apart, and they had passed PnP verification with 51–87 inliers.

**Check:** every accepted loop edge is logged (`output/loops.csv`) and compared with the ground truth's relative pose between the two keyframes (`scripts/check_loops.py`). fr2/desk serves as the reference for correct loops.

| | Loops | Translation error | Rotation error |
| --- | --- | --- | --- |
| fr2/desk | 25 | median 1.2 cm, max 2.2 cm | median 0.40°, max 1.21° |
| structure_far, 6 loops | 6 | 6–27 cm | 1.2–6.0° |
| structure_far, loop 74 → 106 | 1 | **2.34 m** | **45.8°** |

Six loops are real revisits seen from about 1.5 m apart, correct but imprecise. One, 74 → 106 with 51 inliers, is false.

**Why PnP accepted it:** the scene repeats the same texture. With a repeating pattern, the matches are consistently wrong: every descriptor matches the same element of the neighboring repetition, so one wrong motion explains them all, with many inliers. On fr1/room, false candidates had 0–7 inliers because their matches were random; here they're systematic, and an inlier threshold can't tell them apart.

**Fix: a consistency check against odometry.** Odometry drifts, but slowly, so a real loop can't disagree with it by more than the drift since the old keyframe. The disagreement is `predicted⁻¹ · measured`, with `predicted` the relative pose from the pose graph. A loop is accepted only if it's within 0.2 m + 10% of the path in between, and 10° + 3° per meter. The 74 → 106 loop disagrees by 2.37 m and 46.6° after about 2 m of path (limits: ≈0.4 m and ≈16°).

The first version used a fixed 20° rotation limit. It rejected 29 real loops on fr1/room, where odometry had drifted about 22° over 12 m of path; their ground-truth errors were at most 3.7 cm and 2.5°. Rotation drift grows with the path like translation drift does, so the rotation limit now grows too.

| Sequence | Loops before → after | Rejected by the check | ATE before → after |
| --- | --- | --- | --- |
| structure_far | 7 → 6 | 1 (74 → 106) | **41.7 → 5.8 cm** |
| fr1/xyz, fr1/desk, fr2/desk, fr1/room | 53, 28, 25, 47 (unchanged) | 0 | unchanged (1.3, 4.1, 4.6, 9.8 cm) |

The decision is a separate function, `loopConsistentWithOdometry()`, with unit tests for the 74 → 106 case, the fr2/desk case (30 cm after 18 m: accepted) and each limit on its own.

**Lesson:** geometric verification checks that the matches agree with each other, not that they're right. A second, independent source of information (here odometry) catches what the first one can't.

## 8. Edge weighting

Three results point to the same cause:

- **structure_far:** the 6 remaining loops are correct but imprecise (6–27 cm). Loop closure alone still helps against odometry (8.54 ± 0.51 → 5.81 ± 0.18 cm), but on top of local BA it costs accuracy: 4.55 ± 0.39 → 5.29 ± 0.06 cm, and RPE doubles (2.07 → 4.14 cm).
- **fr2/desk:** BA + loop closure is worse than loop closure alone (4.6 → 6.1 cm, section 6).
- **sitting_xyz:** masking doubles the number of loops (39 → 84, all correct against the ground truth), yet ATE gets worse (4.21 ± 0.01 → 4.87 ± 0.02 cm) and so does RPE (3.78 → 4.54 cm).

**Likely cause:** every edge in the pose graph has the same weight. A loop edge measured by PnP between keyframes 1.5 m apart, accurate to 10–25 cm, counts as much as a BA-refined chain edge accurate to about 1 cm. More loops then means more imprecise constraints pulling on the trajectory, and better chain edges (BA) lose against them.

**Next step:** weight each edge by its uncertainty, for example from the PnP covariance or the inlier count and baseline of a loop, so imprecise loops pull less. This is still a hypothesis; the experiment is to compare the three cases above with weighted edges.

## 9. Dynamic scenes and noise

### People are the problem, not the camera

A control experiment with the same fr3 camera, configuration and code on a static scene:

| fr3 sequence | Median inlier ratio | Failures | Odometry ATE / RPE |
| --- | --- | --- | --- |
| structure_texture_far (static) | 0.81 | 0 | 8.7 cm / 2.8 cm |
| sitting_xyz (people sitting) | 0.31 | 55 | 19.3 cm / 5.1 cm |
| walking_xyz (people walking) | ~0.2–0.3 | 107 | 18.3 cm / 12.2 cm |

With people in view, the inlier ratio falls from 0.81 to 0.31: their keypoints move with them, and PnP can't explain them with the camera's motion.

### What masking can and can't fix

Masking removes keypoints on people (18.6% of the image on walking, 23.4% on sitting, on average). Where people are in view, it helps a lot: on walking frame 60, inliers go from 116 to 231. It also doubles the number of correct loops on both sequences, likely because keyframes are then described by the static background only.

It can't fix the failures. They come in one burst per sequence (walking: 6–14 s; sitting: 16–20 s), while the camera faces the high ceiling: too far for the depth sensor, so valid depth drops to 0.40–0.49 of the image (0.54–0.73 elsewhere), few keypoints get a 3D point, and frames fail with 9–15 inliers. With the mask, 106 of walking's 107 failed frames are the same frames. Each failure loses that frame's motion, which likely dominates ATE more than masking can improve it.

### The noise level

Changing one keypoint can change which frames become keyframes, which changes everything after it. So a single run's ATE can't show small differences. Each configuration is run 5 times, starting at frames 0–4 (`--start`): almost the same data, but the keyframes fall differently. Results are mean ± std (`scripts/noise_runs.py`).

- Most spreads are small: 0.01–0.2 cm on the dynamic sequences, 0.2–0.5 cm on structure_far. A shift of 1–4 frames is a weak perturbation, so these spreads are a lower bound on the noise, not an upper one.
- One configuration is bimodal: walking with loop closure and mask lands on either about 10.1 cm (starts 1 and 3) or about 15.5 cm (starts 0, 2 and 4). A single run of it could show masking as a 2 cm gain or a 3 cm loss.

### A false detection on the static scene is a real effect, not noise

Masking should change nothing on the static scene, yet odometry ATE improves from 8.54 ± 0.51 to 5.41 ± 0.23 cm: the ranges don't overlap. The model marks 0.06% of the pixels on average, but that hides where: on 71 frames (about 327–440), it marks up to 2.4% of the image, a blurred, beige, folded patch at the poster's top-right corner, where the poster meets the far wall. There's no person in the scene.

The effect is local. Mean translation error over 30-frame windows:

| Frames | 0–300 | 300–330 | 330–450 | 450–600 | 600–877 |
| --- | --- | --- | --- | --- | --- |
| no mask | 1.57 cm | 2.29 cm | **4.14 cm** | 2.00 cm | 1.80 cm |
| mask | 1.57 cm | 2.29 cm | **3.66 cm** | 1.75 cm | 1.80 cm |

The two runs are identical until the mask switches on, and the difference lies where the mask is active and just after it, in the worst-tracked stretch of the sequence. So part of masking's gain may come from removing bad regions rather than people.

**Hypothesis (not tested):** keypoints on that patch are unreliable because it's blurred and lies on a depth edge, where pixels mix the poster and the wall (as with the plant in section 3). **Experiment:** mask the same patch by hand, and patches of the same size elsewhere, to separate "removing bad keypoints" from chance.

## 10. Three things that broke in the occupancy map (fixed)

All on fr1/room, ground-truth poses unless noted.

**The desk was chosen as the floor.** The first fit took the plane with the most points: the desk tops (20.8% of the points), 0.75 m above the real floor, with 13% of all points "under the floor". Taking the lowest plane wasn't enough at first: removing a ±2 cm band per round spent 3 of the 4 rounds on desk layers (keyboards and books lie at slightly different heights), and the floor's noisy far points (Kinect at 3–4 m) left it with 4.7% of the points, under the 5% minimum. Fix: each plane claims a ±5 cm slab, so a cluttered desk is used up in one round and the whole noisy floor counts (10.2%). A later synthetic test with ±4 cm noise also showed that 500 RANSAC tries rarely draw three floor points once the floor is ~11% of what's left (50 of 200 seed pairs passed); 4000 tries scored on 5000 random points and 5 refits on the slab pass 199 of 200.

**Rays erased the desks.** In a 2D grid, a ray from the camera (~1.5 m high) to the wall behind a desk crosses the desk's cells, far above them. Per frame a desk cell got ~6 hits (+0.85) and ~100 such rays (−0.4), so desks came out as free floor. Fix: within one frame each cell is updated once, and a cell an obstacle point hit stays occupied (OctoMap's per-scan rule). Occupied cells went from 1,721 to 5,295, and the desks appeared as black blocks.

**One blurry frame made a sofa.** Votes were counted per point, so 42 sampled pixels of a misread desk patch in one frame were 42 votes, and a "sofa" appeared on the map. Fix: one vote per cell per frame, for the cell's most common class that frame, so "3 votes" means "3 frames agree". The label also needs ⅓ of all the cell's votes, background included: a strict majority dropped real monitors, whose 5 cm columns also hold desk and keyboard points (measured: monitors 73 → 17 cells with a majority, 42 with ⅓; the extra cells checked by eye were real).

## 11. Linux and macOS give different single runs

The Docker image (Linux, GCC) and the native macOS build (Clang) run the same code on the same data, and each is deterministic (repeated runs are byte-identical), but they don't give the same trajectories. Single runs, ATE in cm, macOS / Linux:

| Sequence | Odometry | + local BA | + loop closure | + BA + loop closure |
| --- | --- | --- | --- | --- |
| fr1/xyz | 5.00 / 5.12 | 3.88 / 3.51 | 1.33 / 1.38 | 1.37 / 1.40 |
| fr1/desk | 6.49 / 7.41 | 5.31 / 7.15 | 4.13 / 3.42 | 3.62 / 2.94 |
| fr2/desk | 13.28 / 12.83 | 9.47 / 9.13 | 4.56 / 3.86 | 6.11 / 5.74 |
| fr1/room | 30.34 / 23.01 | 28.90 / 22.39 | 9.83 / 10.13 | 9.27 / 9.26 |

**Is it noise?** No: fr2/desk with BA + loop closure, started at frames 0–4, gives 6.13 ± 0.03 cm on macOS and 5.80 ± 0.11 cm on Linux, with no overlap.

**Where it starts:** on the first frames, the ORB matches are identical on both platforms (679, 668, 692, …), but `solvePnPRansac` finds different inlier counts from frame 1 on (485 vs. 533). The tracking runs on one thread, so thread timing isn't the cause. The most likely cause is that GCC and Clang round some floating-point operations differently (fused multiply-adds, different math libraries): a point at 1.999 px on one is at 2.001 px on the other, RANSAC's 2 px threshold flips, a different model wins, and the trajectories drift apart. (Not proven: that would take building OpenCV without FMA on both.)

**What it means:** odometry, which only accumulates, differs most (fr1/room: 30.3 vs. 23.0 cm); loop closure pulls the platforms back together (9.27 vs. 9.26 cm). Neither platform is better: Linux is lower on fr2/desk and fr1/room, higher on fr1/desk. The conclusions hold on both: loop closure is the largest gain everywhere, and BA + loop closure is worse than loop closure alone on fr2/desk. A difference under ~0.7 cm between two single runs isn't a result.

## 12. Map reuse: per-frame refinement and fusion after loops didn't help

Map reuse has three stages (docs/map-reuse.md). Stage A (new keyframes re-find existing map points) was kept. Stages B and C were measured and removed; their code is in the tag `exp/map-reuse-bc` (`--map-reuse-stage B` / `C`). ATE in cm, BA + loop closure, mean ± std over 5 runs (`--start 0..4`, `--ceres-threads 1`):

| Sequence | Without reuse | A | B (+ refine every frame) | C (+ fuse after loops, full BA) |
| --- | --- | --- | --- | --- |
| fr1/xyz | 1.38 ± 0.01 | 1.40 ± 0.02 | 1.45 ± 0.10 | 1.34 ± 0.04 |
| fr1/desk | 3.63 ± 0.01 | 2.97 ± 0.02 | 2.73 ± 0.18 | 2.31 ± 0.10 |
| fr2/desk | 6.13 ± 0.03 | 5.77 ± 0.03 | 5.61 ± 0.16 | 7.49 ± 0.11 |
| fr1/room | 9.34 ± 0.22 | 6.90 ± 0.02 | 9.49 ± 1.09 | 9.64 ± 2.33 |

**B makes runs unstable.** It re-estimates every frame's pose by PnP against the local map. With BA only (no loops), the spread over 5 starts grows from 0.02 to 2.34 cm on fr1/desk and from 0.02 to 1.22 cm on fr1/room. The mean on fr1/room goes back from 21.7 (A) to 27.8 cm. A refined pose that is slightly off becomes the reference for the next keyframe, and its errors aren't averaged out the way BA averages them. It also amplifies Ceres's multithreading noise: with 4 threads two identical B runs differ, while A stays byte-identical.

**C hurts fr2/desk.** The full BA after loop closure lowers rotation error (1.89° → 1.49°) but raises ATE from 5.61 to 7.49 cm. This is the same interaction as section 6: loop edges are imprecise, and a full BA with all fused points spreads their error over the whole map.

**A on repeating texture (fr3/structure_texture_far).** Guided matching is where wrong matches on repeating texture would show up, so this scene was checked separately (5 runs). Local BA: 4.55 ± 0.39 → 1.13 ± 0.03 cm. The same 6 loops are accepted, with the same errors, none wrong. But BA + loop closure gets worse, 5.29 ± 0.06 → 6.10 ± 0.05 cm: these loop edges are off by 6–27 cm (section 7), and BA alone is now far more precise than that, so the pose graph pulls the trajectory toward the imprecise loops (section 6). Weighting edges by their uncertainty (next steps) is what this needs.

**Cost of A.** Points are seen 1.8–2.5 times instead of 1.3–1.5 times, so each local BA has more observations and more fixed keyframes: ms per frame goes from 20–26 to 27–43, almost all of it local BA (fr2/desk: 4.6 → 11.5 ms). In the real-time configuration it still fits: fr2/desk, pipeline + async BA, 0 frames over 33 ms (worst gap 16 ms).

## 13. The largest remaining error: depth scale, not the back end

After stages B and C (section 12), a third back-end change didn't help either. Before trying a fourth, the remaining error was taken apart.

**Covisibility window for local BA (removed, tag `exp/covis-ba`).** Instead of the newest 10 keyframes in a row, BA moved the newest keyframe, its most covisible keyframes and a few recent ones. Rule fixed in advance: replace the default only if mean BA + loops ATE is lower on at least 3 of 4 sequences and no worse than 2 std on any. ATE in cm, mean ± std over 5 runs (`--start 0..4`, `--ceres-threads 1`):

| Sequence | Newest 10 (default) | Newest + 10 covisible | Newest + 15 covisible | + 10 covisible + 3 recent |
| --- | --- | --- | --- | --- |
| fr1/xyz | 1.40 ± 0.02 | 1.37 ± 0.02 | 1.38 | 1.38 |
| fr1/desk | 2.97 ± 0.02 | 2.97 ± 0.02 | 2.97 | 2.97 |
| fr2/desk | 5.77 ± 0.03 | 5.76 ± 0.03 | 5.76 | 5.76 |
| fr1/room | 6.90 ± 0.02 | 6.92 ± 0.03 | 7.10 ± 0.01 | 6.92 |

None passes. The windows hardly differ: a new keyframe's most covisible keyframes are mostly its newest predecessors (10–11 free keyframes on average against 9.7), and older keyframes that see the same points are already in the problem as fixed poses. 15 covisible keyframes add 50% observations and make fr1/room worse.

**Oracle test: are the loop edges the limit?** Diagnostic only, it uses the ground truth: `--oracle-loops` replaces every accepted loop edge's PnP measurement by the true relative pose before the pose graph is optimized (the pose graph runs once, after the last frame, so tracking is unchanged). Same loops, same BA, mean ± std over 5 runs:

| Sequence | Loop edge error (median / max) | BA + loops | With true loop edges |
| --- | --- | --- | --- |
| fr1/xyz | 1.3 / 4.9 cm | 1.40 ± 0.02 | 1.32 ± 0.03 |
| fr1/desk | 1.9 / 8.3 cm | 2.97 ± 0.02 | 2.42 ± 0.03 |
| fr2/desk | 1.1 / 2.2 cm | 5.77 ± 0.03 | 5.71 ± 0.06 |
| fr1/room | 1.3 / 4.8 cm | 6.90 ± 0.02 | 6.74 ± 0.02 |

Perfect loop edges gain 0.06–0.16 cm, except on fr1/desk, where a few loop edges are off by 7–8 cm (0.55 cm). The covisibility window doesn't help with true loop edges either (fr1/room 6.76, fr2/desk 5.70). So the back end isn't what limits these sequences.

**The scale.** Aligning with a scale factor as well (evo `--correct_scale`) shows a systematic error: the factor that best fits the ground truth is the same in every run, and it's there before BA and loops already (odometry alone), so it comes from the depth:

| Sequence | Scale (odometry → final) | ATE | ATE with scale aligned |
| --- | --- | --- | --- |
| fr2/desk | 0.960 → 0.970 | 5.77 | 1.98 |
| fr1/room | 1.049 → 1.051 | 6.90 | 4.82 |
| fr1/desk | 1.012 → 1.020 | 2.97 | 2.44 |
| fr1/xyz | 1.02 → 1.02–1.03 | 1.40 | 1.33 |
| fr3/structure_texture_far (control) | 1.002 → 1.023 | 6.10 | 4.98 |

On fr2, every trajectory is 3–4% too large. TUM's documentation (file_formats, "Calibration of the depth images") lists a depth correction factor per camera, fr1 1.035, fr2 1.031, fr3 1.000, and adds: "We already pre-scaled the depth images of all sequences accordingly, so that no action on your side is necessary." The measurements disagree for fr2: 1/1.031 = 0.970, exactly the factor found on fr2/desk. fr3, whose factor is 1.000, shows no scale error before loops (the 1.023 after loops comes from its imprecise loop edges, section 7).

**The fix and the held-out check.** Depth was converted with a hard-coded 5000 in four places; it's now one value of the camera config (`depth_factor`, default 5000, byte-identical results). `configs/tum_fr2.yaml` sets 5000 × 1.031 = 5155. The factor is TUM's published one, not fitted. It was judged on fr2/xyz, which wasn't used to find the problem (same camera); fr3/structure_texture_far is the control. Mean ± std over 5 runs:

| Sequence | Mode | ATE with 5000 | ATE with 5155 | Scale | RPE (30 frames) |
| --- | --- | --- | --- | --- | --- |
| fr2/xyz (held out) | BA | 1.12 ± 0.01 | **0.49 ± 0.01** | 0.973 → 1.002 | 0.47 → 0.43 |
| fr2/xyz (held out) | BA + loops | 1.33 ± 0.03 | **0.46 ± 0.02** | 0.967 → 0.997 | 0.49 → 0.43 |
| fr2/desk (showed the problem) | BA | 8.58 ± 0.00 | 4.50 ± 0.01 | 0.960 → 0.989 | 1.54 → 1.07 |
| fr2/desk (showed the problem) | BA + loops | 5.77 ± 0.03 | 1.89 ± 0.01 | 0.970 → 0.999 | 1.48 → 1.08 |
| fr3/structure_texture_far (control) | both | | identical | 1.002 | |

On held-out fr2/xyz the error drops 2.9×. The ATE with scale aligned hardly changes (0.47 → 0.45 cm), so the whole gain is the scale: a calibration fix, not a better algorithm. One cost: rotation error on fr2/xyz with loops goes from 1.59° to 1.71° (std 0.08°).

**fr1 stays at 5000.** Its sequences want different factors (1.02 on fr1/xyz and fr1/desk, 1.05 on fr1/room), and in the opposite direction from TUM's fr1 factor, so there is no defensible constant: a known limitation, not something to tune on these sequences. TUM's fr1 factor was still measured (5000 × 1.035 = 5175), judged on fr1/desk2, which wasn't used before. BA + loops, mean ± std over 5 runs:

| Sequence | ATE with 5000 | ATE with 5175 | Scale |
| --- | --- | --- | --- |
| fr1/desk2 (held out) | **4.53 ± 0.10** | 6.66 ± 0.09 | 1.023 → 1.059 |
| fr1/xyz | **1.40 ± 0.02** | 1.62 ± 0.04 | 1.026 → 1.057 |
| fr1/desk | **2.97 ± 0.02** | 5.10 ± 0.03 | 1.020 → 1.056 |
| fr1/room | **6.90 ± 0.02** | 9.76 ± 0.03 | 1.052 → 1.090 |

It makes every fr1 sequence worse: fr1 trajectories are already too small, and the factor shrinks them further (the scale error doubles). So the fr1 data isn't pre-scaled the way fr2 is missing its factor; the fr1 scale error remains a measured limitation.

**What it says about sections 6 and 12.** On fr2/desk, much of what looked like drift (section 5) and like BA and loop closure working against each other (section 6) was a 3% scale error that no back end can remove. Improvements to BA were measured against an error budget dominated by the sensor.

## 14. Async BA: the delay, not the method, costs accuracy

After the fr2 depth correction, the real-time configuration (pipeline + async BA) gave 2.3–2.9 cm on fr2/desk against 1.9 cm sequential. Two suspects: keyframes made after a BA job's snapshot don't move when its result arrives, and results arrive late. Each was given a setting; BA + loops, 5 runs (async runs aren't deterministic), ATE in cm:

| Sequence | sync | async | async + follow | async, 30 FPS camera | 30 FPS camera + follow |
| --- | --- | --- | --- | --- | --- |
| fr2/desk | 1.89 ± 0.01 | 2.92 ± 0.07 | 1.94 ± 0.03 | **1.89 ± 0.01** | 1.89 ± 0.01 |
| fr2/xyz | 0.46 ± 0.02 | 0.46 ± 0.02 | 0.46 ± 0.02 | 0.46 ± 0.02 | 0.46 ± 0.02 |
| fr1/desk | 2.97 ± 0.02 | 4.04 ± 0.30 | 4.05 ± 0.26 | 3.19 ± 0.04 | 3.17 ± 0.03 |
| fr1/room | 6.90 ± 0.02 | 9.85 ± 0.81 | 12.85 ± 1.65 | 8.19 ± 0.29 | 7.22 ± 0.94 |
| Result delay | 0 | 21–27 frames | 22–27 frames | 4–5 frames | 4–5 frames |

"Follow" (tag `exp/async-follow`) moves those keyframes and their new points rigidly with the job's newest keyframe, as the current pose already does. It fixed fr2/desk but made fr1/room much worse (9.85 → 12.85 cm), so it fails the rule and was removed. The delay explains the gap: the benchmark feeds frames as fast as tracking runs (118 FPS), so each result lands about 26 frames late and many jobs are dropped (219 on fr2/desk). With the simulated 30 FPS camera (`--realtime`), results land 4–5 frames late, and fr2/desk and fr2/xyz match sequential exactly. On fr1, where the camera moves faster, a gap remains even at 30 FPS (fr1/desk 3.19 vs. 2.97 cm, fr1/room 8.19 vs. 6.90 cm).

## 15. Gravity from the accelerometer: a sure floor, but no better room map

The floor fit takes "up" from the cameras' average orientation, allowing the floor normal 20° from it. A handheld camera looks down, so that hint is tilted: 15° on fr1/room. TUM's Kinect also records an accelerometer, which measures gravity directly. `rtvm_export_cloud` now uses it, with a 5° limit, whenever the camera config has the calibration and the sequence has the data (fr1); `--no-gravity` gives the old behavior.

**The data** (`scripts/check_gravity.py`, in tag `pre-cleanup`): fr1 and fr2 have `accelerometer.txt`, and fr3's files are empty. Units are m/s² (median length 9.8), with about 200 real updates per second (logged ~850 times per second, with repeats) and no gaps. On fr1, 76–92% of the samples are within 1 m/s² of g; the rest is hand motion, which is dropped.

**Calibration** (`scripts/calibrate_gravity.py`): the fixed rotation from accelerometer to camera axes, `R_cam_acc`, was fitted once with Kabsch on 0.5 s windows of fr1/xyz and fr1/desk. "Up" in the motion-capture frame was fitted together with it, and it comes out 0.43° from the mocap z-axis. The ground truth is used only for this lab calibration. Held-out results:

| Sequence | Per-window error, median / p95 | Mean up over the sequence, error |
| --- | --- | --- |
| fr1/desk2 (held out) | 3.3° / 6.9° | 0.42° |
| fr1/room (held out) | 2.6° / 5.4° | 0.31° |

The plan's gate was a 2° median per window, and that isn't met. But the error is hand motion, not calibration: longer windows get worse, because the camera turns within the window, while the mean over a sequence is within 0.3–0.4°. The floor uses that mean. fr2 couldn't be calibrated, because fr2/xyz barely rotates, which leaves rotation and "up" ambiguous (the fit came out 28° off on fr2/desk). fr3 has no data. So gravity is fr1 only.

**The decision rule, written before measuring:**
- (a) gravity within 2° of the floor normal found with ground-truth poses;
- (b) a 5° limit passes the 200-seed noisy-floor test at least as well as today;
- (c) the SLAM map's height difference and desk gap drop measurably;
- (d) no other map number gets worse.

fr1/room, the SLAM map (BA + loops, aligned with evo) against the reference map:

| Run | Angle to hint | Points < −5 cm | SLAM tilt | Height diff | Desk gap, SLAM (ref. 0.7 cm) | IoU occupied exact / 5 cm | IoU free | Walls, median (matched) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline (cameras' up, 20°) | 14.94° | 282 | 0.42° | 5.7 cm | 0.5 cm | 0.687 / 0.957 | 0.745 | 10.6 cm / 4.75° (5 of 6) |
| `--gravity` (5°) | **0.27°** | 282 | 0.42° | 5.7 cm | 0.5 cm | 0.687 / 0.957 | 0.745 | 10.6 cm / 4.75° (5 of 6) |
| `--gravity --level` | 0.27° | 282 | | 6.1 cm | 0.7 cm | 0.687 / 0.957 | 0.736 | 2.4 cm / 1.39° (4 of 6) |

**How it scored:**
- (a) passes: gravity is 0.27° from the ground-truth floor normal, and 0.85° with SLAM poses.
- (b) passes, but the test can't tell the two apart: 200 of 200 with a 5° limit and a hint 0, 1 or 2° off, and also 200 of 200 with today's 20° limit and a hint 15° off.
- (c) fails. With `--gravity` the fit picks the same floor plane, to the last digit, so the map is identical. The baseline had nothing to fix: since map-point reuse, the SLAM map is tilted only 0.42° (the plan's 1.6–2° was measured before it), and the desk gap is 0.5 cm.
- `--level` also fails. It turns the SLAM map by 0.24° onto the reference's gravity up, but per-map gravity with SLAM poses is only accurate to a few tenths of a degree, the same size as the tilt. The height difference rises (5.7 → 6.1 cm) and free IoU drops. The walls look much better, but they're the unstable measure: fitted on shared 5 cm cells, and one fewer matched. `--level` was removed (kept in tag `exp/gravity-level`).

So, by the rule, gravity would have stayed off.

**What gravity does fix: the floor on desk sequences.** Ground-truth poses, `--floor` only:

| Sequence | Cameras' up vs. gravity | Without gravity | With gravity |
| --- | --- | --- | --- |
| fr1/xyz | 43.9° | not found | found, 1.8° from gravity, desk tops at 0.70–0.75 m |
| fr1/desk | 33.2° | not found | found, 0.7° |
| fr1/desk2 | 27.5° | not found | found, 1.1° |
| fr1/room | 14.9° | found | the same plane |

The camera looks down at the desk, so the cameras' average up is 27–44° from vertical, and the real floor falls outside the 20° limit. With gravity, the floor is found on all four. This wasn't part of the pre-registered rule, which was about the room map; it was measured afterwards and checked by eye (the floor points colored green in the cloud: on the floor only, almost nothing below it).

**Decision: gravity kept, `--level` dropped.** Gravity is now the default for the floor: it changes nothing where the old hint worked (fr1/room: the same plane, the same map; fr2 and fr3, which have no calibration, aren't touched) and finds the floor where the hint found none. `--level` made the map worse and was removed (tag `exp/gravity-level`).

**Not done:** the plan's optional item 7, gravity as a soft constraint on each keyframe in the pose graph. The tilt it would correct (0.42° after alignment) is smaller than the constraint's σ (1–2°) and about the size of gravity's error with SLAM poses.

## Next steps

| Problem | Fix | Status |
| --- | --- | --- |
| A wrong estimate could be accepted | reject estimates with too few inliers or an impossible motion between frames | Done (v0.2) |
| Accumulated drift; the loop doesn't close | local bundle adjustment, pose graph and loop closure | Done (v0.2) |
| False loops from repeating texture pass PnP verification (section 7) | consistency check against odometry | Done (v0.3) |
| Moving objects (section 9) | segmentation masks for people | Done (v0.3): more correct loops, lower RPE on walking; ATE not reliably better |
| Single runs can mislead (sections 9 and 11) | report mean ± std over 5 runs | Done (v0.3) |
| BA and loop closure interact; imprecise loops hurt (sections 6 and 8) | weight edges by their uncertainty | Planned |
| Points seen by too few keyframes | map reuse: re-find local-map points at new keyframes (section 12) | Done (v1.1) |
| Merged map points + full BA after loops; per-frame refinement on the local map (section 12) | tried (tag `exp/map-reuse-bc`): C worse on fr2/desk, B unstable | Tried, removed |
| Failures while facing the ceiling: too little valid depth (section 9) | keep the motion through failed frames instead of losing it | Planned |
| fr2 trajectories 3–4% too large (section 13) | TUM's published fr2 depth correction (5000 × 1.031) in the camera config | Done |
| fr1 scale error, different per sequence (section 13) | TUM's fr1 factor (1.035) tried on held-out fr1/desk2: worse on every fr1 sequence | Open |
| Floor hint tilted 15–44° on handheld sequences (section 15) | gravity from the accelerometer (fr1) | Done, the default: same room map; finds the floor on fr1/xyz, desk and desk2, where it wasn't found |
| A level map from gravity (section 15) | `--level`; a gravity constraint in the pose graph | `--level` tried and removed (tag `exp/gravity-level`): worse height difference; the pose-graph constraint isn't tried |
| Async BA less accurate than sync (section 14) | move keyframes made after a snapshot with the result (tag `exp/async-follow`): fr1/room worse. At a real 30 FPS the gap is gone on fr2, not on fr1 | Tried, removed; fr1 open |
| Covisibility window for local BA (section 13) | tried (tag `exp/covis-ba`): no gain, also with true loop edges | Tried, removed |
| Bad regions at depth edges (section 9) | test the hypothesis: mask the patch by hand vs. random patches | Planned |
| Desk chosen as the floor; desks erased by rays; one-frame labels (section 10) | slab per plane, more RANSAC tries; one update per cell per frame; one vote per cell per frame | Done (v0.4) |