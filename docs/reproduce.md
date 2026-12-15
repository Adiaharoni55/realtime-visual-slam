# Reproducing every result

The commands behind each table and image in the [README](../README.md) and [results](results.md), from the repo root after a Release build (`cmake --preset release && cmake --build --preset release`) and with the TUM sequences in `data/` (see [Quick start](../README.md#quick-start)). For the ATE tables alone, Docker is simpler: see [Quick start](../README.md#quick-start).

`rtvm_run_vo` runs local BA and loop closure by default; `--no-ba` and `--no-loops` turn them off for the comparisons. `--start <frame>` skips the first frames (used for the repeated runs).

Some results were measured with scripts and options that have since been removed, to keep the project small: map-point reuse on/off, the threading modes one by one (real-time table), the depth-scale runs, the async BA runs and the loop-edge oracle test. Their code is in the git tag `pre-cleanup` (`git checkout pre-cleanup`), next to the tags named in the [failure analysis](failure-analysis.md).

## Tracking and loop closure

```bash
./build/release/rtvm_train_vocab models/orb_vocab.bin data/rgbd_dataset_freiburg1_xyz data/rgbd_dataset_freiburg1_desk data/rgbd_dataset_freiburg1_room
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml
evo_ape tum data/rgbd_dataset_freiburg2_desk/groundtruth.txt output/trajectory.txt --align
scripts/reproduce.sh all      # the whole ATE table, next to the README's numbers
```

## Dynamic scenes

```bash
# Export the segmentation model, run with masking, and the 5-run table
pip install torch torchvision onnx onnxruntime pillow
python scripts/export_segmentation.py      # writes models/deeplabv3_mobilenet.onnx
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg3_walking_xyz configs/tum_fr3.yaml --no-ba --mask
python scripts/noise_runs.py               # all configurations, ~30 min; writes output/noise_runs.csv
python scripts/check_loops.py data/rgbd_dataset_freiburg3_walking_xyz   # last run's loops vs. ground truth
```

## Occupancy map

```bash
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml
evo_traj tum output/trajectory.txt --ref data/rgbd_dataset_freiburg1_room/groundtruth.txt --align --save_as_tum
mv trajectory.tum output/trajectory_aligned.tum   # SLAM poses in the ground-truth frame
rm groundtruth.tum                                # evo also saves the reference
# Map from motion-capture poses vs. SLAM poses: IoU, walls, labels, heights (output/compare/)
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --poses data/rgbd_dataset_freiburg1_room/groundtruth.txt \
    --compare-poses output/trajectory_aligned.tum --out output/compare
# The README's map image, from SLAM's own poses (the raw trajectory, not the aligned one):
# labels, walls and an A* path for a 0.14 m robot. Start and goal are floor coordinates.
cp output/trajectory.txt output/trajectory_fr1_room.txt
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --poses output/trajectory_fr1_room.txt --robot-radius 0.14 --path 2.6 0.1 -0.2 2.6 \
    --out output/map_slam
cp output/map_slam/map_path.png docs/images/fr1_room_map.png
```

### Gravity (failure analysis, section 15)

```bash
python3 scripts/calibrate_gravity.py        # R_cam_acc (in configs/tum_fr1.yaml) and its error
# The floor on a desk sequence (measured on the motion-capture poses): found with gravity
# (the default), not found without it
GT=data/rgbd_dataset_freiburg1_desk/groundtruth.txt
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_desk configs/tum_fr1.yaml --poses $GT --out output/fr1_desk
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_desk configs/tum_fr1.yaml --poses $GT --no-gravity --out output/fr1_desk_hint
# The 200-seed floor test
./build/release/tests/rtvm_tests --gtest_also_run_disabled_tests --gtest_filter='*NoisyFloorSeedSweep'
```

## Rerun recordings

Configure with `-DRTVM_WITH_RERUN=ON`; viewer: `pip install rerun-sdk==0.44.0` (the same version as the C++ SDK).

```bash
cmake --preset release -DRTVM_WITH_RERUN=ON && cmake --build --preset release
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_xyz configs/tum_fr1.yaml --viz   # live

# The recordings: the dense map grows from SLAM's keyframes (ground truth is only the gray
# comparison path)
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml --rrd output/fr2_desk.rrd
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg3_walking_xyz configs/tum_fr3.yaml --no-ba --mask \
    --rrd output/fr3_walking.rrd
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml --rrd output/fr1_room.rrd \
    --out output/fr1_room_slam
# The room map (same command as the map image, plus --rrd)
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --poses output/trajectory_fr1_room.txt --robot-radius 0.14 --path 2.6 0.1 -0.2 2.6 \
    --out output/map_slam --rrd output/fr1_room_map.rrd

# Layouts merged into the files, then compacted
python scripts/make_blueprint.py           # writes output/blueprints/{slam,map}.rbl
mkdir -p output/publish
for pair in fr2_desk:slam fr3_walking:slam fr1_room:slam fr1_room_map:map; do
    rec=${pair%%:*}; bp=${pair##*:}
    rerun rrd merge output/$rec.rrd output/blueprints/$bp.rbl > output/publish/$rec.merged.rrd
    rerun rrd optimize output/publish/$rec.merged.rrd > output/publish/$rec.rrd
    rm output/publish/$rec.merged.rrd
done
rerun output/publish/fr2_desk.rrd
```

The browser links point to copies on GitHub Pages ([realtime-visual-slam-demo](https://github.com/Adiaharoni55/realtime-visual-slam-demo)): the web viewer can't load files from GitHub release downloads, which don't allow cross-site requests.

## Real-time performance

```bash
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml --realtime
python scripts/profile_table.py            # per-stage times, latency, gaps, queue fill, async BA delay
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg3_walking_xyz configs/tum_fr3.yaml --no-ba --mask --realtime
cmake --preset tsan && cmake --build --preset tsan
ctest --test-dir build/tsan -R "Queue|Pipeline|Async|ScopedTimer"   # the concurrency tests under ThreadSanitizer
```

## Linux vs. macOS

```bash
docker run --rm -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/output:/output" rtvm all   # Linux column
scripts/reproduce.sh all                                                                          # macOS column
```
