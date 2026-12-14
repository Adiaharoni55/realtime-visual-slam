# Reproducing every result

The commands behind each table and image in the [README](../README.md), from the repo root after a Release build (`cmake --preset release && cmake --build --preset release`) and with the TUM sequences in `data/` (see [Quick start](../README.md#quick-start)). For the ATE tables alone, Docker is simpler: see [Quick start](../README.md#quick-start).

`--start <frame>` skips the first frames (used for the repeated runs).

## Tracking and loop closure

```bash
./build/release/rtvm_train_vocab models/orb_vocab.bin data/rgbd_dataset_freiburg1_xyz data/rgbd_dataset_freiburg1_desk data/rgbd_dataset_freiburg1_room
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml --ba --vocab models/orb_vocab.bin
evo_ape tum data/rgbd_dataset_freiburg2_desk/groundtruth.txt output/trajectory.txt --align
scripts/reproduce.sh all      # the whole ATE table, next to the README's numbers
```

## Dynamic scenes

```bash
# Export the segmentation model, run with masking, and the 5-run table
pip install torch torchvision onnx onnxruntime pillow
python scripts/export_segmentation.py      # writes models/deeplabv3_mobilenet.onnx
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg3_walking_xyz configs/tum_fr3.yaml --vocab models/orb_vocab.bin --mask models/deeplabv3_mobilenet.onnx
python scripts/noise_runs.py               # all configurations, ~30 min; writes output/noise_runs.csv
python scripts/check_loops.py data/rgbd_dataset_freiburg3_walking_xyz   # last run's loops vs. ground truth
```

## Map-point reuse

```bash
python scripts/map_reuse_runs.py base --timing   # --no-map-reuse: 4 sequences x {BA, BA + loops} x 5 starts
python scripts/map_reuse_runs.py A --timing      # --map-reuse (the default)
python scripts/map_reuse_runs.py --table         # mean ± std side by side (docs/map-reuse.md)
```

## Occupancy map

```bash
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml --ba --vocab models/orb_vocab.bin
evo_traj tum output/trajectory.txt --ref data/rgbd_dataset_freiburg1_room/groundtruth.txt --align --save_as_tum
mv trajectory.tum output/trajectory_aligned.tum   # SLAM poses in the ground-truth frame
rm groundtruth.tum                                # evo also saves the reference
# Map from motion-capture poses vs. SLAM poses: IoU, walls, labels, heights (output/map_*.png)
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --segment models/deeplabv3_mobilenet.onnx --compare-poses output/trajectory_aligned.tum \
    --grid output/map.png --out output/room_cloud.ply
# The README's map image, from SLAM's own poses (the raw trajectory, not the aligned one):
# labels, walls and an A* path for a 0.14 m robot; --straighten turns it so the walls run
# along x and y. Start and goal are floor coordinates on this map.
cp output/trajectory.txt output/trajectory_fr1_room.txt
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --poses output/trajectory_fr1_room.txt --segment models/deeplabv3_mobilenet.onnx \
    --grid output/map_slam.png --straighten --robot-radius 0.14 --path 2.6 0.1 -0.2 2.6 \
    --grid-scale 5 --out output/room_cloud_slam.ply
cp output/map_slam_path.png docs/images/fr1_room_map.png
```

### Gravity (failure analysis, section 15)

```bash
python3 scripts/check_gravity.py            # which sequences have accelerometer data
python3 scripts/calibrate_gravity.py        # R_cam_acc (in configs/tum_fr1.yaml) and its error
mkdir -p output/gravity/gravity output/gravity/level
# The comparison above, with up from the accelerometer, then also levelling the SLAM map:
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --segment models/deeplabv3_mobilenet.onnx --compare-poses output/trajectory_aligned.tum \
    --grid output/gravity/gravity/map.png --out output/gravity/gravity/room_cloud.ply --floor --gravity \
    > output/gravity/gravity/log.txt
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --segment models/deeplabv3_mobilenet.onnx --compare-poses output/trajectory_aligned.tum \
    --grid output/gravity/level/map.png --out output/gravity/level/room_cloud.ply --floor --gravity --level \
    > output/gravity/level/log.txt
python3 scripts/gravity_metrics.py output/gravity/gravity output/gravity/level
# The floor on a desk sequence: not found without --gravity
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_desk configs/tum_fr1.yaml --floor --gravity
# The 200-seed floor test
./build/release/tests/rtvm_tests --gtest_also_run_disabled_tests --gtest_filter='*NoisyFloorSeedSweep'
```

## Rerun recordings

Configure with `-DRTVM_WITH_RERUN=ON`; viewer: `pip install rerun-sdk==0.44.0` (the same version as the C++ SDK).

```bash
cmake --preset release -DRTVM_WITH_RERUN=ON && cmake --build --preset release
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg1_xyz configs/tum_fr1.yaml --vocab models/orb_vocab.bin --viz   # live

# The recordings: the dense map grows from SLAM's keyframes (ground truth is only the gray
# comparison path)
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml --ba \
    --vocab models/orb_vocab.bin --viz-light --rrd output/fr2_desk.rrd
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg3_walking_xyz configs/tum_fr3.yaml \
    --vocab models/orb_vocab.bin --mask models/deeplabv3_mobilenet.onnx --viz-light --rrd output/fr3_walking.rrd
# The room map (same command as the map image, plus --rrd)
./build/release/rtvm_export_cloud data/rgbd_dataset_freiburg1_room configs/tum_fr1.yaml \
    --poses output/trajectory_fr1_room.txt --segment models/deeplabv3_mobilenet.onnx \
    --grid output/map_slam.png --straighten --robot-radius 0.14 --path 2.6 0.1 -0.2 2.6 \
    --grid-scale 5 --out output/room_cloud_slam.ply --rrd output/fr1_room_map.rrd

# Layouts merged into the files, then compacted
python scripts/make_blueprint.py           # writes output/blueprints/{slam,map}.rbl
mkdir -p output/publish
for pair in fr2_desk:slam fr3_walking:slam fr1_room_map:map; do
    rec=${pair%%:*}; bp=${pair##*:}
    rerun rrd merge output/$rec.rrd output/blueprints/$bp.rbl > output/publish/$rec.merged.rrd
    rerun rrd optimize output/publish/$rec.merged.rrd > output/publish/$rec.rrd
    rm output/publish/$rec.merged.rrd
done
rerun output/publish/fr2_desk.rrd
```

The browser links point to copies on GitHub Pages ([realtime-visual-slam-demo](https://github.com/Adiaharoni55/realtime-visual-slam-demo)): the web viewer can't load files from GitHub release downloads, which don't allow cross-site requests.

## Real-time performance

On AC power (the benchmark script refuses to run on battery):

```bash
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg2_desk configs/tum_fr2.yaml --ba --vocab models/orb_vocab.bin \
    --pipeline --backend async
python scripts/profile_table.py            # per-stage times, latency, gaps, queue fill, async BA delay
./build/release/rtvm_run_vo data/rgbd_dataset_freiburg3_walking_xyz configs/tum_fr3.yaml --vocab models/orb_vocab.bin \
    --mask models/deeplabv3_mobilenet.onnx --realtime
python scripts/bench_realtime.py 5         # the README's table, ~25 min; writes output/bench_realtime.csv
cmake --preset tsan && cmake --build --preset tsan
ctest --test-dir build/tsan -R "Queue|Pipeline|Async|ScopedTimer"   # the concurrency tests under ThreadSanitizer
```

## Linux vs. macOS

```bash
docker run --rm -v "$PWD/data:/data" -v "$PWD/models:/models" -v "$PWD/output:/output" rtvm all   # Linux column
scripts/reproduce.sh all                                                                          # macOS column
```
