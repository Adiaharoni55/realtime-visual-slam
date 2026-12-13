# Map-point reuse (tracking against the local map)

Flag: `VoParams::reuse_map_points` (off by default), `rtvm_run_vo --map-reuse`
(`--map-reuse-stage A|B|C` for the earlier stages).

## Decision rule (written before measuring)

Measured with `python scripts/map_reuse_runs.py <base|A|B|C> --timing`: 5 runs
(`--start 0..4`) on fr1/xyz, fr1/desk, fr2/desk and fr1/room, with BA and with BA + loops.

Map reuse is kept only if all of these hold:

1. ATE (BA + loops) improves on at least 3 of the 4 sequences.
2. No sequence gets worse by more than its spread (std over the 5 runs).
3. fr2/desk with `--pipeline --backend async` still has no frame over 33 ms.

If they hold: merge with the flag off, then a one-line commit that turns it on, a README
section, a dense-cloud re-check against GT, and tag v1.1. Otherwise the flag stays off and
the result goes into `docs/failure-analysis.md`.

## Stages

- A: at each new keyframe, project the local map (covisible + recent keyframes) and add
  observations to existing points instead of creating new ones.
- B: also refine every accepted frame's pose on the local map (PnP RANSAC from the
  frame-to-keyframe pose).
- C: also fuse duplicate points around each loop closure, then one full BA (keyframes 0 and 1
  fixed).

## Results

(filled in after measuring)
