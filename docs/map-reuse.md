# Map-point reuse (tracking against the local map)

Flag: `VoParams::reuse_map_points` (stage A, on by default; the `--no-map-reuse` option used for these measurements is in tag `pre-cleanup`).
Stages B and C were measured worse and removed; their code (with `--map-reuse-stage A|B|C`) is
in the tag `exp/map-reuse-bc`.

## Decision rule (written before measuring)

Measured with `python scripts/map_reuse_runs.py <base|A|B|C> --timing` (in tag `pre-cleanup`): 5 runs
(`--start 0..4`) on fr1/xyz, fr1/desk, fr2/desk and fr1/room, with BA and with BA + loops.

Map reuse is kept only if all of these hold:

1. ATE (BA + loops) improves on at least 3 of the 4 sequences.
2. No sequence gets worse by more than its spread (std over the 5 runs).
3. fr2/desk with the pipeline and async BA (now `--realtime`) still has no frame over 33 ms.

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

5 runs each (`--start 0..4`); ms per
frame from one run alone with the default 4 Ceres threads. Mean ± std; "3+" is the share of
points seen by 3 or more keyframes.

Measured before the fr2 depth correction (fr2 then used depth = raw / 5000; see [failure analysis, section 13](failure-analysis.md#13-the-largest-remaining-error-depth-scale-not-the-back-end)). The comparison between stages holds; fr2/desk's absolute values are now lower.

| Sequence | Mode | Stage | ATE cm | rot ° | RPE cm | obs/pt | 3+ % | ms/frame |
|---|---|---|---|---|---|---|---|---|
| fr1/xyz | BA | off | 3.89 ± 0.03 | 5.69 ± 0.03 | 2.28 ± 0.01 | 1.34 | 7.3 | 24.5 |
| fr1/xyz | BA | A | 1.55 ± 0.03 | 2.32 ± 0.19 | 2.17 ± 0.03 | 2.46 | 25.7 | 37.1 |
| fr1/xyz | BA | B | 1.54 ± 0.12 | 1.74 ± 0.31 | 2.12 ± 0.12 | 2.58 | 26.6 | 42.5 |
| fr1/xyz | BA+loops | off | 1.38 ± 0.01 | 1.73 ± 0.09 | 2.11 ± 0.01 | 1.34 | 7.3 | 23.8 |
| fr1/xyz | BA+loops | A | 1.40 ± 0.02 | 1.86 ± 0.14 | 2.16 ± 0.04 | 2.46 | 25.7 | 37.4 |
| fr1/xyz | BA+loops | B | 1.45 ± 0.10 | 1.47 ± 0.21 | 2.20 ± 0.14 | 2.58 | 26.6 | 41.9 |
| fr1/xyz | BA+loops | C | 1.34 ± 0.04 | 1.50 ± 0.13 | 2.04 ± 0.05 | 3.56 | 21.6 | 42.3 |
| fr1/desk | BA | off | 5.28 ± 0.02 | 5.12 ± 0.03 | 3.43 ± 0.01 | 1.28 | 5.5 | 25.7 |
| fr1/desk | BA | A | 3.67 ± 0.09 | 3.13 ± 0.06 | 2.74 ± 0.02 | 1.83 | 20.4 | 42.7 |
| fr1/desk | BA | B | 5.14 ± 2.34 | 3.81 ± 0.70 | 3.04 ± 0.25 | 1.86 | 20.7 | 44.9 |
| fr1/desk | BA+loops | off | 3.63 ± 0.01 | 3.91 ± 0.04 | 3.37 ± 0.02 | 1.28 | 5.5 | 25.9 |
| fr1/desk | BA+loops | A | 2.97 ± 0.02 | 3.15 ± 0.05 | 2.94 ± 0.03 | 1.83 | 20.4 | 41.4 |
| fr1/desk | BA+loops | B | 2.73 ± 0.18 | 2.85 ± 0.41 | 3.12 ± 0.21 | 1.86 | 20.7 | 44.7 |
| fr1/desk | BA+loops | C | 2.31 ± 0.10 | 2.56 ± 0.07 | 2.89 ± 0.10 | 2.11 | 21.7 | 45.5 |
| fr2/desk | BA | off | 9.46 ± 0.00 | 2.34 ± 0.00 | 1.63 ± 0.00 | 1.49 | 10.5 | 19.8 |
| fr2/desk | BA | A | 8.58 ± 0.00 | 2.20 ± 0.00 | 1.54 ± 0.00 | 2.18 | 25.8 | 27.5 |
| fr2/desk | BA | B | 8.94 ± 0.24 | 2.31 ± 0.06 | 1.55 ± 0.02 | 2.22 | 26.5 | 30.8 |
| fr2/desk | BA+loops | off | 6.13 ± 0.03 | 1.98 ± 0.01 | 1.52 ± 0.00 | 1.49 | 10.5 | 19.7 |
| fr2/desk | BA+loops | A | 5.77 ± 0.03 | 1.90 ± 0.01 | 1.48 ± 0.00 | 2.18 | 25.8 | 27.3 |
| fr2/desk | BA+loops | B | 5.61 ± 0.16 | 1.89 ± 0.09 | 1.52 ± 0.03 | 2.22 | 26.5 | 30.5 |
| fr2/desk | BA+loops | C | 7.49 ± 0.11 | 1.49 ± 0.07 | 1.65 ± 0.04 | 2.26 | 25.9 | 30.5 |
| fr1/room | BA | off | 28.87 ± 0.02 | 9.62 ± 0.01 | 5.37 ± 0.03 | 1.27 | 5.2 | 22.1 |
| fr1/room | BA | A | 21.70 ± 0.03 | 10.22 ± 0.03 | 4.63 ± 0.00 | 1.83 | 20.1 | 40.6 |
| fr1/room | BA | B | 27.80 ± 1.22 | 11.77 ± 2.84 | 7.24 ± 4.12 | 1.85 | 20.7 | 43.5 |
| fr1/room | BA+loops | off | 9.34 ± 0.22 | 4.79 ± 0.10 | 5.09 ± 0.01 | 1.27 | 5.2 | 22.5 |
| fr1/room | BA+loops | A | 6.90 ± 0.02 | 2.60 ± 0.03 | 4.50 ± 0.01 | 1.83 | 20.1 | 40.7 |
| fr1/room | BA+loops | B | 9.49 ± 1.09 | 5.31 ± 2.14 | 6.13 ± 2.73 | 1.85 | 20.7 | 44.2 |
| fr1/room | BA+loops | C | 9.64 ± 2.33 | 5.25 ± 0.88 | 6.75 ± 0.63 | 1.99 | 21.1 | 44.1 |

(C only differs from B after loop closure, so C with BA alone equals B.)

Real time (`python scripts/bench_realtime.py 5 "pipeline + async BA"`, in tag `pre-cleanup`; fr2/desk, pipeline +
async BA): without reuse 0 of 2965 frames over 33 ms, worst gap 15 ms, ATE 6.12 cm; with stage A
0 of 2965, worst gap 16 ms, ATE 4.74 ± 0.15 cm, throughput 122 → 119 FPS.

fr3/structure_texture_far (repeating texture, 5 runs, `--start 0..4`): the same 6 loops with
the same errors with and without stage A, none wrong. Local BA 4.55 ± 0.39 → 1.13 ± 0.03 cm;
BA + loops 5.29 ± 0.06 → 6.10 ± 0.05 cm (the imprecise loop edges now pull a more precise
trajectory: failure analysis, section 12).

## Decision

Per stage, BA + loops ATE against "off":

- A: better on fr1/desk, fr2/desk and fr1/room (3 of 4); fr1/xyz is 0.02 cm worse, within its
  spread; no frame over 33 ms. **Kept.**
- B: better on 2 of 4 (fr1/desk, fr2/desk), and the spread grows up to 100x (fr1/desk BA only:
  ± 2.34 cm). **Off.**
- C: better on 2 of 4; fr2/desk 6.13 → 7.49 cm, far beyond its spread. **Off.**

Why B and C fail: `docs/failure-analysis.md`, section 12. The price of A is local BA time:
points have 1.8–2.5 observations instead of 1.3–1.5, so each window is bigger (fr2/desk: BA
4.6 → 11.5 ms per frame).
