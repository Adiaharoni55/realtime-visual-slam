#!/usr/bin/env bash
# Reproduce the README's ATE tables: runs each configuration on a sequence, evaluates it with evo,
# and prints a table next to the README's numbers.
#
#   scripts/reproduce.sh fr2_desk          one sequence (fr1_xyz fr1_desk fr2_desk fr1_room fr3_walking)
#   scripts/reproduce.sh all               every sequence found in the data folder
#
# Natively (from the repo root, after a Release build) or in Docker, where the image sets the
# paths below and mounts /data, /models and /output.
# Writes output/reproduce/<sequence>_<config>.txt (trajectory) and .log, and output/reproduce.csv.
set -euo pipefail

BIN=${RTVM_BIN:-build/release}
CONFIGS=${RTVM_CONFIGS:-configs}
DATA=${RTVM_DATA:-data}
MODELS=${RTVM_MODELS:-models}
VOCAB="$MODELS/orb_vocab.bin"
MASK="$MODELS/deeplabv3_mobilenet.onnx"
OUT=output/reproduce

# sequence -> TUM folder, camera config, the README's ATE (cm) in the order the configurations
# run below. (A case, not an associative array: macOS still ships bash 3.2.)
ORDER="fr1_xyz fr1_desk fr2_desk fr1_room fr3_walking"
lookup() {   # lookup <sequence>: sets DIR, CAM, EXPECTED; fails for an unknown name
    case $1 in
        fr1_xyz)     DIR=rgbd_dataset_freiburg1_xyz;  CAM=tum_fr1; EXPECTED="5.0 1.6 1.3 1.4" ;;
        fr1_desk)    DIR=rgbd_dataset_freiburg1_desk; CAM=tum_fr1; EXPECTED="6.5 3.7 4.1 3.0" ;;
        fr2_desk)    DIR=rgbd_dataset_freiburg2_desk; CAM=tum_fr2; EXPECTED="7.1 4.5 3.2 1.9" ;;
        fr1_room)    DIR=rgbd_dataset_freiburg1_room; CAM=tum_fr1; EXPECTED="30.3 21.8 9.8 6.9" ;;
        # The dynamic-scenes table: mean of 5 runs (starting at frames 0-4); this run starts at frame 0.
        fr3_walking) DIR=rgbd_dataset_freiburg3_walking_xyz; CAM=tum_fr3; EXPECTED="18.37 20.55 12.15 13.47" ;;
        *) return 1 ;;
    esac
}

usage() {
    echo "usage: $0 <sequence>|all   (sequences: $ORDER)" >&2
    exit 2
}

[ $# -eq 1 ] || usage
if [ "$1" = all ]; then
    SEQS=""
    for s in $ORDER; do
        lookup "$s"
        if [ -d "$DATA/$DIR" ]; then SEQS="$SEQS $s"; else echo "skipping $s: $DATA/$DIR not found" >&2; fi
    done
    [ -n "$SEQS" ] || { echo "no sequences found in $DATA" >&2; exit 1; }
else
    lookup "$1" || usage
    [ -d "$DATA/$DIR" ] || { echo "$DATA/$DIR not found (in Docker, mount it: -v \"\$PWD/data:/data\")" >&2; exit 1; }
    SEQS=$1
fi
[ -f "$VOCAB" ] || { echo "$VOCAB not found (in Docker, mount it: -v \"\$PWD/models:/models\")" >&2; exit 1; }

mkdir -p "$OUT"
CSV=output/reproduce.csv
echo "sequence,config,ate_cm,readme_cm,seconds" > "$CSV"
ROWS=""

for s in $SEQS; do
    lookup "$s"
    seq_dir="$DATA/$DIR"
    cam="$CONFIGS/$CAM.yaml"
    if [ "$s" = fr3_walking ]; then
        names=("odometry" "odometry + mask" "loop closure" "loop closure + mask")
        flags=("--no-ba --no-loops" "--no-ba --no-loops --mask" "--no-ba" "--no-ba --mask")
    else
        names=("odometry" "+ local BA" "+ loop closure" "+ BA + loop closure")
        flags=("--no-ba --no-loops" "--no-loops" "--no-ba" "")
    fi
    read -r -a expected <<< "$EXPECTED"

    for i in "${!names[@]}"; do
        name=${names[$i]}
        file="$OUT/${s}_$(echo "$name" | tr -cs 'a-z' '_' | sed 's/^_//; s/_$//')"
        if [[ ${flags[$i]} == *--mask* && ! -f $MASK ]]; then
            echo "$s / $name: skipped, $MASK not found" >&2
            continue
        fi
        echo "$s / $name ..." >&2
        start=$SECONDS
        # shellcheck disable=SC2086  # the flags are meant to split into arguments
        "$BIN/rtvm_run_vo" "$seq_dir" "$cam" --models "$MODELS" ${flags[$i]} > "$file.log" 2>&1 \
            || { echo "failed, see $file.log" >&2; tail -5 "$file.log" >&2; exit 1; }
        secs=$((SECONDS - start))
        cp output/trajectory.txt "$file.txt"
        rmse=$(evo_ape tum "$seq_dir/groundtruth.txt" "$file.txt" --align 2>/dev/null | awk '$1 == "rmse" {print $2}')
        ate=$(awk -v m="$rmse" 'BEGIN {printf "%.2f", 100 * m}')
        diff=$(awk -v a="$ate" -v e="${expected[$i]}" 'BEGIN {printf "%+.2f", a - e}')
        echo "$s,$name,$ate,${expected[$i]},$secs" >> "$CSV"
        ROWS="$ROWS| $s | $name | $ate | ${expected[$i]} | $diff | ${secs} s |
"
    done
done

echo
echo "ATE (RMSE, cm), evo --align. README = the README's table (fr3_walking: mean of 5 runs)."
echo
echo "| Sequence | Configuration | ATE | README | Difference | Time |"
echo "|---|---|---:|---:|---:|---:|"
printf '%s' "$ROWS"
echo
echo "Trajectories and logs: $OUT/, table: $CSV"
