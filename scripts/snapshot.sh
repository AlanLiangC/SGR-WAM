#!/usr/bin/env bash
# A single Isaac process stays alive for the entire experiment on each fixture.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
set -u
out=${1:?Usage: SIM_GPU=0 TRAIN_GPU=1 bash scripts/snapshot.sh runs/new-run [p92 p0 s0]}
shift
if (( !$# )); then set -- p92 p0 s0; fi
sim=${SIM_GPU:-0}
train=${TRAIN_GPU:-1}
mkdir -p "$out/log" "$out/models"
for tag in "$@"; do
    read -r task demo layout seed < <(python -c '
import json,sys
row, = [x for x in json.load(open("configs/fit_scenes.json")) if x["tag"]==sys.argv[1]]
print(row["task"],row["demo"],row["layout"],row["seed"])' "$tag")
    trace="$out/$tag/$task/expert.json"
    model="$out/models/$tag"
    if [[ -e "$out/$tag" || -e "$model" ]]; then
        echo "Use a new directory for $tag" >&2
        exit 1
    fi
    echo "Collecting $tag on GPU $sim"
    GPU="$sim" bash scripts/simulate.sh snapshot --task "$task" --seed "$seed" \
        --start "$layout" --demo "$demo" --models "$model" --out "$out/$tag" \
        >"$out/log/$tag.log" 2>&1 &
    worker=$!
    trap 'if kill -0 "$worker" 2>/dev/null; then kill "$worker"; fi' EXIT
    while [[ ! -s "$trace" ]]; do
        kill -0 "$worker" 2>/dev/null || { echo "Expert failed. See $out/log/$tag.log"; exit 1; }
        sleep 1
    done
    echo "Fitting only the newly collected $tag trace on GPU $train"
    CUDA_VISIBLE_DEVICES="$train" MASTER_PORT="${MASTER_PORT:-$((29671+train))}" \
        python -u -m sgr.fitcheck --task "$task" --demo "$demo" --trace "$trace" \
        --out "$model" --tail --no-dropout --steps 12000 >"$out/log/${tag}_train.log" 2>&1
    wait "$worker"
    trap - EXIT
    printf -v record "s%d_l%03d_snapshot_d0.json" "$seed" "$layout"
    test -s "$out/$tag/$task/$record" || { echo "Incomplete test. See $out/log/$tag.log"; exit 1; }
done
python -m sgr.snapshot_report --root "$out" --out "$out/report.json" --tags "$@"
