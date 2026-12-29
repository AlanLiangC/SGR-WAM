#!/usr/bin/env bash
# Reproduce a training-scene diagnostic. Each training job sees one demonstration.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
set -u
out=${1:?Usage: GPU=0 bash scripts/fitcheck.sh runs/new-check [p92|p0|s0|c82|audit]}
only=${2:-all}
original=${3:-runs/fit_check}
export GPU=${GPU:-0}
export MASTER_PORT=${MASTER_PORT:-$((29661+GPU))}
mkdir -p "$out"/{log,models}
train_one() {
    local model=$1
    shift
    echo "Training $model"
    CUDA_VISIBLE_DEVICES="$GPU" python -u -m sgr.fitcheck --task "$task" --demo "$demo" \
        --out "$out/models/$model" "$@" >"$out/log/$model.log" 2>&1
}
simulate_cases() {
    local name=$1
    shift
    echo "Testing $task demonstration $demo with $*"
    bash scripts/simulate.sh fitcheck --task "$task" --demo "$demo" --seed 0 \
        --start "$layout" --cases "$@" --models "${source_models:-$out/models}" --out "$out/$name" \
        >"$out/log/$name.log" 2>&1
    for variant in "$@"; do
        test -s "$out/$name/$task/${prefix}_${variant}_d0.json" || {
            echo "Missing $variant. See $out/log/$name.log" >&2
            exit 1
        }
    done
}
case "$only" in
    all) scenes=(p92 p0 s0 c82) ;;
    audit) scenes=(p92 p0 s0) ;;
    p92|p0|s0|c82) scenes=("$only") ;;
    *) echo "Unknown fixture $only" >&2; exit 2 ;;
esac
for scene in "${scenes[@]}"; do
    read -r task demo layout < <(python -c '
import json,sys
row, = [x for x in json.load(open("configs/fit_scenes.json")) if x["tag"]==sys.argv[1]]
print(row["task"],row["demo"],row["layout"])' "$scene")
    printf -v prefix "s0_l%03d" "$layout"
    case "$scene" in
        p*) model="press$demo" ;;
        s*) model="stack$demo" ;;
        c*) model="coin$demo" ;;
    esac
    if [[ $only == audit ]]; then
        reference="$original/models/$model"
        variants=(expert "recorded_$model")
        if [[ $scene != p0 ]]; then variants+=("recorded_${model}tail"); fi
        source_models="$original/models" simulate_cases "$scene" "${variants[@]}"
        train_one "$model" --audit "$reference"
        train_one "${model}long" --audit "$reference" --steps 12000 --tail --no-dropout
        simulate_cases "${scene}long" expert "recorded_${model}long" "${model}long"
        continue
    fi
    if [[ $scene == p* ]]; then
        simulate_cases "$scene" expert trained native
    else
        simulate_cases "$scene" expert trained
    fi
    train_one "$model"
    if [[ $scene == p0 ]]; then
        simulate_cases "${scene}fit" "$model"
        continue
    fi
    train_one "${model}tail" --tail
    simulate_cases "${scene}fit" "$model" "${model}tail"
    trace="$out/$scene/$task/${prefix}_expert_d0.json"
    if [[ $scene == c82 ]] || ! python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["success"])' "$trace"; then
        continue
    fi
    train_one "${model}sim" --tail --trace "$trace"
    train_one "${model}corr" --tail --trace "$trace" --reanchor 0.05 --steps 6000
    if [[ $scene == s0 ]]; then
        simulate_cases "${scene}same" delta "${model}sim" "${model}corr"
    else
        simulate_cases "${scene}same" "${model}sim"
        simulate_cases "${scene}ctrl" delta "${model}corr"
    fi
done
if [[ $only == all ]]; then
    CUDA_VISIBLE_DEVICES="$GPU" python -m sgr.fit_report --root "$out" --out "$out/report.json"
elif [[ $only == audit ]]; then
    CUDA_VISIBLE_DEVICES="$GPU" python -m sgr.fit_report --root "$original" \
        --audit-root "$out" --out "$out/report.json"
fi
