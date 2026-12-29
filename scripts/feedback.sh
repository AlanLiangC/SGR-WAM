#!/usr/bin/env bash
# Run from the SGR-WAM checkout. Stages can be invoked separately.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/robotwin_env.sh
set -u
stage="${1:-help}"
shift || true
root="${FEEDBACK_ROOT:-runs/feedback}"
cache="${FEEDBACK_CACHE:-cache/feedback}"
cards="${FEEDBACK_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
IFS=, read -ra devices <<< "$cards"
export FEEDBACK_ROOT="$root" RT_TEST_GPUS="$cards"
lanes="${FEEDBACK_LANES:-4}"
mkdir -p "$root/log" "$cache"
if [[ "$stage" == help ]]; then
    echo "FEEDBACK_GPUS=0,3,6 bash scripts/feedback.sh {prepare|controllers|dev|test-v3|rolling|resume|dev-v4|test-v4|report|all}"
    exit 0
fi
exec 9>"$root/pipeline.lock"
flock -n 9 || { echo "Another feedback stage is active in $root"; exit 1; }

field() {
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}

report() {
    python -m sgr.feedback.report --root "$root" "$@"
}

evaluate() {
    local tag=$1
    shift
    local opts=()
    if [[ "$tag" != release ]]; then
        opts=(--model "$root/$(field "$root/registry/$tag.json" path)")
    fi
    WORKERS_PER_GPU=1 SGR_T5_DEVICE=cpu bash scripts/feedback_batch.sh evaluate "$tag" \
        --tag "$tag" --lanes "$lanes" "${opts[@]}" "$@"
}

prepare() {
    if [[ ! -e cache/rt50/index.json ]]; then
        "$ROBOTWIN_DECODER" -u -m sgr.large.prepare --base cache/rt50
    fi
    WORKERS_PER_GPU=2 bash scripts/feedback_batch.sh scenes collect --split train dev test clean
    GPU="${devices[0]}" bash scripts/feedback_wam.sh foundation --verify --smoke --root "$root" --split train dev test clean
    WORKERS_PER_GPU=3 bash scripts/feedback_batch.sh harvest harvest
    evaluate release --split train --count 40
    WORKERS_PER_GPU=3 bash scripts/feedback_batch.sh harvest student-labels --count 40 --source release
    local jobs=() i=0 name
    for name in contact choice replay; do
        [[ -e "$cache/$name.json" && -e "$cache/$name.safetensors" ]] && continue
        local args=()
        if [[ "$name" == choice ]]; then args=(--choices); fi
        if [[ "$name" == replay ]]; then args=(--replay); fi
        CUDA_VISIBLE_DEVICES="${devices[i % ${#devices[@]}]}" python -u -m sgr.feedback.data --root "$root" \
            --out "$cache/$name.safetensors" "${args[@]}" >"$root/log/$name-data.log" 2>&1 &
        jobs+=("$!")
        i=$((i + 1))
    done
    wait_all "${jobs[@]}"
}

wait_all() {
    local fail=0 pid
    for pid in "$@"; do wait "$pid" || fail=1; done
    if (( fail )); then
        echo "Stage failed. Check $root/log."
        exit 1
    fi
}

controllers() {
    local tag dataset opts jobs=() count=0
    for tag in full choice student wrist; do
        [[ -f "$root/$tag/completed.json" ]] && continue
        opts=()
        case "$tag" in
            choice) dataset=choice; opts=(--choices) ;;
            student) dataset=replay ;;
            wrist) dataset=contact; opts=(--wrist-only) ;;
            full) dataset=contact ;;
        esac
        GPU="${devices[count]}" bash scripts/feedback_train.sh --out "$root/$tag" \
            --data "$cache/$dataset.safetensors" "${opts[@]}" > "$root/log/train-$tag.log" 2>&1 &
        jobs+=("$!")
        count=$((count+1))
        if (( count == ${#devices[@]} )); then
            wait_all "${jobs[@]}"
            count=0
            jobs=()
        fi
    done
    wait_all "${jobs[@]}"
    local base="full/$(field "$root/full/best.json" path)"
    if [[ ! -f "$root/variants/defer/policy.json" ]]; then
        python -m sgr.feedback.variant --model "$root/$base" --out "$root/variants/defer" --age 16
    fi
    local entries=(--register defer variants/defer)
    for tag in full choice student wrist; do
        entries+=(--register "$tag" "$tag/$(field "$root/$tag/best.json" path)")
    done
    report "${entries[@]}"
}

development() {
    local version=$1 tag
    shift
    evaluate release --split dev
    for tag in "$@"; do
        evaluate "$tag" --split dev
        report
    done
    report --lock "$version"
}

rolling() {
    local source path data
    source="$root/$(field "$root/selected-v3.json" path)"
    local flags=("$@")
    if [[ "$stage" == resume ]]; then flags+=(--resume); fi
    path="$(field "$source/policy.json" data)"
    for data in contact choice replay; do
        if [[ -e "$cache/$data.json" ]] && [[ "$(field "$cache/$data.json" sha256)" == "$path" ]]; then
            GPU="$cards" bash scripts/feedback_wam.sh rolling_train --data "$cache/$data.safetensors" \
                --model "$source" --out "$root/rolling" --root "$root" "${flags[@]}" \
                2>&1 | tee -a "$root/log/train-rolling.log"
            return
        fi
    done
    echo "Missing data from the selected V3 manifest" >&2
    exit 1
}

dev_rolling() {
    local path="rolling/$(field "$root/rolling/best.json" path)" sub
    for sub in 1 2 3; do
        if [[ ! -f "$root/variants/roll$sub/policy.json" ]]; then
            python -m sgr.feedback.variant --model "$root/$path" --out "$root/variants/roll$sub" --steps "$sub"
        fi
    done
    report --register roll1 variants/roll1 --register roll2 variants/roll2 --register roll3 variants/roll3
    development v4 roll2 roll3 roll1
}

holdout() {
    local version=$1
    local tag source
    tag="$(field "$root/selected-$version.json" tag)"
    local tags=(release "$tag")
    if [[ "$version" == v4 ]]; then
        source="$root/$(field "$root/selected-v4.json" path)"
        if [[ ! -f "$root/variants/ungated/policy.json" ]]; then
            python -m sgr.feedback.variant --model "$source" --out "$root/variants/ungated" --verification off
        fi
        report --register ungated variants/ungated
        tags+=(ungated)
    fi
    for tag in "${tags[@]}"; do
        evaluate "$tag" --split clean --branches normal
        evaluate "$tag" --split test --branches normal pulse delay
        report
    done
    report --final "$version"
}

case "$stage" in
    prepare) prepare ;;
    controllers) controllers ;;
    dev) development v3 full choice student wrist defer ;;
    test-v3) holdout v3 ;;
    rolling|resume) rolling "$@" ;;
    dev-v4) dev_rolling ;;
    test-v4) holdout v4 ;;
    report) report "$@" ;;
    all)
        prepare
        controllers
        development v3 full choice student wrist defer
        holdout v3
        [[ -e "$root/rolling/completed.json" ]] || rolling "$@"
        dev_rolling
        holdout v4
        report --final v3 v4 ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
