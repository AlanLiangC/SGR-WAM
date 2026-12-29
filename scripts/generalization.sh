#!/usr/bin/env bash
# Native, paired RoboTwin trials. Restart the relevant stage to resume missing episodes.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/robotwin_env.sh
set -u
stage="${1:-help}"
shift || true
export SGR_FEEDBACK_STUDY=generalization
export FEEDBACK_ROOT="${FEEDBACK_ROOT:-runs/generalization}"
cache="${FEEDBACK_CACHE:-cache/generalization}"
root="$FEEDBACK_ROOT"
export RT_TEST_GPUS="${FEEDBACK_GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
lanes="${FEEDBACK_LANES:-4}"
IFS=, read -ra devices <<< "$RT_TEST_GPUS"
case "$stage" in
    help) echo "FEEDBACK_GPUS=0,1 bash scripts/generalization.sh {prepare|audit|train|ablate|prior|dev|diagnostics|test|report|all}"; exit 0 ;;
esac
mkdir -p "$root/log" "$cache"
exec 9>"$root/pipeline.lock"
if [[ "$stage" == ablate && ( "${1:-}" == natural || "${1:-}" == vision ) ]]; then
    flock -s -n 9 || { echo "A generalization stage is writing to $root"; exit 1; }
    exec 8>"$root/ablate-$1.lock"
    flock -n 8 || { echo "The $1 ablation is already running"; exit 1; }
else
    flock -n 9 || { echo "Another generalization stage is active in $root"; exit 1; }
fi

report() {
    python -m sgr.feedback.report --root "$root" "$@"
}
field() {
    python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"
}
batch() {
    local count="$1"
    shift
    WORKERS_PER_GPU="$count" bash scripts/feedback_batch.sh "$@"
}
evaluate() {
    local tag="$1" split="$2" opts=()
    shift 2
    if [[ "$tag" != release ]]; then
        opts=(--model "$root/$(field "$root/registry/$tag.json" path)")
    fi
    local splits=("$split")
    if [[ "$split" == holdout ]]; then splits=(test clean); opts+=(--test-delay); fi
    SGR_T5_DEVICE=cpu batch 1 evaluate "$tag-$split" --tag "$tag" --split "${splits[@]}" \
        --branches "$@" --lanes "$lanes" --pooled "${opts[@]}"
}
prepare() {
    if [[ ! -f cache/feedback/replay.safetensors || ! -f runs/feedback/selected-v3.json ]]; then
        echo "See docs/feedback.md for the V3 replay bank and locked reference." >&2
        exit 1
    fi
    batch 3 scenes train --split train --count 152
    batch 3 scenes holdout --split dev clean test
    GPU="${devices[0]}" SGR_T5_DEVICE=cuda bash scripts/feedback_wam.sh foundation \
        --verify --root "$root" --split train dev clean test
    if [[ ! -f "$cache/language.safetensors" ]]; then
        GPU="${devices[0]}" bash scripts/feedback_wam.sh language --out "$cache/language.safetensors"
    fi
    batch 4 harvest early-close --early-close --crossed --count 152
    batch 4 harvest displaced --offset-grasp --crossed --count 76
    batch 4 harvest shallow --shallow --crossed --count 38
    if [[ ! -f "$cache/mixed.safetensors" ]]; then
        GPU="${devices[0]}" SGR_T5_DEVICE=cpu bash scripts/feedback_wam.sh mix --root "$root" --cache "$cache"
    fi
}
train() {
    [[ ! -f "$root/goal/completed.json" ]] || return 0
    GPU="${devices[0]}" bash scripts/feedback_train.sh --out "$root/goal" --choices \
        --data "$cache/mixed.safetensors" --language "$cache/language.safetensors" "$@" \
        2>&1 | tee "$root/log/train-goal.log"
}
ablate() {
    local tag="$1" data=mixed flags=()
    case "$tag" in
        vision) ;;
        natural)
            data=natural
            if [[ ! -e "$cache/natural.safetensors" ]]; then
                GPU="${devices[0]}" SGR_T5_DEVICE=cpu bash scripts/feedback_wam.sh mix \
                    --root "$root" --cache "$cache" --physical-only
            fi
            flags=(--no-auto --language "$cache/language.safetensors")
            ;;
        *) echo "Expected 'vision' or 'natural'" >&2; exit 2 ;;
    esac
    [[ ! -f "$root/$tag/completed.json" ]] || return 0
    GPU="${devices[0]}" bash scripts/feedback_train.sh --out "$root/$tag" --choices \
        --data "$cache/$data.safetensors" "${flags[@]}" \
        2>&1 | tee "$root/log/train-$tag.log"
}
priors() {
    python -m sgr.feedback.challenge priors --root "$root"
    for tag in release refresh cool short; do evaluate "$tag" dev normal; done
    report --lock prior
}
development() {
    python -m sgr.feedback.challenge candidates --root "$root"
    for tag in goal regulated steady; do evaluate "$tag" dev normal; done
    report --lock v5
}
holdout() {
    local tag prior
    prior="$(field "$root/selected-prior.json" tag)"
    local winner
    winner="$(field "$root/selected-v5.json" tag)"
    local tags=(release "$winner")
    if [[ "$winner" != steady ]]; then tags+=(steady); fi
    if [[ "$winner" != regulated ]]; then tags+=(regulated); fi
    if [[ "$prior" != release ]]; then tags+=("$prior"); fi
    evaluate original clean normal
    for tag in "${tags[@]}"; do
        evaluate "$tag" holdout normal
        report
    done
    report --final v5
}
case "$stage" in
    prepare) prepare ;;
    train) train "$@" ;;
    ablate) ablate "${1:-}" ;;
    diagnostics)
        python -m sgr.feedback.probe --root "$root" --cache "$cache"
        python -m sgr.feedback.challenge diagnostics --root "$root"
        for tag in natural vision; do evaluate "$tag" dev normal; done
        report ;;
    audit) python -m sgr.feedback.audit --root "$root" --cache "$cache" "$@" ;;
    prior) priors ;;
    dev) development ;;
    test) holdout ;;
    report) report "$@" ;;
    all) prepare; python -m sgr.feedback.audit --root "$root" --cache "$cache"; train "$@"; priors; development; holdout ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
