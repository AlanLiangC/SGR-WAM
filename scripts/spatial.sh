#!/usr/bin/env bash
# Direct initialization for regular execution. Snapshot experiments are diagnostics.
set -eo pipefail
cd "$(dirname "$0")/.."
devices="${RT_TEST_GPUS:-0,1,2,3,4,5,6,7}"
first="${devices%%,*}"
export RT_TEST_GPUS="$devices" FEEDBACK_ROOT=runs/field WORKERS_PER_GPU=1 SGR_T5_DEVICE=cpu
batch() { bash scripts/feedback_batch.sh "$@"; }
binding() {
    source scripts/env.sh
    source scripts/robotwin_env.sh
    CUDA_VISIBLE_DEVICES="$first" python -m "sgr.binding.$1" "${@:2}"
}
case "${1:-help}" in
    targets) binding targets ;;
    train)
        source scripts/env.sh
        source scripts/robotwin_env.sh
        train="${RT_TRAIN_GPUS:-0,1,2,3}"
        IFS=, read -ra ids <<< "$train"
        CUDA_VISIBLE_DEVICES="$train" torchrun --standalone --nproc_per_node="${#ids[@]}" \
            --module sgr.binding.spatial --epochs 20 --batch 512 --seeds 17 71
        ;;
    decode) binding spatial_decode ;;
    rollout) FEEDBACK_ROOT=runs/spatial batch generation rollout --test --lanes "${LANES:-5}" --scenes-source runs/generation ;;
    report) binding spatial_report ;;
    scenes)
        WORKERS_PER_GPU=2 batch branch scenes --scenes --first 1300000
        GPU="$first" SGR_T5_DEVICE=cuda bash scripts/feedback_wam.sh foundation --root "$FEEDBACK_ROOT" --verify --split branch
        ;;
    anchor)
        GPU="$first" bash scripts/feedback_wam.sh anchor --dev
        GPU="$first" bash scripts/feedback_wam.sh anchor
        ;;
    develop)
        GPU="$first" bash scripts/feedback_sim.sh field --root "$FEEDBACK_ROOT" --stage plan
        batch field develop --stage develop --lanes "${LANES:-3}"
        batch drift drift
        batch drift fresh --fresh
        batch intercept moving
        ;;
    lock) binding confirm ;;
    release) batch field baseline --stage release --lanes "${LANES:-4}" ;;
    confirm) batch field confirm --stage confirm --lanes "${LANES:-5}" ;;
    audit) binding field_report ;;
    scan)
        batch intercept scan --screen development
        batch intercept scan_test --screen confirm
        ;;
    follow)
        batch pursuit pursuit_dev --development --lanes "${LANES:-3}"
        batch pursuit pursuit_test --lanes "${LANES:-3}"
        ;;
    servo)
        GPU="$first" bash scripts/feedback_wam.sh calibrate
        batch articulation servo
        ;;
    center)
        export FEEDBACK_ROOT=runs/centering
        GPU="$first" bash scripts/feedback_sim.sh centering --root "$FEEDBACK_ROOT" --fit
        batch centering center --lanes "${LANES:-4}"
        binding centering_report --lock
        binding centering_report
        ;;
    collect)
        export FEEDBACK_ROOT=runs/pursuit
        WORKERS_PER_GPU=2 batch branch scenes --scenes --first 1310000 --rounds 12
        GPU="$first" SGR_T5_DEVICE=cuda bash scripts/feedback_wam.sh foundation --root "$FEEDBACK_ROOT" --verify --split branch
        ;;
    snapshot)
        export FEEDBACK_ROOT=runs/pursuit
        GPU="$first" bash scripts/feedback_sim.sh reliability
        batch tracking tracking --lanes "${LANES:-4}" --repeat 1
        ;;
    retention)
        batch retention retention --field
        FEEDBACK_ROOT=runs/pursuit batch retention retention
        ;;
    publish) binding pursuit_report ;;
    native) FEEDBACK_ROOT=runs/native batch native clean --lanes "${LANES:-3}" ;;
    results)
        binding native_report
        cp runs/native/report.json results/native.json
        cp runs/native/episodes.csv results/native.csv
        ;;
    pilot) FEEDBACK_ROOT=runs/completion batch completion_probe pilot ;;
    freeze) GPU="$first" bash scripts/feedback_sim.sh deployment ;;
    complete)
        GPU="$first" bash scripts/feedback_sim.sh finish --prepare
        FEEDBACK_ROOT=runs/completion batch finish complete --lanes "${LANES:-3}"
        ;;
    finish)
        binding finish_report
        cp runs/completion/report.json results/completion.json
        cp runs/completion/episodes.csv results/completion.csv
        ;;
    web) GPU="$first" bash scripts/feedback_sim.sh webcheck "${@:2}" ;;
    *) echo "Direct setup: bash scripts/spatial.sh native | results | pilot | freeze | complete | finish | web"
       echo "Training and snapshot diagnostics: targets | train | decode | rollout | report | scenes | anchor | develop | lock | release | confirm | audit | scan | follow | servo | center | collect | snapshot | retention | publish" ;;
esac
