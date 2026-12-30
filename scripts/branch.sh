#!/usr/bin/env bash
# Reproduce the 129xxxx action-ranking controls with the locked project archives.
set -eo pipefail
cd "$(dirname "$0")/.."
root=runs/branch
devices="${RT_TEST_GPUS:-0,1,2,3,4,5,6,7}"
export FEEDBACK_ROOT="$root" RT_TEST_GPUS="$devices" WORKERS_PER_GPU=1 SGR_T5_DEVICE=cpu
first="${devices%%,*}"
mkdir -p "$root/log"
batch() { bash scripts/feedback_batch.sh "$@"; }
binding() {
    source scripts/env.sh
    source scripts/robotwin_env.sh
    CUDA_VISIBLE_DEVICES="$first" python -m "sgr.binding.$1" --root "$root" "${@:2}"
}
case "${1:-help}" in
    scenes)
        WORKERS_PER_GPU=2 batch branch scenes --scenes
        GPU="$first" SGR_T5_DEVICE=cuda bash scripts/feedback_wam.sh foundation --root "$root" --verify --split branch
        ;;
    intent) GPU="$first" bash scripts/feedback_wam.sh intent --root "$root" ;;
    fit)
        binding decisions --subset previous
        batch branch fit --lanes "${LANES:-4}" --split develop --tags pool
        binding decisions --subset development
        binding decisions --subset train
        ;;
    recover)
        GPU="$first" bash scripts/feedback_sim.sh support --root "$root"
        batch branch acquire --lanes "${LANES:-4}" --split acquire --tags rewind cue bridge
        ;;
    rollout)
        batch branch paired --lanes "${LANES:-4}" --tags rank other
        GPU="$first" bash scripts/feedback_sim.sh branch --root "$root" --plan
        batch branch guard --lanes "${LANES:-3}" --tags guard
        ;;
    probes)
        batch terminal terminal
        batch contact_probe contact --quick
        ;;
    report) binding branch_report ;;
    *) echo "bash scripts/branch.sh scenes | intent | fit | recover | rollout | report | probes" ;;
esac
