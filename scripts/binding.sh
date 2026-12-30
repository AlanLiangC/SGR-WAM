#!/usr/bin/env bash
# All paths are checkout-relative. Use an empty BINDING_ROOT to repeat the two training runs.
set -eo pipefail
cd "$(dirname "$0")/.."
root="${BINDING_ROOT:-runs/binding}"
source_root="${SOURCE_ROOT:-runs/generalization}"
devices="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra ids <<< "$devices"

train() {
    source scripts/env.sh
    source scripts/robotwin_env.sh
    CUDA_VISIBLE_DEVICES="$devices" torchrun --standalone --nproc_per_node="${#ids[@]}" \
        --module sgr.binding.train "$@"
}
case "${1:-help}" in
    replay|dev)
        extra=()
        tag=cross
        if [[ "$1" == dev ]]; then tag=dev; extra+=(--dev); fi
        RT_TEST_GPUS="$devices" FEEDBACK_ROOT="$root" WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}" \
            bash scripts/feedback_batch.sh cross "$tag" --source "$source_root" "${extra[@]}"
        ;;
    mse) train --root "$root" ;;
    retrieval)
        train --root "$root/retrieval" --selection retrieval --variants direct mixed match joint --epochs 16
        ;;
    score|report)
        source scripts/env.sh
        source scripts/robotwin_env.sh
        if [[ "$1" == score ]]; then
            CUDA_VISIBLE_DEVICES="${ids[0]}" python -m sgr.binding.evaluate --root "$root" --source "$source_root"
        else
            python -m sgr.binding.report --root "$root" --source "$source_root"
        fi
        ;;
    *) echo "bash scripts/binding.sh replay | dev | mse | retrieval | score | report" ;;
esac
