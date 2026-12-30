#!/usr/bin/env bash
# First 48 commands from an independent decoder, then a shared FastWAM continuation.
set -eo pipefail
cd "$(dirname "$0")/.."
root="${GENERATION_ROOT:-runs/generation}"
devices="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra ids <<< "$devices"
export FEEDBACK_ROOT="$root" RT_TEST_GPUS="$devices"

case "${1:-help}" in
    scenes)
        WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}" bash scripts/feedback_batch.sh generation scenes
        ;;
    text)
        GPU="${ids[0]}" SGR_T5_DEVICE=cuda bash scripts/feedback_wam.sh foundation \
            --verify --root "$root" --split generation
        ;;
    train)
        source scripts/env.sh
        source scripts/robotwin_env.sh
        CUDA_VISIBLE_DEVICES="$devices" torchrun --standalone --nproc_per_node="${#ids[@]}" \
            --module sgr.binding.train --root "$root" --selection nearest \
            --variants direct match command coupled --epochs 16 --local-load
        ;;
    generate)
        source scripts/env.sh
        source scripts/robotwin_env.sh
        CUDA_VISIBLE_DEVICES="${ids[0]}" python -m sgr.binding.generate --root "$root"
        ;;
    rollout)
        WORKERS_PER_GPU=1 SGR_T5_DEVICE=cpu bash scripts/feedback_batch.sh generation rollout \
            --test --lanes "${LANES:-4}"
        ;;
    replan|validate-refresh|report-refresh|capture-refresh)
        export FEEDBACK_ROOT="${REPLAN_ROOT:-runs/replan}"
        if [[ "$1" == capture-refresh ]]; then
            WORKERS_PER_GPU=1 bash scripts/feedback_batch.sh replan frames --source "$root"
        elif [[ "$1" == replan ]]; then
            WORKERS_PER_GPU=1 SGR_T5_DEVICE=cpu bash scripts/feedback_batch.sh generation replan \
                --test --lanes "${LANES:-4}" --replan-source "$root"
        else
            if [[ "$1" == report-refresh ]]; then
                CUDA_VISIBLE_DEVICES="${ids[0]}" OMP_NUM_THREADS=1 \
                    "${SGR_VENDOR:-$PWD/../NomosWAM}/.venv/bin/python" -m sgr.binding.replan \
                    --replay --root "$FEEDBACK_ROOT" --source "$root"
            fi
            source scripts/env.sh
            source scripts/robotwin_env.sh
            opts=()
            if [[ "$1" == validate-refresh ]]; then opts+=(--validate); fi
            CUDA_VISIBLE_DEVICES="${ids[0]}" python -m sgr.binding.replan \
                --root "$FEEDBACK_ROOT" --source "$root" "${opts[@]}"
        fi
        ;;
    report|geometry)
        source scripts/env.sh
        source scripts/robotwin_env.sh
        opts=()
        if [[ "$1" == geometry ]]; then opts+=(--prefix-only); fi
        CUDA_VISIBLE_DEVICES="${ids[0]}" python -m sgr.binding.outcomes --root "$root" "${opts[@]}"
        ;;
    *) echo "bash scripts/generation.sh scenes | text | train | generate | rollout | geometry | report | validate-refresh | replan | capture-refresh | report-refresh" ;;
esac
