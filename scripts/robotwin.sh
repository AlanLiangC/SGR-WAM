#!/usr/bin/env bash
# Independent SGR-WAM on RoboTwin 2.0. Run each stage from the same experiment directory.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/robotwin_env.sh
set -u
stage=${1:-help}
if [[ $stage == help || $stage == --help ]]; then
    echo "Usage: bash scripts/robotwin.sh {all|data|fit|dense|train|test|observed|probe|contact|contact-test|confirm|report} RUN_DIR [TASK]"
    echo "Set RT_GPUS=0,1,2 for parallel simulation, RT_TRAIN_GPUS=0,1 for joint training."
    exit 0
fi
out=${2:?Provide a run directory}
base=${RT_DATA_CACHE:-cache/robotwin}
IFS=, read -ra gpus <<< "${RT_GPUS:-0,1,2}"
train_gpus=${RT_TRAIN_GPUS:-${gpus[0]}}
tasks=(grab_roller lift_pot press_stapler)
if [[ -n ${3:-} ]]; then
    [[ $stage == fit || $stage == test ]] || { echo "Single task is supported by fit and test"; exit 1; }
    tasks=("$3")
fi
mkdir -p "$out/log"
sim() {
    GPU="$1" bash scripts/robotwin_sim.sh --task "$2" --out "$out/scenes" "${@:4}" >"$out/log/$3.log" 2>&1
}
await_expert() {
    local child=$1 folder=$2
    until compgen -G "$folder/*/expert.json" >/dev/null; do
        kill -0 "$child" 2>/dev/null || { echo "Expert collection failed in $folder. See $out/log"; return 1; }
        sleep 1
    done
}
await_all() {
    local pid status=0
    for pid in "$@"; do wait "$pid" || status=1; done
    ((status==0))
}
prepare_data() {
    "$ROBOTWIN_DECODER" -u -m sgr.robotwin.dataset --out "$base" --workers "${RT_WORKERS:-32}"
}
fit_group() (
    local groups=("$@") sims=() fits=() i task folder seed gpu dir
    trap 'for pid in "${sims[@]}" "${fits[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
    for i in "${!groups[@]}"; do
        task=${groups[i]}
        gpu=${gpus[i]}
        [[ ! -e "$out/scenes/train/$task" && ! -e "$out/fit/$task" ]] || { echo "Use a new fit output for $task"; exit 1; }
        GPU="$gpu" bash scripts/robotwin_sim.sh --task "$task" --out "$out/scenes" --fit \
            --models "$out/fit/$task" >"$out/log/$task.log" 2>&1 &
        sims+=("$!")
    done
    for i in "${!groups[@]}"; do
        await_expert "${sims[i]}" "$out/scenes/train/${groups[i]}"
    done
    local index="$out/fit_index_${groups[0]}"
    CUDA_VISIBLE_DEVICES="${gpus[0]}" python -u -m sgr.robotwin.index --base "$index" --data "$base" --scenes "$out/scenes"
    for i in "${!groups[@]}"; do
        gpu=${gpus[i]}
        task=${groups[i]}
        folder=("$out/scenes/train/$task/"*/expert.json)
        dir=$(dirname "${folder[0]}")
        seed=$(basename "$dir")
        CUDA_VISIBLE_DEVICES="$gpu" MASTER_PORT=$((29720+gpu)) python -u -m sgr.fitcheck \
            --base "$index" --task "$task" --demo "$seed" --tail --no-dropout \
            --out "$out/fit/$task" --steps 12000 >"$out/log/fit_$task.log" 2>&1 &
        fits+=("$!")
    done
    await_all "${fits[@]}"
    await_all "${sims[@]}"
    trap - EXIT
)
fit_scenes() {
    for ((first=0; first<${#tasks[@]}; first+=${#gpus[@]})); do
        fit_group "${tasks[@]:first:${#gpus[@]}}"
    done
}
measure_task() {
    local gpu=$1 task=$2
    for fold in train val; do
        seeds=(100 120 140)
        if [[ $fold == val ]]; then seeds=(500); fi
        GPU="$gpu" bash scripts/robotwin_sim.sh --out "$out/dense" --task "$task" --seeds "${seeds[@]}" \
            --split "$fold" --resets >"$out/log/dense_${task}_$fold.log" 2>&1
    done
    if [[ $task == lift_pot ]]; then
        GPU="$gpu" bash scripts/robotwin_sim.sh --out "$out/dense" --task "$task" --seeds 520 \
            --split val --open-wide --resets >"$out/log/dense_wide.log" 2>&1
    fi
}
evaluate_task() {
    local gpu=$1 task=$2
    sim "$gpu" "$task" "train_$task" --models "$out/joint" --revisit
    sim "$gpu" "$task" "test_$task" --models "$out/joint" --split test --attempts 80 --seeds 870000 870100 870200
}
paired_task() {
    sim "$1" "$2" "paired_$2" --models "$out/observed" --revisit --paired
}
confirm_task() {
    local task=${2%/*} seed=${2#*/}
    GPU="$1" bash scripts/robotwin_sim.sh --out "$out/confirm" --task "$task" --models "$out/contact" \
        --split test --attempts 80 --seeds "$seed" >"$out/log/confirm_${task}_$seed.log" 2>&1
}
collect_contact() {
    local folder task seed
    folder=$(dirname "$2")
    seed=$(basename "$folder")
    task=$(basename "$(dirname "$folder")")
    CUDA_VISIBLE_DEVICES="$1" PYTHONPATH="$PWD" PYOPENGL_PLATFORM=egl SGR_ROOT="$PWD" \
        "$ROBOTWIN_PYTHON" -u -m sgr.robotwin.contact "$folder" >"$out/log/contact_${task}_$seed.log" 2>&1
}
contact_test() {
    local gpu=$1 folder seed flags=() mode=open
    if [[ $2 != */probe.json ]]; then
        sim "$gpu" "$2" "contact_test_$2" --models "$out/contact" --revisit --paired
        return
    fi
    folder=$(dirname "$2")
    if [[ $folder == */matched ]]; then
        flags=(--matched)
        mode=matched
        folder=$(dirname "$folder")
    fi
    seed=$(basename "$folder")
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$PWD" PYOPENGL_PLATFORM=egl SGR_ROOT="$PWD" \
        "$ROBOTWIN_PYTHON" -u -m sgr.robotwin.probe --task grab_roller --root "$out" --seed "$seed" \
        --contact "${flags[@]}" >"$out/log/contact_${mode}_$seed.log" 2>&1
}
probe_task() {
    local gpu=$1 folder seed mode flags
    folder=$(dirname "$2")
    seed=$(basename "$folder")
    for mode in open matched; do
        flags=()
        if [[ $mode == matched ]]; then
            [[ ! -e "$folder/matched/probe.json" ]] || continue
            flags=(--matched)
        else
            [[ ! -e "$folder/probe.json" ]] || continue
        fi
        CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$PWD" PYOPENGL_PLATFORM=egl SGR_ROOT="$PWD" \
            "$ROBOTWIN_PYTHON" -u -m sgr.robotwin.probe --task grab_roller --root "$out" --seed "$seed" \
            "${flags[@]}" >"$out/log/${mode}_$seed.log" 2>&1
    done
}
parallel_tasks() {
    local op=$1 i pid pids=()
    shift
    local group=("$@")
    for i in "${!group[@]}"; do
        if (( i>0 && i%${#gpus[@]}==0 )); then await_all "${pids[@]}"; pids=(); fi
        "$op" "${gpus[i%${#gpus[@]}]}" "${group[i]}" &
        pids+=("$!")
    done
    await_all "${pids[@]}"
}
joint() {
    local variant=$1
    shift
    CUDA_VISIBLE_DEVICES="$train_gpus" bash scripts/train.sh --steps 6500 --interval 500 --batch 128 \
        --base "$out/joint_index" --resets "$out/dense" --out "$out/$variant" "$@" >"$out/log/$variant.log" 2>&1
}
run_stage() {
    echo "RoboTwin $1 -> $out"
    case "$1" in
        data) prepare_data ;;
        fit) fit_scenes ;;
        dense) parallel_tasks measure_task grab_roller lift_pot ;;
        train)
            CUDA_VISIBLE_DEVICES="${gpus[0]}" python -m sgr.robotwin.index --base "$out/joint_index" \
                --data "$base" --scenes "$out/scenes" --dense "$out/dense"
            joint joint ;;
        test) parallel_tasks evaluate_task "${tasks[@]}" ;;
        observed) joint observed --known-effects-only
            parallel_tasks paired_task "${tasks[@]}" ;;
        probe)
            files=("$out"/scenes/test/grab_roller/*/expert.json)
            [[ ${#files[@]} == 3 ]] || { echo "Run test and observed before probe"; exit 1; }
            parallel_tasks probe_task "${files[@]}" ;;
        contact)
            parallel_tasks collect_contact "$out"/dense/train/*/*/reset.json
            joint contact --known-effects-only --paired-contact ;;
        contact-test)
            parallel_tasks contact_test "${tasks[@]}" "$out"/scenes/test/grab_roller/*/matched/probe.json \
                "$out"/scenes/test/grab_roller/*/probe.json ;;
        confirm)
            files=()
            for seed in 960000 960100 960200; do
                for task in "${tasks[@]}"; do files+=("$task/$seed"); done
            done
            parallel_tasks confirm_task "${files[@]}" ;;
        report) python -m sgr.robotwin.report --root "$out" --out "$out/report.json" ;;
        *) echo "Unknown stage $1"; exit 2 ;;
    esac
}
if [[ $stage == all ]]; then
    for name in data fit dense train test observed probe contact contact-test confirm report; do run_stage "$name"; done
else
    run_stage "$stage"
fi
