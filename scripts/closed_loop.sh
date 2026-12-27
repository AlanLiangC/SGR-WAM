#!/usr/bin/env bash
# Recreate joint training and the independent evaluations. No changes to serving weights.
set -eo pipefail
cd "$(dirname "$0")/.."
case "${1:-fit}" in
    fit|all|test) mode=${1:-fit} ;;
    *) echo "Usage: bash scripts/closed_loop.sh [fit|all|test]" >&2; exit 2 ;;
esac
source scripts/env.sh
set -u
name=${SGR_RUN:-joint-$(date -u +%Y%m%d-%H%M%S)-$$}
[[ $name =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
run="runs/$name"
mkdir -p runs
mkdir "$run"
mkdir "$run/log"
exec > >(tee "$run/log/pipeline.log") 2>&1
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
for card in "${cards[@]}"; do
    [[ $card =~ ^[0-9]+$ ]] || { echo "Use comma-separated physical GPU indices"; exit 2; }
done
(( ${#cards[@]} > 0 )) || exit 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=cache/loop-dense
bc=checkpoints/bc-five
data=${SGR_DATASET:-cache/loop-joint}
model=${SGR_MODEL:-checkpoints/general}
tasks=(deposit_coin press_by_number stack_blocks insert_tubes push_T)
grasps=(deposit_coin stack_blocks insert_tubes)
pipeline_run() {
    printf ' %q' "$@"; echo
    "$@"
}
wam_stage() {
    pipeline_run bash scripts/wam.sh "$@"
}
# One Isaac process per physical card. Fail on any missing episode, including
# Isaac Kit exits which return 0 before completion.
pids=()
job=0
enqueue_sim() {
    local n=$1 label=$2 task=$3 stage=$4 folder=$5
    shift 5
    local slot=$((job % ${#cards[@]})) log="$run/log/$label-$task.log"
    local gpu=${cards[slot]}
    if [[ -n ${pids[slot]:-} ]]; then wait "${pids[slot]}"; fi
    echo "$label $task GPU $gpu, $n trials, $log"
    (
        export GPU="$gpu"
        pipeline_run bash scripts/wam.sh "$stage" --task "$task" --out "$run/$folder" "$@" >"$log" 2>&1 ||
            { tail -20 "$log"; exit 1; }
        count=$(grep -ac 'Recorded ' "$log" || true)
        [[ $count -eq $n ]] || { echo "Expected $n, found $count in $log"; exit 1; }
    ) &
    pids[slot]=$!
    job=$((job+1))
}
finish_wave() {
    local rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    pids=()
    job=0
    return "$rc"
}
collect_train() {
    # Historical press trajectories used the original four-task policy on seed 0.
    local old=checkpoints/bc
    if [[ ! -f $old/policy.json ]]; then
        pipeline_run bash scripts/train.sh --mode bc --steps 10000 --batch 2048 --out "$old"
    fi
    for seed in 0 1; do
        local size=8 source=$old
        if ((seed==1)); then size=4; source=$bc; fi
        enqueue_sim $((2*size)) "button-$seed" press_by_number collect bc \
          --checkpoint "$source" --seed "$seed" --count "$size" --batch 8 --lag 6 --at 2 --objective native
        for task in "${grasps[@]}" push_T; do
            local limit=6 count=4 batch=12
            if [[ $task == push_T ]]; then limit=9; fi
            if ((seed==0)); then
                case "$task" in deposit_coin|stack_blocks) count=12 ;; insert_tubes) count=8 ;; esac
            fi
            enqueue_sim 8 "online-$seed" "$task" collect local \
               --checkpoint "$bc" --seed "$seed" --start 8 --count 8 --batch 8 --objective progress --max-blocks "$limit"
            enqueue_sim $((3*count)) "contact-$seed" "$task" collect contact \
               --replay "$base" --seed "$seed" --count "$count" --batch "$batch" --objective progress
        done
    done
    for task in "${grasps[@]}"; do
        enqueue_sim 16 retry "$task" collect retry --replay "$base" --seed 0 --start 12 --count 4 --batch 16 --recovery --objective progress
    done
    finish_wave
    wam_stage prepare --base "$base" --rollouts "$run/bc/press_by_number" "$run/local" "$run/contact" "$run/retry" \
       --objective progress --out "$data" --device cuda
}
if [[ $mode != test ]]; then
    if [[ ! -s $base/index.json ]]; then
        wam_stage prepare --tasks push_T press_by_number stack_blocks insert_tubes deposit_coin swap_T \
            --holdout swap_T --stride 1 --workers 36 --device cpu --out "$base"
    fi
    if [[ ! -s $bc/policy.json ]]; then
        pipeline_run bash scripts/train.sh --mode bc --data "$base" --out "$bc" --steps 12000 --lr 0.0003 \
          --interval 2000 --log-every 250 --batch 768
    fi
    if [[ $mode == all ]]; then data="cache/$name"; fi
    if [[ ! -s $data/index.json ]]; then collect_train; fi
    fit="checkpoints/$name"
    pipeline_run bash scripts/train.sh --mode joint --init "$bc" --data "$data" --out "$fit" --batch 256 \
       --steps 1400 --lr 0.00005 --weight 0.1 --interval 200 --log-every 100 --val-limit 1024 --correction-share 0.015625
    wam_stage sampling --checkpoint "$fit" --data "$data" --out "$run/sampling.json"
    model="checkpoints/$name-eval"
    wam_stage promote --checkpoint "$fit" --data "$data" --validation "$run/sampling.json" --out "$model"
    echo "New evaluation model $model with data $data"
    if [[ $mode == fit ]]; then exit 0; fi
fi
for split in val test transfer; do
    wam_stage evaluate --data "$data" --checkpoint "$model" --split "$split" --batch 128 --out "$run/$split.json"
done
for task in "${tasks[@]}"; do
    enqueue_sim 6 validation "$task" rollout dev --checkpoint "$model" --seed 1 --count 3 --batch 6 \
        --policy paired --replan 6 --objective progress
    enqueue_sim 12 final "$task" rollout test --checkpoint "$model" --seed 2 --count 3 --batch 12 \
        --policy paired --replan 6 --objective progress --lag 3 --at 2
done
enqueue_sim 6 transfer swap_T rollout transfer --checkpoint "$model" --seed 2 --count 3 --batch 6 \
    --policy paired --replan 6 --objective native
for task in "${grasps[@]}"; do
    enqueue_sim 32 options "$task" collect probe --replay "$base" --recovery --seed 2 --start 4 --count 4 \
        --batch 16 --selector "$model" --with-policy --objective progress
done
for task in "${grasps[@]}" push_T; do
    enqueue_sim 12 hold "$task" collect hold --replay "$base" --seed 2 --count 4 --batch 12 --objective progress
done
enqueue_sim 8 hold press_by_number collect hold --checkpoint "$bc" --seed 2 --count 4 --batch 8 --lag 6 \
    --objective progress --max-blocks 8
finish_wave
wam_stage diagnose --data "$data" --checkpoint "$model" --split test --rollouts "$run/hold" --out "$run/events.json"
wam_stage probe --input "$run/probe" --seed 2 --out "$run/recovery.json"
for folder in dev test transfer; do wam_stage report "$run/$folder" --out "$run/$folder-sim.json"; done
echo "Done. See $run"
