#!/usr/bin/env bash
# One Isaac process per card. Verify output counts even if Kit swallows a Python exception.
set -eo pipefail
cd "$(dirname "$0")/.."
mode=${1:-test}
run=${2:-runs/guarded}
checkpoint=${3:-$run/full}
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
mkdir -p "$run/log"
grasps=(deposit_coin stack_blocks insert_tubes)
tasks=(deposit_coin stack_blocks insert_tubes press_by_number push_T swap_T)
pids=()
job=0
enqueue() {
    local stage=$1 task=$2 seed=$3 start=$4 count=$5 batch=$6 expected=$7 out=$8
    shift 8
    local slot=$((job % ${#cards[@]}))
    local gpu=${cards[slot]} log="$run/log/$stage-$task-$seed-$start.log"
    if [[ -n ${pids[slot]:-} ]]; then wait "${pids[slot]}"; fi
    echo "$stage $task seed $seed on GPU $gpu"
    (
        export GPU="$gpu"
        launch=(bash scripts/simulate.sh "$stage" --task "$task" --out "$out" --seed "$seed"
              --count "$count" --start "$start" --batch "$batch" --checkpoint "$checkpoint" "$@")
        # Use distinct CPU sets inside the current job's affinity.
        cpus=$(python -c 'import os,sys; ids=sorted(os.sched_getaffinity(0)); groups=int(sys.argv[2]); i=int(sys.argv[1]); print(",".join(map(str,ids[i::groups][:24] or ids)))' "$slot" "${#cards[@]}")
        taskset -c "$cpus" "${launch[@]}" >"$log" 2>&1
        [[ $(grep -ac 'Recorded s' "$log") -eq $expected ]] || { echo "Incomplete batch. See $log"; exit 1; }
    ) &
    pids[slot]=$!
    job=$((job+1))
}
case "$mode" in
    reset)
        for start in 0 12; do
            for t in "${grasps[@]}"; do enqueue reset "$t" 0 "$start" 12 12 48 cache/resets; done
        done
        for t in "${grasps[@]}"; do enqueue reset "$t" 1 0 6 12 24 cache/resets; done
        ;;
    test)
        enqueue rollout deposit_coin 2 3 3 3 3 "$run/native"
        for t in "${grasps[@]}"; do enqueue probe "$t" 2 4 4 12 36 "$run/probe" --variants full ungated chunk; done
        for t in "${tasks[@]:1}"; do enqueue rollout "$t" 2 3 3 3 3 "$run/native"; done
        ;;
    pilot)
        for t in "${grasps[@]}"; do enqueue probe "$t" 2 0 4 12 36 "$run/probe" --variants full ungated chunk; done
        for t in "${tasks[@]}"; do enqueue rollout "$t" 2 0 3 3 3 "$run/native"; done
        ;;
    *) echo "Usage: bash scripts/suite.sh {reset|test|pilot} [RUN] [CHECKPOINT]" >&2; exit 2 ;;
esac
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
