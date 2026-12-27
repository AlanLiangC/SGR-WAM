#!/usr/bin/env bash
# Generate training and validation data only. Resume at complete batch boundaries.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export GPU=${GPU:-0}
export BATCH=${BATCH:-8}
mkdir -p runs/log
if [[ ! -s cache/demos.npz ]]; then python -m sgr.demos; fi

collect_batches() {
    local mode=$1 dir=$2 first=$3 count=$4
    shift 4
    local i j end prefix key found
    end=$((first+count))
    if (( count % BATCH != 0 )); then echo "BATCH must divide $count" >&2; return 2; fi
    mkdir -p "$dir"
    for ((i=first;i<end;i+=BATCH)); do
        prefix="$dir/anchors"
        if [[ $mode == collect ]]; then prefix="$dir/trial"; fi
        found=0
        for ((j=i;j<i+BATCH;j++)); do
            printf -v key '%s_%06d.npz' "$prefix" "$j"
            if [[ -s "$key" ]]; then found=$((found+1)); fi
        done
        if [[ "$mode" == collect ]]; then
            if ((found == BATCH)); then continue; fi
        elif ((found == 1)); then continue
        fi
        if ((found != 0)); then echo "Incomplete data at $dir batch $i" >&2; return 1; fi
        local log="runs/log/${mode}_${i}_$(date +%s)"
        echo "Generating $dir from $i to $((end-1)), log $log"
        bash scripts/sim.sh "$mode" "$dir" --start "$i" --count "$((end-i))" "$@" >"$log" 2>&1
        # Kit can exit with status zero after an exception. Check the output files.
        local step=1
        if [[ "$mode" != collect ]]; then step=$BATCH; fi
        for ((j=i;j<end;j+=step)); do
            printf -v key '%s_%06d.npz' "$prefix" "$j"
            if [[ ! -s "$key" ]]; then echo "Missing $key, check $log" >&2; return 1; fi
        done
        return 0
    done
}

case "${1:-all}" in
    delay) collect_batches collect runs/trials 0 336 --fault delay ;;
    reopen) collect_batches collect runs/reopen 336 384 --fault slip --checkpoint checkpoints/collector ;;
    contacts) BATCH=8 collect_batches anchors runs/contact8 0 4096 --views 1 ;;
    fresh) BATCH=16 collect_batches fresh runs/fresh 4608 160 ;;
    all)
        collect_batches collect runs/trials 0 336 --fault delay
        collect_batches collect runs/reopen 336 384 --fault slip --checkpoint checkpoints/collector
        BATCH=8 collect_batches anchors runs/contact8 0 4096 --views 1
        BATCH=16 collect_batches fresh runs/fresh 4608 160
        ;;
    *) echo 'Use delay, reopen, contacts, fresh or all' >&2; exit 2 ;;
esac
