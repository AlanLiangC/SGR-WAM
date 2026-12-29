#!/usr/bin/env bash
# Each worker owns a disjoint shard. Relaunching skips verified outputs.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/robotwin_env.sh
IFS=, read -ra devices <<< "${RT_TEST_GPUS:-0}"
count=$(( ${#devices[@]} * ${WORKERS_PER_GPU:-1} ))
module="$1"
tag="$2"
shift 2
root="${FEEDBACK_ROOT:-runs/feedback}"
mkdir -p "$root/log"
pids=()
for ((i=0; i<count; ++i)); do
    card="${devices[i % ${#devices[@]}]}"
    GPU="$card" bash scripts/feedback_sim.sh "$module" --root "$root" --world "$count" --shard "$i" "$@" \
        >> "$root/log/$tag-$i.log" 2>&1 &
    pids+=("$!")
done
fail=0
for pid in "${pids[@]}";do wait "$pid" || fail=1;done
echo "$tag finished, error=$fail"
exit "$fail"
