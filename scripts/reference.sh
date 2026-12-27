#!/usr/bin/env bash
# One isolated policy server for this local transfer experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-runs/transfer}"
ckpt="${2:-checkpoints/coin}"
start="${START:-8}"
count="${COUNT:-16}"
batch="${BATCH:-8}"
mode="${COMPARISON:-guard}"
case "$mode" in
    guard|refresh) control=open ;;
    handback) control=guard ;;
    *) echo "Use guard, refresh or handback" >&2; exit 2 ;;
esac
mkdir -p "$out"
server_dir="$out/fastwam_$(date +%s)_$$"
mkdir -p "$server_dir"
GPU="${SERVER_GPU:-1}" bash scripts/fastwam.sh "$server_dir" >"$server_dir/service.log" 2>&1 &
server_pid=$!
cleanup() {
    kill -TERM "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
for _ in {1..600}; do
    if [[ -s "$server_dir/port.json" ]]; then break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then tail -n 15 "$server_dir/service.log"; exit 1; fi
    sleep 1
done
[[ -s "$server_dir/port.json" ]]
export PORT=$(cat "$server_dir/port.json")
GPU="${GPU:-0}" BATCH="$batch" SEED=0 REFERENCE=FastWAM bash scripts/sim.sh reference "$out" \
  --start "$start" --count "$count" --policy "$control,$mode" --video --checkpoint "$ckpt" >"$server_dir/episodes.log" 2>&1
for ((layout=start;layout<start+count;layout++)); do
    for condition in "$control" "$mode"; do
        printf -v result '%s/s0_%02d_fastwam_%s.json' "$out" "$layout" "$condition"
        if ! test -s "$result"; then echo "Missing $result. Check $server_dir/episodes.log"; exit 1; fi
    done
done
echo "Verified $((2*count)) FastWAM episodes in $out"
