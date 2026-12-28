#!/usr/bin/env bash
# Rebuild the five-task run without overwriting an existing model or result.
set -eo pipefail
cd "$(dirname "$0")/.."
run=${1:-runs/reproduce-$(date -u +%Y%m%d-%H%M%S)-$$}
mkdir -p runs
mkdir "$run"
mkdir "$run/log"
exec > >(tee "$run/log/pipeline.log") 2>&1
if [[ ! -s cache/loop-dense/semantic.json || ! -s cache/loop-dense/instruction.safetensors ]]; then
    bash scripts/wam.sh prepare
fi
count=0
if [[ -d cache/resets ]]; then count=$(find cache/resets -name '*.json' | wc -l); fi
if (( count == 0 )); then
    bash scripts/wam.sh reset "$run"
elif (( count != 360 )); then
    echo "Incomplete cache/resets. Check the simulator logs and resume missing layout ranges." >&2
    exit 1
fi
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"
workers=${NPROC_PER_NODE:-${#cards[@]}}
export NPROC_PER_NODE=$workers
batch=${SGR_BATCH:-$((1024/workers))}
bash scripts/train.sh --out "$run/full" --steps 4800 --batch "$batch"
bash scripts/wam.sh evaluate --checkpoint "$run/full" --out "$run/offline.json"
bash scripts/wam.sh test "$run" "$run/full"
bash scripts/wam.sh report "$run" --out "$run/report.json"
echo "Checkpoint $run/full"
echo "Report $run/report.json"
