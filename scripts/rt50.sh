#!/usr/bin/env bash
# Full-release SGR-WAM. Keep caches and outputs inside the project.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/robotwin_env.sh
set -u
stage=${1:-help}
base=${RT50_CACHE:-cache/rt50}
out=${RT50_RUN:-runs/rt50}
mkdir -p "$base" "$out/log"
export CUDA_VISIBLE_DEVICES=${RT_TRAIN_GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
export CUDA_DEVICE_MAX_CONNECTIONS=1
if [[ $stage == prepare || $stage == all ]]; then
    [[ -f "$base/index.json" ]] || "$ROBOTWIN_DECODER" -u -m sgr.large.prepare --base "$base"
    python -m torch.distributed.run --standalone --nproc-per-node=gpu --module sgr.large.text "$base"
    [[ -f "$base/native.safetensors" ]] || python -u -m sgr.large.native --base "$base"
    [[ $stage == all ]] || exit 0
fi
case "$stage" in
    fit)
        shift
        export CUDA_VISIBLE_DEVICES="${GPU:-0}"
        exec python -u -m sgr.large.fit_panel --base "$base" --out "$out/fit" "$@" ;;
    train|resume|all)
        shift
        if [[ $stage == resume ]]; then set -- --resume "$@"; fi
        exec 9>"$out/train.lock"
        flock -n 9 || { echo "This run is active"; exit 1; }
        echo $$ >"$out/train.pid"
        exec python -m torch.distributed.run --standalone --nproc-per-node=gpu --max-restarts=0 \
            --module sgr.large.train --base "$base" --out "$out" "$@" ;;
    *) echo "Usage: bash scripts/rt50.sh {all|prepare|train|resume|fit --model PATH}";;
esac
