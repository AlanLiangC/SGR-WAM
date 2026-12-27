#!/usr/bin/env bash
# Refit to the local cache, optionally retraining the contact proposal on GPU.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$SGR_ROOT"
out=${1:-checkpoints/iteration}
if [[ $# -gt 0 ]]; then shift; fi
mkdir -p "$out"
if [[ "${REFIT_ACTOR:-0}" == 1 ]]; then
    python -m sgr.train_actor --source "${CONTACTS:-runs/contact8}" --out "$out" \
        --steps "${ACTOR_STEPS:-4800}" --seed "${SEED:-0}"
else
    for file in actor.safetensors actor.json; do
        src="${ACTOR:-checkpoints/coin}/$file"
        if [[ ! "$src" -ef "$out/$file" ]]; then cp "$src" "$out/$file"; fi
    done
fi
python -m sgr.train --out "$out" --seed "${SEED:-0}" --rollouts "${TRIALS:-runs/trials}" \
    --extra-rollouts "${REOPEN:-runs/reopen}" "$@"
