#!/usr/bin/env bash
# Keep both the optional dependency and simulator traces out of the training tree.
set -eo pipefail
source "$(dirname "$0")/e2e_env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
export SGR_ONEFLOW_REV=bcadfd13a6b05ab6c759e7295cf60a998a9d0fed
repo="$SGR_ROOT/cache/oneflow/$SGR_ONEFLOW_REV"
export PYTHONPATH="$repo/src:$PYTHONPATH"
case "${1:-help}" in
    help|-h|--help)
        echo "bash scripts/e2e_oneflow.sh setup | check | evaluate | report"
        exit 0 ;;
    setup|check|evaluate|report) ;;
    *) echo "Unknown command $1" >&2; exit 2 ;;
esac
exec 9>"$SGR_RUN/.oneflow.lock"
flock -n 9 || { echo "OneFlow pilot already running" >&2; exit 1; }
if [[ "$1" == setup && ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/ky-ji/OneFlow.git
    git -C "$repo" sparse-checkout set src/oneflow_policy LICENSES
fi
if [[ "$1" == setup ]] && ! git -C "$repo" rev-parse --verify -q HEAD >/dev/null; then
    if ! git -C "$repo" cat-file -e "$SGR_ONEFLOW_REV^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --depth=1 origin "$SGR_ONEFLOW_REV"
    fi
    git -C "$repo" checkout --detach "$SGR_ONEFLOW_REV"
fi
if [[ ! -d "$repo/.git" || "$(git -C "$repo" rev-parse HEAD)" != "$SGR_ONEFLOW_REV" ||
      -n "$(git -C "$repo" status --porcelain -- src/oneflow_policy)" ]]; then
    echo "Expected the clean pinned checkout at $repo. Run setup first." >&2
    exit 1
fi
case "$1" in
    setup) echo "OneFlow dependency ready at $repo"; exit 0 ;;
    check) python scripts/e2e_oneflow.py check; exit 0 ;;
    evaluate)
        python -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
            scripts/e2e_oneflow.py evaluate ;;
esac
CUDA_VISIBLE_DEVICES='' python scripts/e2e_oneflow.py report
