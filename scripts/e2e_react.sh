#!/usr/bin/env bash
# Run from the SGR-WAM tree. The selected checkpoints and original reports are read-only.
set -eo pipefail
source "$(dirname "$0")/e2e_env.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
case "${1:-help}" in
    help|-h|--help) echo "bash scripts/e2e_react.sh audit | evaluate | report"; exit 0 ;;
    audit|evaluate|report) ;;
    *) echo "Unknown command $1" >&2; exit 2 ;;
esac
exec 9>"$SGR_RUN/.react.lock"
flock -n 9 || { echo "REACT diagnostics already running" >&2; exit 1; }
case "$1" in
    audit) python scripts/e2e_clock_audit.py; exit 0 ;;
    evaluate)
        python -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
            scripts/e2e_react.py evaluate ;;
esac
CUDA_VISIBLE_DEVICES='' python scripts/e2e_react.py report
