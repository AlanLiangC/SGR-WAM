#!/usr/bin/env bash
# Source the same local runtime for all independent WAM entry points.
set -eo pipefail
cd "$(dirname "$0")/.."
case "${1:-help}" in
    fast) shift; exec bash scripts/train.sh "$@" ;;
    prepare|train|evaluate|diagnose|sampling|probe|promote|report) module="$1"; shift ;;
    collect|rollout)
        command="$1"
        shift
        [[ "$command" == "rollout" ]] && command=evaluate
        exec bash scripts/general_sim.sh "$command" "$@"
        ;;
    -h|--help|help)
        printf 'Usage: bash scripts/wam.sh {prepare|fast|train|collect|evaluate|diagnose|sampling|probe|promote|rollout|report} [--help] [args...]\n'
        printf 'See docs/training.md for the multi-task workflow. No job is started without a command.\n'
        exit 0 ;;
    *) echo "Unknown command: $1" >&2; exit 2 ;;
esac
source scripts/env.sh
exec "$R/dojo/bin/python" -u -m "sgr.general.$module" "$@"
