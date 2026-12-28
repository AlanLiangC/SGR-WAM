#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
stage=${1:-help}
if (( $# )); then shift; fi
case "$stage" in
    prepare|evaluate|report) source scripts/env.sh; exec "$R/dojo/bin/python" -m "sgr.$stage" "$@" ;;
    train) exec bash scripts/train.sh "$@" ;;
    reset|test|pilot) exec bash scripts/suite.sh "$stage" "$@" ;;
    rollout|probe) exec bash scripts/simulate.sh "$stage" "$@" ;;
    *) echo "Usage: bash scripts/wam.sh {prepare|reset|train|evaluate|rollout|probe|test|report} [args...]" ;;
esac
