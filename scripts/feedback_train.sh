#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
source scripts/robotwin_env.sh
export CUDA_VISIBLE_DEVICES="${GPU:-0}" CUDA_DEVICE_MAX_CONNECTIONS=1
exec python -u -m sgr.feedback.train "$@"
