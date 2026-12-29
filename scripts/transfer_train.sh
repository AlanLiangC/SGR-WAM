#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
exec python -u -m sgr.transfer.train "$@"
