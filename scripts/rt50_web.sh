#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export GPU="${CUDA_VISIBLE_DEVICES:-0}"
export SGR_T5_DEVICE="${SGR_T5_DEVICE:-cpu}"
exec bash scripts/rt50_eval.sh --web --model "$1"
