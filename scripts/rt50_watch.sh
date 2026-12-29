#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -u -m sgr.large.watch --out "${RT50_RUN:-runs/rt50}" --gpus "${RT_EVAL_GPUS:-3,5,7}"
