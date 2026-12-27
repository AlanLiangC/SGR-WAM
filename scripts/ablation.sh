#!/usr/bin/env bash
# Development scenarios only. One layout per process, all twelve variants shuffled.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
python -u -c '
from sgr import benchmark
benchmark.POLICIES = ("open", "always", "probe", "world")
benchmark.main()
' --start 0 --count 8 --seeds 0 1 2 --batch 1 --out runs/ablation \
  --faults none shallow slip --gpus "${@:-0}"
python -m sgr.report runs/ablation --out results/ablation --decode
