#!/usr/bin/env bash
# Verify recordings before publishing any comparison figures or drawing conclusions.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
review="$DOJO_ROOT/eval_result/SGR_WAM/review"
if [[ ! -s checkpoints/delay/world.safetensors ]]; then
    python -m sgr.refit --delay-only --out checkpoints/delay
fi
python -m sgr.report --decode --review "$review"
python -m sgr.signals main
python -m sgr.endpoints
python -m sgr.transfer_report --decode --review "$review"
python -m sgr.signals transfer
python -m sgr.transfer_report --refresh --decode --review "$review"
python -m sgr.signals refresh
python -m sgr.report runs/ablation --out results/ablation --decode
python -m sgr.signals ablation
python -m sgr.figure
python -m sgr.cue_review --review "$review"
python -m sgr.highlights --review "$review"
"$R/twin/bin/python" tests/browser.py "$review/index.html" "$review/fastwam.html" "$review/timing/index.html" "$review/cues.html" --full
