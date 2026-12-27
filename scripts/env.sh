#!/usr/bin/env bash
# Source from bash. Keep the existing RoboDojo environment and offline weights.
export SGR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DOJO_ROOT="${DOJO_ROOT:-$(cd "$SGR_ROOT/../RoboDojo_AL" && pwd)}"
source "$DOJO_ROOT/web/env.sh"
# PyTorch workers create AF_UNIX sockets below TMPDIR. The shared project
# prefix alone can exceed Linux's 108-byte limit.
if [[ -n "${SGR_TMPDIR:-}" || ${#TMPDIR} -gt 70 ]]; then
    export TMPDIR="${SGR_TMPDIR:-/tmp}"
    mkdir -p "$TMPDIR"
fi
export PYTHONPATH="$SGR_ROOT:$PYTHONPATH:$R/netdeps"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SGR_DATA_ROOT="${SGR_DATA_ROOT:-/inspire/dataset/robodojo/v1/data/RoboDojo}"
# Legacy case-study readers only. The independent WAM uses SGR_DATA_ROOT.
export SGR_DATA="${SGR_DATA:-/inspire/dataset/robodojo/v1/data/RoboDojo/deposit_coin/arx_x5/data}"
