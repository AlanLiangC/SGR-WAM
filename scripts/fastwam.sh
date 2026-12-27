#!/usr/bin/env bash
# Local FastWAM reference, on a separate GPU. No downloads or model changes.
set -eu
source "$(dirname "$0")/env.sh"
export EVAL_WEB_DIR="$SGR_ROOT/${1:-runs/fast_server}"
mkdir -p "$EVAL_WEB_DIR"
export CUDA_VISIBLE_DEVICES="${GPU:-7}" DIFFSYNTH_SKIP_DOWNLOAD=true
cd "$DOJO_ROOT"
printf '%s\n' '{"policy":"fastwam","task":"deposit_coin","seed":0}' >"$EVAL_WEB_DIR/config.json"
exec "$R/vla/bin/python" -u -m web.policy
