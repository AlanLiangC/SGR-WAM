#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/robotwin_env.sh
export CUDA_VISIBLE_DEVICES="${GPU:-0}" PYTHONPATH="$PWD:$PWD/../RoboDojo_AL" PYOPENGL_PLATFORM=egl SGR_ROOT="$PWD"
exec "$ROBOTWIN_PYTHON" -u -m sgr.large.evaluate "$@"
