#!/usr/bin/env bash
# Run the simulation in the RoboTwin environment and the model in the training environment.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/robotwin_env.sh
export SGR_ROOT="$PWD" SGR_RUN="$PWD/runs/e2e-oneflow"
export PYTHONPATH="$SGR_ROOT:$SGR_ROOT/../RoboDojo_AL" PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" SGR_GPUS="${CUDA_VISIBLE_DEVICES:-0}"
exec "$ROBOTWIN_PYTHON" -u -m sgr.robotwin.web "$@"
