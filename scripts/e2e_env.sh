#!/usr/bin/env bash
# Source from Bash. Reuse the installed FastWAM packages and read-only release assets.
set -eo pipefail
export SGR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SGR_ROOT"
source scripts/robotwin_env.sh
vendor="${SGR_VENDOR:-$SGR_ROOT/../NomosWAM}"
cd "$vendor"
source scripts/storage_env.sh
cd "$SGR_ROOT"
export PYTHONPATH="$SGR_ROOT:$vendor/src:$vendor/third_party/FastWAM/src"
export PATH="$vendor/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
export SGR_T5_DEVICE=cpu
export CUDA_VISIBLE_DEVICES="${SGR_GPUS-${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}}"
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
export SGR_RUN="${SGR_RUN:-runs/e2e-oneflow}"
mkdir -p "$SGR_RUN/log"

export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
export SGR_ONEFLOW_REV=bcadfd13a6b05ab6c759e7295cf60a998a9d0fed
export PYTHONPATH="$SGR_ROOT/cache/oneflow/$SGR_ONEFLOW_REV/src:$PYTHONPATH"
