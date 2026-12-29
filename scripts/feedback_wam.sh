#!/usr/bin/env bash
# Reuse the installed FastWAM environment, published weights and cached T5 contexts.
set -eo pipefail
cd "$(dirname "$0")/.."
export SGR_ROOT="$PWD"
vendor="${SGR_VENDOR:-$PWD/../NomosWAM}"
cd "$vendor"
source scripts/storage_env.sh
cd "$SGR_ROOT"
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONPATH="$PWD:$vendor/src:$vendor/third_party/FastWAM/src"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
module="$1"
shift
if [[ "$module" == rolling_train ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    exec "$vendor/.venv/bin/python" -u -m torch.distributed.run --standalone \
        --nproc_per_node="${#devices[@]}" --module sgr.feedback.rolling_train "$@"
fi
exec "$vendor/.venv/bin/python" -u -m "sgr.feedback.$module" "$@"
