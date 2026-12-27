#!/usr/bin/env bash
# Single-node, one process per visible GPU. No dependence on FastWAM.
set -eo pipefail
cd "$(dirname "$0")/.."
if (( $# == 0 )) && [[ ! -s cache/loop-joint/index.json || ! -s checkpoints/bc-five/policy.json ]]; then
    exec bash scripts/closed_loop.sh fit
fi
# Generate one path before torchrun starts its workers. Never replace a serving model.
export SGR_NEW_RUN="checkpoints/joint-$(date -u +%Y%m%d-%H%M%S)-$$"
source scripts/env.sh
python_bin="$R/dojo/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for arg in "$@"; do
    case "$arg" in
        -h|--help) exec "$python_bin" -m sgr.general.fast --help ;;
    esac
done

exec "$python_bin" -m torch.distributed.run --standalone \
    --nproc-per-node="${NPROC_PER_NODE:-gpu}" --max-restarts=0 \
    --module sgr.general.fast "$@"
