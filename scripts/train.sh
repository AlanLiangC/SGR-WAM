#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ${1:-} == "--help" ]]; then exec "$R/dojo/bin/python" -m sgr.train --help; fi
export SGR_RUN="${SGR_RUN:-runs/train-$(date -u +%Y%m%d-%H%M%S)-$$}"
exec "$R/dojo/bin/python" -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE:-gpu}" \
    --max-restarts=0 --module sgr.train "$@"
