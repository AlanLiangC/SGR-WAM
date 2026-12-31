#!/usr/bin/env bash
# Dedicated GPU evaluation. Independent of the web server and the training process.
set -eo pipefail
export SGR_RUN=runs/e2e-oneflow
source "$(dirname "$0")/e2e_env.sh"
ulimit -c 0
if (( $# > 1 )); then echo "Usage: $0 [start|resume|status|check|stop|run]" >&2; exit 2; fi
exec python -u -m sgr.full.run "${1:-start}"
