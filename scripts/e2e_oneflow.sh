#!/usr/bin/env bash
# Pin the exact OneFlow sampling implementation used during training.
set -eo pipefail
source "$(dirname "$0")/e2e_env.sh"
repo="$SGR_ROOT/cache/oneflow/$SGR_ONEFLOW_REV"
if [[ ${1:-setup} != setup || $# -gt 1 ]]; then
    echo "Usage: bash scripts/e2e_oneflow.sh setup" >&2; exit 2
fi
exec 9>"$SGR_RUN/.oneflow.lock"
flock -n 9 || { echo "OneFlow setup already running" >&2; exit 1; }
if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/ky-ji/OneFlow.git
    git -C "$repo" sparse-checkout set src/oneflow_policy LICENSES
fi
if ! git -C "$repo" rev-parse --verify -q HEAD >/dev/null; then
    if ! git -C "$repo" cat-file -e "$SGR_ONEFLOW_REV^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --depth=1 origin "$SGR_ONEFLOW_REV"
    fi
    git -C "$repo" checkout --detach "$SGR_ONEFLOW_REV"
fi
if [[ ! -d "$repo/.git" || "$(git -C "$repo" rev-parse HEAD)" != "$SGR_ONEFLOW_REV" ||
      -n "$(git -C "$repo" status --porcelain -- src/oneflow_policy)" ]]; then
    echo "Expected the clean pinned checkout at $repo. Run setup first." >&2
    exit 1
fi
echo "OneFlow dependency ready at $repo"
