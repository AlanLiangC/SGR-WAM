#!/usr/bin/env bash
# One node, one process per visible GPU. Production training requires accepted.json.
set -eo pipefail
source "$(dirname "$0")/e2e_env.sh"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
parallel_stage() {
    python -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
        --module "sgr.e2e.$1" "${@:2}"
}
checked_stage() {
    local name="$1"
    echo "SGR-WAM $name $(date -u +%FT%TZ)"
    parallel_stage train "$name" 2>&1 | tee -a "$SGR_RUN/log/$name.log"
}
cpu_stage() {
    CUDA_VISIBLE_DEVICES='' python -m "sgr.e2e.$1" "${@:2}"
}
prepare_all() {
    if [[ ! -s cache/e2e/base.json ]]; then cpu_stage prepare; fi
    parallel_stage video --batch "${VIDEO_BATCH:-56}"
    cpu_stage prepare --seal
}
panels() {
    python -m sgr.e2e.evaluate monitor
    python -m sgr.e2e.evaluate heldout
}
final_test() {
    checked_stage test
    cpu_stage report
}
case "${1:-help}" in
    help|-h|--help)
        echo "bash scripts/e2e.sh full | prepare | video | seal | panels | checks | verify | launch | train | resume | test | report | status"
        exit 0 ;;
    status)
        python -c 'import os,pathlib; p=pathlib.Path(os.getenv("SGR_RUN","runs/e2e"))/"live.json"; print(p.read_text() if p.is_file() else "Video shards "+str(len(list(pathlib.Path("cache/e2e/video").glob("*.json"))))+"/550")'
        exit 0 ;;
esac
exec 9>"$SGR_RUN/.lock"
if ! flock -n 9; then echo "SGR-WAM already active in $SGR_RUN" >&2; exit 1; fi
case "$1" in
    prepare) prepare_all ;;
    video) parallel_stage video --batch "${VIDEO_BATCH:-56}" "${@:2}" ;;
    seal) cpu_stage prepare --seal ;;
    panels) panels ;;
    checks)
        CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p test_e2e.py -v
        cpu_stage checks ;;
    verify) checked_stage verify ;;
    launch) checked_stage verify; checked_stage train; final_test ;;
    train) checked_stage train; final_test ;;
    resume) checked_stage resume; final_test ;;
    test) final_test ;;
    report) cpu_stage report ;;
    full) prepare_all; panels; checked_stage verify; checked_stage train; final_test ;;
    *) echo "Unknown stage $1" >&2; exit 2 ;;
esac
