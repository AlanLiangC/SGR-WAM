#!/usr/bin/env bash
# SGR-WAM (OneFlow). Run from any working directory.
set -eo pipefail
name=oneflow
usage() {
    echo "bash scripts/train_$name.sh [launch|verify|prepare|train|resume|test|status|check|feedback|report|compare|publish|audit]"
    echo "Default launch = prepare + verified preflight + fresh training + independent tests."
}
stage=${1:-launch}
if (( $# > 1 )); then usage; exit 2; fi
case "$stage" in
    help|--help|-h) usage; exit 0 ;;
    launch|verify|prepare|train|resume|test|status|check|feedback|report|compare|publish|audit) ;;
    *) usage; exit 2 ;;
esac
export SGR_RUN=runs/e2e-oneflow
source "$(dirname "$0")/e2e_env.sh"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCHINDUCTOR_CACHE_DIR="$SGR_ROOT/$SGR_RUN/compile/inductor"
export TRITON_CACHE_DIR="$SGR_ROOT/$SGR_RUN/compile/triton"
if [[ $stage == status ]]; then
    python - <<'PY'
from sgr.e2e import RUN,read
d = read(RUN / "live.json") if (RUN / "live.json").is_file() else {}
phase = d.get("phase")
state = d.get("state","unprepared")
print(RUN, state, phase if phase and phase != state else "", f"{d.get('step',0)}/{d.get('target','?')}",
      "next eval", d.get("next_eval") or "-", d.get("evaluating") or "", d.get("error") or "")
if d.get("memory"):
    print("GPU live %", [m["live_pct"] for m in d["memory"]])
if d.get("active_panel"):
    p = d["active_panel"]
    print(p["tag"], len(list((RUN / "eval" / p["tag"]).glob("*.json"))), "/", p["total"])
if (RUN / "checks/accepted.json").exists():
    print("Preflight", read(RUN / "checks/accepted.json")["key"][:16])
PY
    exit 0
fi
# The optional single-GPU diagnostic reads only immutable assets. It does
# not write live status or a training checkpoint, so it may run on another node.
lock="$SGR_RUN/.lock"
if [[ $stage == feedback ]]; then lock="$SGR_RUN/.feedback.lock"; fi
exec 9>"$lock"
flock -n 9 || { echo "$SGR_RUN is active. Use status." >&2; exit 1; }
if [[ $stage == report || $stage == compare ]]; then
    CUDA_VISIBLE_DEVICES='' python -m sgr.streams.report
    exit 0
fi
if [[ $stage == publish ]]; then
    CUDA_VISIBLE_DEVICES='' python -m sgr.deploy publish
    exit 0
fi
if [[ $stage == audit ]]; then
    opts=()
    if [[ -s $SGR_RUN/checks/forks-best.json ]]; then opts+=(--diagnostics); fi
    CUDA_VISIBLE_DEVICES='' python scripts/analyze_streams.py "${opts[@]}"
    exit 0
fi
if [[ $stage =~ ^(launch|train|verify)$ && -e $SGR_RUN/run.json ]]; then
    echo "Refusing to overwrite $SGR_RUN. Use resume or test." >&2
    exit 1
fi
if [[ $stage == resume && ! -s $SGR_RUN/run.json ]] || [[ $stage == test && ! -s $SGR_RUN/trained.json ]]; then
    echo "Missing run for $stage in $SGR_RUN" >&2
    exit 1
fi
if [[ $stage != prepare && $stage != feedback ]] &&
   [[ ${#cards[@]} -ne 8 || $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) -ne 8 ]]; then
    echo "Expected 8 GPUs. Set SGR_GPUS to eight distinct devices." >&2
    exit 1
fi
bash scripts/e2e_oneflow.sh setup
prepare_stream_data() {
    mkdir -p cache/streams/log
    (
        flock 8
        export SGR_RUN=cache/streams
        if [[ ! -s cache/e2e/ready.json ]]; then
            if [[ ! -s cache/e2e/base.json ]]; then
                CUDA_VISIBLE_DEVICES='' python -m sgr.e2e.prepare
            fi
            python -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
                --module sgr.e2e.video --batch "${VIDEO_BATCH:-56}"
            CUDA_VISIBLE_DEVICES='' python -m sgr.e2e.prepare --seal
        fi
        if [[ ! -s cache/streams/history.json ]]; then python -m sgr.streams.history; fi
        if [[ ! -s cache/streams/scenes/monitor.json || ! -s cache/streams/scenes/heldout.json ]]; then
            python -m sgr.streams.panels
        fi
    ) 8>cache/streams/.prepare.lock
    python -m sgr.streams.bundle "$name"
}
proof_check() {
    python - "$name" <<'PY'
import sys
import torch
from sgr.e2e import RUN, read
from sgr.streams import config
from sgr.streams.bundle import experiment
name = sys.argv[1]
torch.use_deterministic_algorithms(True)
c = config(name)
if torch.cuda.device_count() != c["world"]:
    raise SystemExit("Visible GPUs do not match the verified training plan.")
_, key = experiment(c)
path = RUN / "checks/accepted.json"
row = read(path) if path.is_file() else {}
if row.get("key") != key or not row.get("passed") or len(row.get("steady", [])) != 3:
    print("Full verification required", name, key)
    sys.exit(3)
print("Verified", name, key, "steps", row["plan"]["total"], "batch", row["plan"]["global_batch"])
PY
}
stream_stage() {
    echo "SGR-WAM $name $1 $(date -u +%FT%TZ) $SGR_RUN"
    python -m torch.distributed.run --standalone --nproc-per-node="${#cards[@]}" \
        --module sgr.streams.train "$1" "$name" 2>&1 | tee -a "$SGR_RUN/log/$1.log"
}
# Test and training always start in clean processes, after the probe exits.
if [[ $stage == check ]]; then
    proof_check
    exit 0
fi
prepare_stream_data 2>&1 | tee -a "$SGR_RUN/log/prepare.log"
case "$stage" in
    prepare) ;;
    feedback)
        CUDA_VISIBLE_DEVICES="${cards[0]}" python scripts/check_stream_feedback.py "$name" \
            2>&1 | tee -a "$SGR_RUN/log/feedback.log" ;;
    verify) stream_stage verify ;;
    launch)
        proof_check || {
            code=$?
            if [[ $code -ne 3 ]]; then exit "$code"; fi
            stream_stage verify
        }
        stream_stage train
        stream_stage test ;;
    train|resume)
        stream_stage "$stage"
        stream_stage test ;;
    test) stream_stage test ;;
esac

# Only a complete independently evaluated checkpoint can enter the workbench.
if [[ $stage =~ ^(launch|train|resume|test)$ ]]; then
    CUDA_VISIBLE_DEVICES='' python -m sgr.deploy publish
fi
