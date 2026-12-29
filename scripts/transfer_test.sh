#!/usr/bin/env bash
# Evaluate only the frozen development winner. Existing episodes are verified and reused.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/robotwin_env.sh
root="${TRANSFER_ROOT:-runs/transfer}"
IFS=, read -ra devices <<< "${RT_TEST_GPUS:-0}"
read -r name model < <(python - "$root" <<'PY'
from pathlib import Path
import sys,json,hashlib
root=Path(sys.argv[1])
selection=json.loads((root/"selected.json").read_text())
folder=root/selection["path"]
if hashlib.sha256((folder/"policy.json").read_bytes()).hexdigest()!=selection["manifest"]:
    raise ValueError("Selection was changed")
print(selection["name"],folder)
PY
)
pids=()
run_shards(){
    local split="$1" count="$2" i card
    for ((i=0; i<count; ++i)); do
        card="${devices[i % ${#devices[@]}]}"
        GPU="$card" bash scripts/transfer_sim.sh evaluate --root "$root" --model "$model" --tag "$name" \
            --split "$split" --world "$count" --shard "$i" >> "$root/log/$name-$split-$i.log" 2>&1 &
        pids+=("$!")
    done
}
run_language(){
    local i seed
    for i in 0 1 2; do
        seed=$((870000+100*i))
        if [[ $(find "$root/eval/$name/language/$seed" -name '*.json' 2>/dev/null | wc -l) == 12 ]]; then continue; fi
        CUDA_VISIBLE_DEVICES="${devices[(i+2) % ${#devices[@]}]}" PYTHONPATH="$PWD:$PWD/../RoboDojo_AL" \
            PYOPENGL_PLATFORM=egl SGR_ROOT="$PWD" "$ROBOTWIN_PYTHON" -u -m sgr.large.language_probe --seed "$seed" \
            --model "$model" --out "$root/eval/$name/language" >> "$root/log/lang-$name-$seed.log" 2>&1 &
        pids+=("$!")
    done
}
case "$1" in
    full) run_shards full "$(( ${#devices[@]} * ${WORKERS_PER_GPU:-1} ))" ;;
    test) run_shards test "${#devices[@]}" ;;
    start) run_shards start "${#devices[@]}" ;;
    language) run_language ;;
    *) echo "Use full, test, start, or language";exit 1 ;;
esac
fail=0
for pid in "${pids[@]}";do wait "$pid" || fail=1;done
echo "$name $1 finished, error=$fail"
exit "$fail"
