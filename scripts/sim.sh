#!/usr/bin/env bash
# One Isaac Sim process per GPU. The Python runner passes only observation data to the policy.
set -eu
source "$(dirname "$0")/env.sh"
cd "$DOJO_ROOT"
gpu=${GPU:-0}
n=${BATCH:-4}
threads=${SIM_THREADS:-16}
export XDG_DATA_HOME="$R/kit107" ROBODOJO_RUN_ID="sgr_$(date +%s)_$$_$gpu"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cpus=$(python -c 'import os,sys; a=sorted(os.sched_getaffinity(0)); n=int(sys.argv[2]); i=int(sys.argv[1])*n%len(a); print(",".join(map(str,(a+a)[i:i+n])))' "$gpu" "$threads")
export SGR_SIM_ARGS="$(python -c 'import sys,json; print(json.dumps(sys.argv[1:]))' "$@")"
exec taskset -c "$cpus" "$R/dojo/bin/python" -u -m sgr.sim \
    --task_name deposit_coin --env_cfg_type arx_x5 --num_envs "$n" --enable_cameras --headless --device_id 0 \
    --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/plugins/carb.tasking.plugin/threadCount=$threads --/plugins/omni.tbb.globalcontrol/maxThreadCount=$threads --/crashreporter/enabled=false --/renderer/multiGpu/enabled=false --/renderer/activeGpu=${VULKAN_GPU:-$gpu}" \
    --policy_name "${REFERENCE:-demo_policy}" --port "${PORT:-12345}" --host 127.0.0.1 --additional_info sgr --seed "${SEED:-0}"
