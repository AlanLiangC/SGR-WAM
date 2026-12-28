#!/usr/bin/env bash
# Run from any directory. Relative arguments resolve under SGR-WAM.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
set -u
gpu=${GPU:-0}
threads=${SIM_THREADS:-16}
export XDG_DATA_HOME="$R/kit107" ROBODOJO_RUN_ID="sgr_reactive_$(date +%s)_$$_$gpu"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SGR_KIT_ARGS=" --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/plugins/carb.tasking.plugin/threadCount=$threads --/plugins/omni.tbb.globalcontrol/maxThreadCount=$threads --/crashreporter/enabled=false --/renderer/multiGpu/enabled=false --/renderer/activeGpu=${VULKAN_GPU:-$gpu}"
exec "$R/dojo/bin/python" -u -m sgr.simulation.main "$@"
