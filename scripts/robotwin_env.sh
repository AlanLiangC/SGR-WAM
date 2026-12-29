# Source from bash. Only the simulator and data decoder use separate interpreters.
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$project/../NomosWAM/.runtime/sim/RoboTwin}"
export ROBOTWIN_DATA="${ROBOTWIN_DATA:-/inspire/dataset/fastwam-robotwin-libero/version-20260810/robotwin2.0/robotwin2.0}"
export ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-$project/../NomosWAM/.runtime/envs/rt311/bin/python}"
export ROBOTWIN_DECODER="${ROBOTWIN_DECODER:-$project/../NomosWAM/.venv/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
