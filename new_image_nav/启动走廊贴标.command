#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw
exe=python3
if [[ "$(uname -s)" == Darwin && " $* " != *" --check "* ]]; then exe=mjpython; fi
if [[ -x ".venv/bin/$exe" ]]; then exe=".venv/bin/$exe"; fi
exec "$exe" show_corridor.py "$@"
