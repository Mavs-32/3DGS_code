#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.runtime"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ! -f .runtime/go2_gs_image_nav/config/recommended_10_15.json ]]; then
    echo "Run bash setup.sh first." >&2
    exit 1
fi
case "${1:-}" in
  test) exec python -m unittest discover -v ;;
  train) exec python fit_noise.py ;;
  scan) shift; exec python trial.py "$@" ;;
  verify) python replay_commands.py && python stats.py ;;
  *) exec python walk.py "$@" ;;
esac
