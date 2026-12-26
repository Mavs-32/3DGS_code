#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH="$PWD/.runtime" python -m unittest -v test_window test_fixed
python audit.py --replay
python snapshots.py
python report.py
if command -v node >/dev/null; then node verify_report.js; fi
