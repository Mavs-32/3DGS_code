#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
test -d .runtime/go2_gs_image_nav || bash setup.sh
python -u trial_tags.py --workers 5
python -u trial_tags.py --goals 13 --profiles fixed --workers 4
python -u trial_tags.py --goals 20 --profiles high --workers 4
python -u trial_tags.py --groups CD --goals 20 --profiles fixed high vary --stress n1 n3 bias place joint --workers 5
