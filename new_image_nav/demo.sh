#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./demo_env.sh
exec "$py" demo.py "$@"
