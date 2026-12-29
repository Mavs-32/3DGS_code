# Sourced by both 3DGS launchers. Keep the analytic test environment separate.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pkg=${GO2_NAV_HOME:-"$root/.runtime/go2_gs_image_nav"}
export PYTHONPATH="$root:$(dirname "$pkg")${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=glfw PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -f "$pkg/config/recommended_10_15.json" ]]; then
    echo "Missing runtime. Run bash setup.sh from new_image_nav or set GO2_NAV_HOME." >&2
    exit 1
fi
py=python3
if [[ -x "$root/.venv/bin/python" ]]; then py="$root/.venv/bin/python"
elif [[ -x "$pkg/.venv/bin/python" ]]; then py="$pkg/.venv/bin/python"
fi
