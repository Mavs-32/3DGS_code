# FOCI on Apple Silicon (CPU prototype)

This adaptation runs the FOCI optimizer on an Apple Silicon Mac using NVIDIA Warp's CPU backend and CasADi/Ipopt's bundled MUMPS linear solver. It does not require CUDA, Docker, or an MA27 licence. The original NVIDIA CUDA and MA27 workflow remains available through `FOCI_WARP_DEVICE` and `FOCI_IPOPT_LINEAR_SOLVER` if installed.

## Install

Python 3.11 and `uv` are recommended. From this repository:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .
```

Open3D is needed only for the legacy viewer and can be installed with `uv pip install --python .venv/bin/python -e '.[legacy-viewer]'`. The new PLY demo uses Viser.

## Quick test with an OpenSplat PLY

```bash
.venv/bin/python demos/mac_ply.py --ply ../banana_splat.ply --endpoint-mode exact --viewer
```

The script loads the Gaussian positions, covariance, color, and opacity from the PLY; chooses a simple demonstration route outside the splat bounding box; optimizes a trajectory; saves `trajs/mac_ply.json`; and serves a viewer at <http://localhost:8080>. Press Ctrl+C to stop the viewer. The default route is only a pipeline check. Its defaults match the upstream Stonehenge demo's 10 control points and 40 trajectory samples, and the upstream planner's 0.25 voxel size. `--endpoint-mode exact` constrains both full endpoint poses, makes A* avoid Gaussian centers by the body half-length plus radius, fits an endpoint-exact B-spline seed, and sets the motion duration from the detour length. The upstream mode remains the default for comparisons. The JSON includes a sampled point-cloud clearance check against the full PLY, even when optimization uses `--max-gaussians`.

To reproduce the upstream Stonehenge setup (six opposite point pairs, scene scale 20, robot covariance 0.01, 10 control points, 40 samples), download the actual Git LFS `demos/data/stonehenge.ply`, then run:

```bash
.venv/bin/python demos/stonehenge.py --headless
```

This writes `trajs/stonehenge_mac.json` with each route's solver status and endpoint errors. Omit `--headless` to start the Viser viewer. The command reports an error if `stonehenge.ply` is still a small Git LFS pointer.

To check the endpoint-constrained Stonehenge routes with denser optimizer sampling:

```bash
.venv/bin/python demos/stonehenge.py --headless --endpoint-mode exact --num-samples 80 --output trajs/stonehenge_exact_80.json
```

Each route reports `diagnostic_passed` only when Ipopt succeeds, both endpoints satisfy the default tolerances, and 401 samples of the three-sphere body stay at least `--body-radius` (default 0.1 scene units) from every Gaussian center. This center-distance check is a coarse diagnostic, not a physical collision certificate.

For a chosen route, pass scene coordinates as `x y z yaw` and a height interval containing both endpoints:

```bash
FOCI_IPOPT_MAX_ITER=2000 .venv/bin/python demos/mac_ply.py \
  --ply ../banana_splat.ply \
  --start -8 -3 -2 0 --goal -0.5 -3 -2 0 \
  --z-range -2.5 -1.5 --endpoint-mode exact --viewer
```

Coordinates and robot standard deviation use the same units as the input PLY. The upstream Stonehenge demo scales its specific scene by 20; pass `--scene-scale 20` only when the matching start, goal, and height coordinates are also in scaled units. `--max-gaussians N` randomly keeps N splats for a speed check; it must not be used to claim collision safety. Independently check the full continuous path against the full scene.

## Scope and limitations

- This is a native CPU port of the planning demo. Warp on macOS does not accelerate these kernels on Apple GPU/MPS.
- Upstream FOCI's obstacle and goal terms are soft costs. A converged optimizer can still produce a path through an object or stop short of the target. `demos/mac_ply.py` rejects a candidate if the solver fails, an endpoint exceeds tolerance, or the sampled point-cloud clearance check fails. It saves the candidate JSON for diagnosis before exiting with an error.
- `--endpoint-mode exact` enforces start and goal position and yaw. It can fail to converge on difficult routes; the script then rejects the candidate rather than presenting it as a valid route. The point-cloud clearance check uses three body spheres with configurable half-length and radius. It samples a finite number of poses and checks distances to Gaussian *centers* only. It does not classify solid obstacles versus floor, account for full Gaussian extent, or certify continuous robot collision safety. The JSON explicitly records `collision_validated: false`.
- The demo plans in a 3D height interval. Ground contact, traversable floor estimation, quadruped body size, and execution control still need to be added for a robot-dog navigation task.
- The original `demos/data/stonehenge.ply` is stored with Git LFS. The quick test uses your own OpenSplat PLY instead.

## Changes from upstream

- Warp selects CPU automatically when CUDA is unavailable; set `FOCI_WARP_DEVICE=cpu` to force CPU.
- Ipopt uses `mumps` by default; set `FOCI_IPOPT_LINEAR_SOLVER=ma27` if MA27 is installed.
- The A* seed uses a NumPy occupancy grid rather than Open3D, and the Mac CasADi map uses serial execution.
- The default optimizer keeps upstream's soft goal term, approximate initial pose constraint, and final bound update for a direct comparison. The optional exact mode adds hard endpoint constraints, fits a B-spline seed to the full A* route with exact endpoints, sets a motion duration from that route's length, and avoids the upstream final bound update. `demos/mac_ply.py` and `demos/stonehenge.py` report endpoint errors and sampled center clearance explicitly, since solver success alone does not confirm arrival or geometric separation.
- Viser calls were updated for its current scene API.
