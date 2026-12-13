"""Persistent FOCI CPU planner for the interactive scene 65 demo.

One JSON request per stdin line; one JSON reply per stdout line. Diagnostic
prints from Warp/Ipopt go to stderr so the protocol remains machine-readable.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENE_DIR = Path(os.environ.get("FOCI_SCENE_DIR", HERE))
FOCI_ROOT = Path(os.environ.get("FOCI_ROOT", HERE.parent / "foci-mac"))
sys.path.insert(0, str(FOCI_ROOT))
os.environ.setdefault("FOCI_WARP_DEVICE", "cpu")
os.environ.setdefault("WARP_CACHE_PATH", str(Path(os.environ.get("TMPDIR", "/private/tmp")) / "foci_warp_cache"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/private/tmp")) / "foci_mpl_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(os.environ.get("TMPDIR", "/private/tmp")) / "foci_xdg_cache"))

protocol = sys.stdout
with contextlib.redirect_stdout(sys.stderr):
    from foci.planners.planner import Planner
    from foci.planners.clearance import check_center_clearance
    from foci.utils.ply import extract_splat_data
    means_static, covs_static, _, _ = extract_splat_data(str(SCENE_DIR / "projected_obstacle_voxel_0p1.ply"))

ROBOT_STD = .10335
BODY_HALF_LENGTH = .196
BODY_RADIUS = .394
OBSTACLE_GRID_STEP = .10


def obstacle_gaussians(obstacles: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    points = []
    for obstacle in obstacles:
        x, y = map(float, obstacle["center"])
        radius = float(obstacle["radius"])
        # Filled disc plus the interactive planner's extra 0.10 buffer.
        # Go2 body clearance is handled by the FOCI radius below.
        effective = radius + .10
        coordinates = np.arange(-effective, effective + .01, OBSTACLE_GRID_STEP)
        for dx in coordinates:
            for dy in coordinates:
                if dx * dx + dy * dy <= effective * effective:
                    points.append((x + dx, y + dy, -.85))
    if not points:
        return np.empty((0, 3)), np.empty((0, 3, 3))
    centers = np.asarray(points, dtype=float)
    covariance = np.tile(np.eye(3) * .035**2, (len(points), 1, 1))
    return centers, covariance


def solve(request: dict) -> dict:
    start = np.asarray(request["start"], dtype=float)
    goal = np.asarray(request["goal"], dtype=float)
    if start.shape != (4,) or goal.shape != (4,) or not np.isfinite(start).all() or not np.isfinite(goal).all():
        raise ValueError("FOCI requires finite [x,y,z,yaw] start and goal poses")
    waypoints = np.asarray(request.get("waypoints", []), dtype=float).reshape(-1, 3)
    if len(waypoints) > 3 or not np.isfinite(waypoints).all():
        raise ValueError("Provide at most three finite waypoints")
    added_means, added_covs = obstacle_gaussians(request.get("obstacles", []))
    means = np.concatenate((means_static, added_means))
    covs = np.concatenate((covs_static, added_covs))
    began = time.perf_counter()
    segments = []
    statuses = []
    clearances = []
    with contextlib.redirect_stdout(sys.stderr):
        if len(waypoints) <= 1:
            pairs = [(start, goal, waypoints[0] if len(waypoints) else None)]
        else:
            xy = np.vstack((start[:2], waypoints[:, :2], goal[:2]))
            poses = [start]
            for i, point in enumerate(waypoints, 1):
                direction = xy[i + 1] - xy[i - 1]
                yaw = float(np.arctan2(direction[1], direction[0]))
                poses.append(np.r_[point, yaw])
            poses.append(goal)
            pairs = [(poses[i], poses[i + 1], None) for i in range(len(poses) - 1)]
        for segment_start, segment_goal, via in pairs:
            planner = Planner(means, covs, np.eye(3) * ROBOT_STD**2,
                              num_control_points=10, num_samples=80,
                              z_range=(-.95, -.75), voxel_size=.25,
                              endpoint_mode="exact", body_half_length=BODY_HALF_LENGTH,
                              body_radius=BODY_RADIUS, astar_clearance_radius=BODY_RADIUS,
                              waypoint_sample_index=40 if via is not None else None)
            curve, _ = planner.plan(segment_start, segment_goal, via_point=via)
            segments.append(curve if not segments else curve[1:])
            statuses.append(planner.solver.stats())
            clearances.append(check_center_clearance(planner.control_points_opt, means,
                                                     BODY_HALF_LENGTH, BODY_RADIUS, 401))
    trajectory = np.vstack(segments)
    if len(waypoints) == 1:
        waypoint_indices = [40]
    elif len(waypoints) > 1:
        waypoint_indices = [79 * i for i in range(1, len(waypoints) + 1)]
    else:
        waypoint_indices = []
    start_err = float(np.linalg.norm(trajectory[0, :3] - start[:3]))
    goal_err = float(np.linalg.norm(trajectory[-1, :3] - goal[:3]))
    start_yaw_err = float(abs(np.arctan2(np.sin(trajectory[0, 3] - start[3]),
                                        np.cos(trajectory[0, 3] - start[3]))))
    goal_yaw_err = float(abs(np.arctan2(np.sin(trajectory[-1, 3] - goal[3]),
                                       np.cos(trajectory[-1, 3] - goal[3]))))
    waypoint_error = max((float(np.linalg.norm(trajectory[index, :3] - point))
                          for index, point in zip(waypoint_indices, waypoints)), default=0.0)
    accepted = (all(bool(s.get("success")) for s in statuses) and start_err <= .05 and goal_err <= .05
                and start_yaw_err <= .1 and goal_yaw_err <= .1 and waypoint_error <= .05
                and all(c["passed"] for c in clearances))
    return {"accepted": accepted, "trajectory": trajectory.tolist() if accepted else None,
            "seconds": round(time.perf_counter() - began, 3),
            "solver_status": ", ".join(str(s.get("return_status")) for s in statuses),
            "solver_success": all(bool(s.get("success")) for s in statuses),
            "minimum_center_distance": min(c["minimum_center_distance"] for c in clearances),
            "waypoint_error": waypoint_error, "segments": len(segments),
            "waypoint_indices": waypoint_indices,
            "start_position_error": start_err, "goal_position_error": goal_err,
            "start_yaw_error": start_yaw_err, "goal_yaw_error": goal_yaw_err,
            "added_gaussians": len(added_means)}


def reply(value: dict):
    print(json.dumps(value, ensure_ascii=False), file=protocol, flush=True)


reply({"ready": True, "static_gaussians": len(means_static)})
for line in sys.stdin:
    request = None
    try:
        request = json.loads(line)
        result = solve(request)
        reply({"request_id": request.get("request_id"), **result})
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        reply({"request_id": request.get("request_id") if isinstance(request, dict) else None,
               "accepted": False, "error": str(exc)})
