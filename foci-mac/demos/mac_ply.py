"""Run one FOCI planning case from a Gaussian-splat PLY on Apple Silicon."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from foci.planners.planner import Planner
from foci.planners.clearance import check_center_clearance
from foci.utils.ply import extract_splat_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, required=True, help="OpenSplat/3DGS PLY file")
    parser.add_argument("--start", nargs=4, type=float, metavar=("X", "Y", "Z", "YAW"))
    parser.add_argument("--goal", nargs=4, type=float, metavar=("X", "Y", "Z", "YAW"))
    parser.add_argument("--via", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Require trajectory to pass this waypoint near its midpoint")
    parser.add_argument("--z-range", nargs=2, type=float, metavar=("MIN", "MAX"))
    parser.add_argument("--max-gaussians", type=int, default=0, help="0 uses every Gaussian; reduced sets are only for feasibility tests")
    parser.add_argument("--scene-scale", type=float, default=1.0, help="Scale Gaussian positions and covariances; upstream Stonehenge demo uses 20")
    parser.add_argument("--num-samples", type=int, default=40, help="Upstream stonehenge demo uses 40")
    parser.add_argument("--num-control-points", type=int, default=10, help="Upstream stonehenge demo uses 10")
    parser.add_argument("--voxel-size", type=float, default=0.25, help="Upstream Planner uses 0.25")
    parser.add_argument("--robot-std", type=float, default=0.1, help="Standard deviation of each robot Gaussian in scene units")
    parser.add_argument("--body-half-length", type=float, default=0.2, help="Distance from body center to front/rear model centers")
    parser.add_argument("--body-radius", type=float, default=0.1, help="Minimum distance from any model center to a Gaussian center")
    parser.add_argument("--astar-clearance-radius", type=float, help="Optional A* seed clearance; final three-sphere route still needs a dense clearance check")
    parser.add_argument("--clearance-samples", type=int, default=401, help="Dense samples for the point-cloud clearance check")
    parser.add_argument("--endpoint-mode", choices=("upstream", "exact"), default="upstream", help="Use original soft goal or require exact start/goal poses")
    parser.add_argument("--position-tolerance", type=float, default=0.05, help="Maximum start/goal position error in scene units")
    parser.add_argument("--yaw-tolerance", type=float, default=0.1, help="Maximum start/goal yaw error in radians")
    parser.add_argument("--output", type=Path, default=Path("trajs/mac_ply.json"))
    parser.add_argument("--viewer", action="store_true", help="Open a viser server at http://localhost:8080")
    args = parser.parse_args()
    if args.position_tolerance < 0 or args.yaw_tolerance < 0:
        parser.error("Endpoint tolerances must be nonnegative")
    if args.body_half_length < 0 or args.body_radius <= 0 or args.clearance_samples < 2:
        parser.error("Robot dimensions and clearance samples must be positive")
    if args.astar_clearance_radius is not None and args.astar_clearance_radius <= 0:
        parser.error("A* clearance radius must be positive")
    if args.via and args.endpoint_mode != "exact":
        parser.error("--via requires --endpoint-mode exact")

    means, covs, colors, opacities = extract_splat_data(str(args.ply))
    if args.scene_scale <= 0:
        parser.error("--scene-scale must be positive")
    means = args.scene_scale * means
    covs = args.scene_scale**2 * covs
    full_means = means
    total = len(means)
    minimum, maximum = means.min(axis=0), means.max(axis=0)
    if args.max_gaussians > 0 and total > args.max_gaussians:
        indices = np.random.default_rng(0).choice(total, args.max_gaussians, replace=False)
        means, covs, colors, opacities = (array[indices] for array in (means, covs, colors, opacities))
        print(f"Using {len(means)}/{total} Gaussians for a feasibility test. This is not a safety-validated map.")

    middle = (minimum + maximum) / 2
    margin = max(args.voxel_size * 2, (maximum[0] - minimum[0]) * 0.1)
    default_y = minimum[1] - margin
    start = np.asarray(args.start if args.start else [minimum[0] - margin, default_y, middle[2], 0.0], dtype=float)
    goal = np.asarray(args.goal if args.goal else [maximum[0] + margin, default_y, middle[2], 0.0], dtype=float)
    z_range = tuple(args.z_range) if args.z_range else (min(start[2], goal[2]) - args.voxel_size, max(start[2], goal[2]) + args.voxel_size)
    if not z_range[0] < min(start[2], goal[2]) or not z_range[1] > max(start[2], goal[2]):
        parser.error("--z-range must strictly include both start and goal heights")

    print(f"Start: {start}; goal: {goal}; z range: {z_range}")
    print(f"Device: {os.environ.get('FOCI_WARP_DEVICE', 'automatic')}; Gaussian count: {len(means)}")
    robot_cov = np.eye(3) * args.robot_std**2
    t0 = time.perf_counter()
    planner = Planner(means, covs, robot_cov, args.num_control_points, args.num_samples, z_range=z_range, voxel_size=args.voxel_size, endpoint_mode=args.endpoint_mode, body_half_length=args.body_half_length, body_radius=args.body_radius, waypoint_sample_index=args.num_samples // 2 if args.via else None, astar_clearance_radius=args.astar_clearance_radius)
    print(f"Solver setup: {time.perf_counter() - t0:.2f}s")
    t1 = time.perf_counter()
    curve, initial_curve = planner.plan(start, goal, via_point=args.via)
    elapsed = time.perf_counter() - t1
    print(f"Planning: {elapsed:.2f}s; solver status: {planner.solver.stats().get('return_status')}")
    solver_success = bool(planner.solver.stats().get("success", False))
    start_position_error = float(np.linalg.norm(curve[0, :3] - start[:3]))
    goal_position_error = float(np.linalg.norm(curve[-1, :3] - goal[:3]))
    start_yaw_error = float(abs(np.arctan2(np.sin(curve[0, 3] - start[3]), np.cos(curve[0, 3] - start[3]))))
    goal_yaw_error = float(abs(np.arctan2(np.sin(curve[-1, 3] - goal[3]), np.cos(curve[-1, 3] - goal[3]))))
    print(f"Start position error: {start_position_error:.3f}; goal position error: {goal_position_error:.3f} scene units; goal yaw error: {goal_yaw_error:.3f} rad")
    endpoint_valid = (start_position_error <= args.position_tolerance and goal_position_error <= args.position_tolerance
                      and start_yaw_error <= args.yaw_tolerance and goal_yaw_error <= args.yaw_tolerance)
    clearance = check_center_clearance(planner.control_points_opt, full_means,
                                       args.body_half_length, args.body_radius,
                                       args.clearance_samples)
    diagnostic_passed = bool(solver_success and endpoint_valid and clearance["passed"])
    print(f"Sampled point-cloud clearance: {clearance['minimum_center_distance']:.3f} (required {args.body_radius:.3f})")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "ply": str(args.ply.resolve()),
        "gaussians_used": len(means),
        "gaussians_total": total,
        "scene_scale": args.scene_scale,
        "num_control_points": args.num_control_points,
        "num_samples": args.num_samples,
        "voxel_size": args.voxel_size,
        "astar_clearance_radius": args.astar_clearance_radius,
        "endpoint_mode": args.endpoint_mode,
        "start": start.tolist(),
        "goal": goal.tolist(),
        "via": args.via,
        "z_range": z_range,
        "seconds": elapsed,
        "solver_status": planner.solver.stats().get("return_status"),
        "solver_iterations": planner.solver.stats().get("iter_count"),
        "max_constraint_violation": planner.max_constraint_violation,
        "solver_success": solver_success,
        "endpoint_valid": endpoint_valid,
        "collision_validated": False,
        "clearance_check": clearance,
        "diagnostic_passed": diagnostic_passed,
        "planned_duration": getattr(planner, "planned_duration", None),
        "position_tolerance": args.position_tolerance,
        "yaw_tolerance": args.yaw_tolerance,
        "start_position_error": start_position_error,
        "goal_position_error": goal_position_error,
        "start_yaw_error_rad": start_yaw_error,
        "goal_yaw_error_rad": goal_yaw_error,
        "trajectory": curve.tolist(),
        "control_points": planner.control_points_opt.tolist(),
        "initial_trajectory": initial_curve.tolist(),
    }, indent=2))
    print(f"Saved: {args.output.resolve()}")
    if not diagnostic_passed:
        raise RuntimeError("Trajectory rejected: solver, endpoints, or sampled point-cloud clearance failed. Saved coordinates are a diagnostic candidate, not a valid route.")
    print("Endpoint and sampled point-cloud checks passed. Physical collision safety is not certified.")
    if args.viewer:
        from foci.visualisation.vis_utils import ViserVis

        vis = ViserVis()
        vis.add_gaussians(means, covs, color=colors, opacity=opacities)
        vis.add_points(np.stack((start[:3], goal[:3])), color=(255, 0, 0))
        vis.add_curve(initial_curve[:, :3], color=(0, 180, 0), name="A-star initialization")
        vis.add_curve(curve[:, :3], color=(0, 80, 255), name="Optimized trajectory")
        print("View at http://localhost:8080; press Ctrl+C to stop")
        try:
            vis.show()
        except KeyboardInterrupt:
            vis.server.stop()


if __name__ == "__main__":
    main()
