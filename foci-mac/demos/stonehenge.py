"""FOCI's upstream Stonehenge demo with optional headless result export."""

import argparse
import json
from pathlib import Path

import numpy as np

from foci.planners.planner import Planner
from foci.planners.clearance import check_center_clearance
from foci.utils.ply import extract_splat_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", type=Path, default=Path(__file__).parent / "data/stonehenge.ply")
    parser.add_argument("--headless", action="store_true", help="Save results without starting the Viser viewer")
    parser.add_argument("--max-routes", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--output", type=Path, default=Path("trajs/stonehenge_mac.json"))
    parser.add_argument("--endpoint-mode", choices=("upstream", "exact"), default="upstream")
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--body-half-length", type=float, default=0.2)
    parser.add_argument("--body-radius", type=float, default=0.1)
    parser.add_argument("--clearance-samples", type=int, default=401)
    args = parser.parse_args()
    if args.num_samples < 2 or args.body_half_length < 0 or args.body_radius <= 0 or args.clearance_samples < 2:
        parser.error("Invalid sample count or robot dimensions")

    if args.ply.stat().st_size < 1000:
        parser.error(f"{args.ply} is a Git LFS pointer. Download the actual Stonehenge PLY first.")
    means, covs, colors, opacities = extract_splat_data(str(args.ply))

    # These scene-specific settings match upstream demos/stonehenge.py.
    means = 20 * means
    covs = 20**2 * covs
    radius = max(np.linalg.norm(means, axis=1)) * 1.02
    robot_cov = np.eye(3) * 0.01
    planner = Planner(means, covs, robot_cov, num_control_points=10,
                      num_samples=args.num_samples, endpoint_mode=args.endpoint_mode,
                      body_half_length=args.body_half_length, body_radius=args.body_radius)

    points = []
    for i in range(12):
        theta = i * 2 * np.pi / 12
        points.append([radius * np.cos(theta), radius * np.sin(theta), 0.5, np.pi / 2])

    solutions = []
    routes = []
    for i in range(args.max_routes):
        start_point = np.asarray(points[i])
        end_point = np.asarray(points[i + 6])
        opt_curve, astar = planner.plan(start_point, end_point)
        stats = planner.solver.stats()
        start_position_error = float(np.linalg.norm(opt_curve[0, :3] - start_point[:3]))
        goal_position_error = float(np.linalg.norm(opt_curve[-1, :3] - end_point[:3]))
        start_yaw_error = float(abs(np.arctan2(np.sin(opt_curve[0, 3] - start_point[3]), np.cos(opt_curve[0, 3] - start_point[3]))))
        goal_yaw_error = float(abs(np.arctan2(np.sin(opt_curve[-1, 3] - end_point[3]), np.cos(opt_curve[-1, 3] - end_point[3]))))
        endpoint_valid = (start_position_error <= 0.05 and goal_position_error <= 0.05
                          and start_yaw_error <= 0.1 and goal_yaw_error <= 0.1)
        clearance = check_center_clearance(planner.control_points_opt, means,
                                           body_half_length=args.body_half_length,
                                           body_radius=args.body_radius,
                                           num_samples=args.clearance_samples)
        diagnostic_passed = bool(stats.get("success", False) and endpoint_valid and clearance["passed"])
        print(f"Route {i}: {stats.get('return_status')}; start position error {start_position_error:.3f}; goal position error {goal_position_error:.3f}; goal yaw error {goal_yaw_error:.3f} rad; sampled clearance {clearance['minimum_center_distance']:.3f}", flush=True)
        routes.append({
            "index": i,
            "solver_status": stats.get("return_status"),
            "solver_iterations": stats.get("iter_count"),
            "max_constraint_violation": planner.max_constraint_violation,
            "solver_success": bool(stats.get("success", False)),
            "endpoint_valid": endpoint_valid,
            "collision_validated": False,
            "clearance_check": clearance,
            "diagnostic_passed": diagnostic_passed,
            "planned_duration": getattr(planner, "planned_duration", None),
            "start": start_point.tolist(),
            "goal": end_point.tolist(),
            "start_position_error": start_position_error,
            "goal_position_error": goal_position_error,
            "start_yaw_error_rad": start_yaw_error,
            "goal_yaw_error_rad": goal_yaw_error,
            "trajectory": opt_curve.tolist(),
            "control_points": planner.control_points_opt.tolist(),
            "initial_trajectory": astar.tolist(),
        })
        solutions.append((opt_curve, astar))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "ply": str(args.ply.resolve()),
        "gaussians_used": len(means),
        "scene_scale": 20,
        "num_control_points": 10,
        "endpoint_mode": args.endpoint_mode,
        "num_samples": args.num_samples,
        "routes": routes,
    }, indent=2))
    print(f"Saved: {args.output.resolve()}")

    if not args.headless:
        from foci.visualisation.vis_utils import ViserVis

        vis = ViserVis()
        vis.add_gaussians(means, covs, color=colors, opacity=opacities)
        vis.add_points(np.array(points)[:, :3], color=(255, 0, 0))
        for i, (opt_curve, astar) in enumerate(solutions):
            vis.add_curve(astar[:, :3], color=(0, 255, 0), name=f"astar_{i}")
            vis.add_gaussian_path(opt_curve, robot_cov, planner.kinematics, color=(0, 255, 0), name=f"opt_curve_{i}")
        vis.show()


if __name__ == "__main__":
    main()
