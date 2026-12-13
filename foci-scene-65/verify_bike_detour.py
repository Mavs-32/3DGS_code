"""Verify a bicycle detour against projected 2.5D Gaussian centers."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from foci.planners.clearance import check_center_clearance
from foci.utils.ply import extract_splat_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, default=Path("."))
    parser.add_argument("--bike-roi", nargs=4, type=float,
                        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                        help="Bicycle bounds in scene XY; defaults to route JSON metadata")
    args = parser.parse_args()
    root = args.scene_dir.resolve()
    route = json.loads((root / "route_demo.json").read_text())
    roi = args.bike_roi or route.get("bike_test", {}).get("bike_roi_xy")
    if roi is None:
        parser.error("Provide --bike-roi or bike_test.bike_roi_xy in route JSON")
    x_min, x_max, y_min, y_max = roi
    means, _, _, _ = extract_splat_data(str(root / "projected_obstacle_full.ply"))
    mask = ((means[:, 0] > x_min) & (means[:, 0] < x_max)
            & (means[:, 1] > y_min) & (means[:, 1] < y_max))
    bicycle = means[mask]
    if len(bicycle) == 0:
        raise SystemExit("No bicycle splats found in stored ROI")

    start, goal = np.asarray(route["start"]), np.asarray(route["goal"])
    direction = goal[:2] - start[:2]
    direction = np.r_[direction / np.linalg.norm(direction), 0.0]
    straight = start[None, :3] + np.linspace(0, 1, 2001)[:, None] * (goal[:3] - start[:3])
    half_length = 0.196
    radius = 0.20671
    centers = np.vstack([straight + d * direction for d in (-half_length, 0, half_length)])
    straight_bicycle = float(cKDTree(bicycle).query(centers, workers=-1)[0].min())
    route_bicycle = check_center_clearance(np.asarray(route["control_points"]), bicycle,
                                           half_length, radius, 2001)
    route_full = check_center_clearance(np.asarray(route["control_points"]), means,
                                       half_length, radius, 2001)
    result = {
        "straight_bicycle_distance": straight_bicycle,
        "route_bicycle_distance": route_bicycle["minimum_center_distance"],
        "route_full_scene_distance": route_full["minimum_center_distance"],
        "required_distance": radius,
        "bicycle_splats": int(mask.sum()),
        "no_via_point": route["via"] is None,
        "solver_success": route["solver_success"],
        "endpoint_valid": route["endpoint_valid"],
    }
    print(json.dumps(result, indent=2))
    if not (straight_bicycle < radius and route_bicycle["passed"]
            and route_full["passed"] and result["no_via_point"]
            and result["solver_success"] and result["endpoint_valid"]):
        raise SystemExit("Bicycle detour test failed")


if __name__ == "__main__":
    main()
