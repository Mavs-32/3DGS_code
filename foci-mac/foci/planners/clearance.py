"""Sampled point-cloud clearance diagnostic for a three-sphere robot model."""

import numpy as np
from scipy.spatial import cKDTree

from foci.splines.bsplines import spline_eval


def check_center_clearance(control_points, obstacle_means, body_half_length=0.2,
                           body_radius=0.1, num_samples=401):
    """Check body spheres against every supplied Gaussian center.

    This is a discrete geometric diagnostic, not a physical collision
    certificate: Gaussian centers and covariances do not identify which
    splats are solid obstacles or which belong to the floor.
    """
    if body_half_length < 0 or body_radius <= 0 or num_samples < 2:
        raise ValueError("Invalid robot dimensions or sample count")
    curve = np.asarray(spline_eval(control_points, num_samples), dtype=float)
    xyz, yaw = curve[:, :3], curve[:, 3]
    direction = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))))
    centers = np.concatenate([xyz + offset * body_half_length * direction
                              for offset in (-1, 0, 1)])
    distances, _ = cKDTree(obstacle_means).query(centers)
    minimum = float(np.min(distances))
    return {
        "passed": bool(minimum >= body_radius),
        "minimum_center_distance": minimum,
        "required_center_distance": float(body_radius),
        "sampled_poses": int(num_samples),
        "body_half_length": float(body_half_length),
    }
