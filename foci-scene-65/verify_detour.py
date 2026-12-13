"""Check whether the straight route is blocked and FOCI's route clears it.

Uses projected 2.5D Gaussian centers. This is not a physical collision test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from foci.planners.clearance import check_center_clearance
from foci.utils.ply import extract_splat_data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene-dir', type=Path, default=Path('.'))
    a = p.parse_args()
    root = a.scene_dir.resolve()
    route = json.loads((root / 'route_demo.json').read_text())
    means, _, _, _ = extract_splat_data(str(root / 'projected_obstacle_full.ply'))
    start, goal = np.asarray(route['start']), np.asarray(route['goal'])
    vec = goal[:2] - start[:2]
    forward = np.r_[vec / np.linalg.norm(vec), 0.0]
    straight = start[None, :3] + np.linspace(0, 1, 2001)[:, None] * (goal[:3] - start[:3])
    centers = np.vstack([straight + d * forward for d in (-.196, 0, .196)])
    straight_min = float(cKDTree(means).query(centers, workers=-1)[0].min())
    optimized = check_center_clearance(np.asarray(route['control_points']), means,
                                        .196, .20671, 2001)
    result = {'straight_min_distance': straight_min,
              'optimized_min_distance': optimized['minimum_center_distance'],
              'required_distance': .20671,
              'straight_blocked': straight_min < .20671,
              'optimized_clears': optimized['passed']}
    print(json.dumps(result, indent=2))
    if not (result['straight_blocked'] and result['optimized_clears']):
        raise SystemExit('Detour test failed')


if __name__ == '__main__':
    main()
