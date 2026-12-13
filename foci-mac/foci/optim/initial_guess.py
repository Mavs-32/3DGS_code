import os
import numpy as np
import casadi as cas
from scipy.spatial import cKDTree
from astar import AStar
from foci.splines.bsplines import spline_eval, basis_function_mat


class VoxelOccupancy:
    """Small, dependency-free occupancy grid for A* initialization."""

    def __init__(self, points, voxel_size, clearance_radius=0.0):
        self.voxel_size = voxel_size
        self.origin = np.min(points, axis=0) - voxel_size / 2
        cells = np.floor((points - self.origin) / voxel_size).astype(np.int64)
        self.cells = {tuple(cell) for cell in cells}
        self.clearance_radius = clearance_radius
        self.tree = cKDTree(points) if clearance_radius > 0 else None

    def contains(self, point):
        cell = np.floor((np.asarray(point) - self.origin) / self.voxel_size).astype(np.int64)
        return (tuple(cell) in self.cells or
                (self.tree is not None and self.tree.query(point)[0] < self.clearance_radius))

def linear_interpolation(start_point, end_point, n_control_points):
    """Return the control points of a linear interpolation between start and end point
    @args:
        start_point: np.array
        end_point: np.array
        n_control_points: int
    """
    control_points = np.zeros((n_control_points, start_point.shape[0]))
    for i in range(n_control_points):
        control_points[i] = start_point + i/(n_control_points - 1) * (end_point - start_point)
    return control_points

class BasicAStar(AStar):
    def __init__(self, bounds, occ_map, step_size = 1.0):
        self.bounds = bounds
        self.occ_map = occ_map
        self.step_size = step_size

    def neighbors(self, n):
        neighbors = []
        for dx in [-self.step_size, 0, self.step_size]:
            for dy in [-self.step_size, 0, self.step_size]:
                for dz in [-self.step_size, 0, self.step_size]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    x2 = n[0] + dx
                    y2 = n[1] + dy
                    z2 = n[2] + dz
                    if x2 < self.bounds[0][0] or x2 >= self.bounds[0][1]:
                        continue
                    if y2 < self.bounds[1][0] or y2 >= self.bounds[1][1]:
                        continue
                    if z2 < self.bounds[2][0] or z2 >= self.bounds[2][1]:
                        continue

                    if self.occ_map.contains((x2, y2, z2)):
                        continue
                    if self.occ_map.clearance_radius > 0 and self.occ_map.contains(
                        ((n[0] + x2) / 2, (n[1] + y2) / 2, (n[2] + z2) / 2)
                    ):
                        continue

                    neighbors.append((x2, y2, z2))
        
        return neighbors
                    


    def distance_between(self, n1, n2):
        return np.linalg.norm(np.array(n1) - np.array(n2))
            
    def heuristic_cost_estimate(self, current, goal):
        return np.linalg.norm(np.array(current) - np.array(goal))
    
    def is_goal_reached(self, current, goal):
        if np.linalg.norm(np.array(current) - np.array(goal)) >= 0.5:
            return False
        if self.occ_map.clearance_radius <= 0:
            return True
        return not self.occ_map.contains((np.asarray(current) + np.asarray(goal)) / 2)
    


def _fit_spline_with_exact_endpoints(path, start_pose, end_pose, num_control_points):
    """Least-squares B-spline seed whose evaluated endpoints equal the poses."""
    distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    if cumulative[-1] <= 0:
        raise ValueError("Start and goal must be distinct")
    sample_distances = np.linspace(0, cumulative[-1], max(3 * num_control_points, len(path)))
    xyz = np.column_stack([np.interp(sample_distances, cumulative, path[:, i]) for i in range(3)])
    yaw = np.interp(sample_distances, [0, cumulative[-1]], [start_pose[3], end_pose[3]])
    targets = np.column_stack((xyz, yaw))
    basis = basis_function_mat(
        np.linspace(0, num_control_points - 4, len(targets)),
        num_control_points, num_control_points - 4,
    )
    endpoint_basis = basis[[0, -1]]
    second_difference = np.diff(np.eye(num_control_points), n=2, axis=0)
    normal = basis.T @ basis + 1e-4 * (second_difference.T @ second_difference)
    kkt = np.block([
        [normal, endpoint_basis.T],
        [endpoint_basis, np.zeros((2, 2))],
    ])
    rhs = np.vstack((basis.T @ targets, np.stack((start_pose, end_pose))))
    controls = np.linalg.solve(kkt, rhs)[:num_control_points]
    return controls.T.flatten()


def astar_path_spline_fit(start_point, end_point, means, voxel_size = 1.0, num_control_points=20, z_range = None, exact_endpoints=False, clearance_radius=0.0, via_point=None):
    min_x = min(means[:,0].min(), start_point[0], end_point[0])
    max_x = max(means[:,0].max(), start_point[0], end_point[0])
    min_y = min(means[:,1].min(), start_point[1], end_point[1])
    max_y = max(means[:,1].max(), start_point[1], end_point[1]) 
    min_z = min(means[:,2].min(), start_point[2], end_point[2])
    max_z = max(means[:,2].max(), start_point[2], end_point[2])

    start_pose = np.asarray(start_point, dtype=float)
    end_pose = np.asarray(end_point, dtype=float)
    start_point = start_pose[:3]
    end_point = end_pose[:3]

    spread_x = max_x - min_x
    spread_y = max_y - min_y
    spread_z = max_z - min_z

    bounds = [[min_x - 0.2 * spread_x, max_x + 0.2 * spread_x], [min_y - 0.2 * spread_y, max_y + 0.2 * spread_y], [min_z - 0.2 * spread_z, max_z + 0.2 * spread_z]]
    if z_range is not None:
        bounds[2] = [z_range[0], z_range[1]] 

    voxel_grid = VoxelOccupancy(means, voxel_size, clearance_radius=clearance_radius)

    astar_path_finder = BasicAStar(bounds, voxel_grid, step_size=voxel_size)

    start = (start_point[0], start_point[1], start_point[2])
    end = (end_point[0], end_point[1], end_point[2])
    if via_point is None:
        path = astar_path_finder.astar(start, end)
        if path is None:
            raise ValueError("No path found")
        path = list(path)
    else:
        via = tuple(np.asarray(via_point, dtype=float)[:3])
        if voxel_grid.contains(via):
            raise ValueError("Waypoint is occupied")
        first = astar_path_finder.astar(start, via)
        second = astar_path_finder.astar(via, end)
        if first is None or second is None:
            raise ValueError("No path through waypoint")
        path = list(first) + [via] + list(second)[1:]

    path_arr = np.array(path)
    if exact_endpoints:
        if np.linalg.norm(path_arr[-1] - end_point) > 0:
            path_arr = np.vstack((path_arr, end_point))
        return _fit_spline_with_exact_endpoints(path_arr, start_pose, end_pose, num_control_points)

    num_samples = len(path_arr)
    control_points = cas.SX.sym('control_points', num_control_points, 3)
    dec_vars = cas.vertcat(cas.vec(control_points))

    curve = spline_eval(control_points, num_samples)

    fitting_cost = 0
    #define the cost function
    for i in range(num_samples):
        fitting_cost += (curve[i, 0].T - path_arr[i,0])**2 + (curve[i, 1].T - path_arr[i,1])**2 + (curve[i, 2].T - path_arr[i,2])**2

    cost = fitting_cost 
    # define constraints same as cost
    cons = cas.SX([])
    lbg = []
    ubg = []
    # constrain start and end points
    for i in range(3):
        cons = cas.vertcat(cons, curve[0,i])
        lbg = np.concatenate((lbg, [path_arr[0,i] -0.005]))
        ubg = np.concatenate((ubg, [path_arr[0,i] + 0.005]))

    for i in range(3):
        cons = cas.vertcat(cons, curve[-1,i])
        lbg = np.concatenate((lbg, [path_arr[-1,i] -0.005]))
        ubg = np.concatenate((ubg, [path_arr[-1,i] +0.005]))


    ipop_options = {"ipopt.print_level": 0,
                     "ipopt.max_iter": 200, 
                     "ipopt.tol": 1e-3, 
                     "print_time": 0, 
                     "ipopt.acceptable_tol": 1e-3, 
                     "ipopt.acceptable_obj_change_tol": 1e-3, 
                     "ipopt.hessian_approximation": "limited-memory", 
                     "ipopt.mu_strategy": "adaptive", 
                     "ipopt.linear_solver": os.environ.get("FOCI_IPOPT_LINEAR_SOLVER", "mumps")}

    # define solver
    nlp = {'x': dec_vars, 'f': cost, 'g': cons}
    solver = cas.nlpsol('solver', 'ipopt', nlp, ipop_options)

    control_points_init = np.zeros((num_control_points, 3,1))
    sol = solver(lbg=lbg, ubg=ubg, x0=control_points_init.flatten())

    control_points_opt = np.array(sol['x']).reshape(3,num_control_points).T
    
    # a zero row to make it 4D
    control_points_opt = np.concatenate((control_points_opt, np.zeros((num_control_points,1))), axis = 1).T
    

    return control_points_opt.flatten()
