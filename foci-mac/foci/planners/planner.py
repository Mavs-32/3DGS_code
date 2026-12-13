import numpy as np
import matplotlib.pyplot as plt
import os
import casadi as cas

from foci.splines.bsplines import spline_eval, spline_eval_at_s
from foci.optim.initial_guess import linear_interpolation, astar_path_spline_fit 
from foci.convolution.gaussian_robot_warp import ConvolutionFunctorWarp
from foci.optim.solvers import create_solver

from scipy.spatial.transform import Rotation as R
from sklearn.preprocessing import normalize




class Planner():
    def __init__(self, obstacle_positions, obstacle_covs, robot_cov, num_control_points, num_samples, obstacle_colors = None, z_range=(0, 1), voxel_size=0.25, endpoint_mode="upstream", body_half_length=0.2, body_radius=0.1, waypoint_sample_index=None, astar_clearance_radius=None):

        self.num_control_points = num_control_points
        self.num_samples = num_samples
        self.obstacle_positions = obstacle_positions
        self.obstacle_covs = obstacle_covs
        self.robot_cov = robot_cov
        self.obstacle_colors = obstacle_colors
        self.z_range = z_range
        self.voxel_size = voxel_size
        self.endpoint_mode = endpoint_mode
        self.body_half_length = body_half_length
        self.body_radius = body_radius
        self.astar_clearance_radius = astar_clearance_radius
        if astar_clearance_radius is not None and astar_clearance_radius <= 0:
            raise ValueError("A* clearance radius must be positive")
        self.waypoint_sample_index = waypoint_sample_index
        if waypoint_sample_index is not None and endpoint_mode != "exact":
            raise ValueError("Waypoints require exact endpoint mode")
    

        # casadi function to convert form pose (x y z theta) to 3 positions
        pose = cas.MX.sym("pose", 4)
        theta = pose[3]
        middle = pose[:3]
        scale = body_half_length
        left = middle - cas.vertcat(cas.cos(theta)* scale, cas.sin(theta) * scale, 0)
        right = middle + cas.vertcat(cas.cos(theta) *scale, cas.sin(theta) * scale, 0)

        # Create casadi function
        self.kinematics = cas.Function("kinematics", [pose], [cas.horzcat(left, middle, right)])

        covs_sum = obstacle_covs + robot_cov 
        covs_det = np.zeros(len(covs_sum))
        covs_inv = np.zeros_like(covs_sum)
        for i in range(len(covs_sum)):
            covs_det[i] = np.linalg.det(covs_sum[i])
            covs_inv[i] = np.linalg.inv(covs_sum[i])

        self.solver, self.lbg, self.ubg, self.convolution_functor = create_solver(num_control_points, obstacle_positions, covs_det, covs_inv, self.kinematics, dim_control_points=3,num_body_parts=3, num_samples=num_samples, z_range=z_range, endpoint_mode=endpoint_mode, waypoint_sample_index=waypoint_sample_index)

    def plan(self,start_pos, end_pos, via_point=None):

        if (via_point is None) != (self.waypoint_sample_index is None):
            raise ValueError("Planner waypoint setting and via_point must match")

        seed_clearance = (self.astar_clearance_radius if self.astar_clearance_radius is not None
                          else self.body_half_length + self.body_radius)
        init_guess = astar_path_spline_fit(start_pos, end_pos, self.obstacle_positions, num_control_points=self.num_control_points, voxel_size=self.voxel_size, z_range=self.z_range, exact_endpoints=self.endpoint_mode == "exact", clearance_radius=seed_clearance if self.endpoint_mode == "exact" else 0.0, via_point=via_point)

        spline = spline_eval((init_guess.reshape(4, self.num_control_points)).T, self.num_samples)

        astar_length = 0
        for i in range(1, self.num_samples):
            astar_length += np.linalg.norm(spline[i,:3] - spline[i-1,:3])

        if self.endpoint_mode == "upstream":
            # Preserve upstream's bound update for a direct comparison with FOCI.
            self.ubg[-1] = astar_length * 1.0

        parameters = np.concatenate((start_pos, end_pos))
        if self.endpoint_mode == "exact":
            # Give a curved route time to satisfy the speed and acceleration limits.
            self.planned_duration = 1.5 * max(astar_length, np.linalg.norm(end_pos[:3] - start_pos[:3]))
            parameters = np.append(parameters, self.planned_duration)
            if via_point is not None:
                parameters = np.concatenate((parameters, np.asarray(via_point, dtype=float)[:3]))
        res = self.solver(x0 = init_guess, lbg = self.lbg, ubg = self.ubg, p = parameters)
        values = np.asarray(res["g"]).ravel()
        self.max_constraint_violation = float(max(
            0.0, np.max(np.asarray(self.lbg) - values),
            np.max(values - np.asarray(self.ubg)),
        ))
        self.control_points_opt = np.array(res['x']).reshape(4, self.num_control_points).T
        opt_curve = spline_eval(self.control_points_opt, self.num_samples)

        # vis = ViserVis()
        # vis.add_points(self.obstacle_positions, color = [0,0,1])    
        # vis.add_gaussians(self.obstacle_positions, self.obstacle_covs, self.obstacle_colors)
        # vis.add_curve(spline[:,:3], color = [1,0,0])
        # vis.add_gaussian_path(opt_curve, self.robot_cov ,self.kinematics,color = [0,1,0])
        # if vis.show() == 0:
        #     exit(0)

        # # export data for vis testing
        # os.makedirs("test_data", exist_ok=True)

        # np.save("test_data/obstacle_positions.npy", self.obstacle_positions)
        # np.save("test_data/obstacle_covs.npy", self.obstacle_covs)
        # np.save("test_data/spline.npy", spline[:,:3])
        # np.save("test_data/opt_curve.npy", opt_curve)
        # np.save("test_data/robot_cov.npy", self.robot_cov)
        # np.save("test_data/kinematics.npy", self.kinematics)
        # np.save("test_data/means.npy", opt_curve)
        # np.save("test_data/covs.npy", self.robot_cov)

        return opt_curve, spline

    def regularize(self,max_vel):
        vel_curve = spline_eval(self.control_points_opt, self.num_samples *30, derivate = 1) 
        max_ds = np.max(np.linalg.norm(vel_curve, axis = 1))
        self.a = max_vel / max_ds

    def evaluate_x(self,t):
        s = self.a * t
        return spline_eval_at_s(self.control_points_opt, s)


    def evaluate_dx(self,t):
        s = self.a * t
        return self.a * spline_eval_at_s(self.control_points_opt, s, derivate =1)

    def max_time(self):
        return (1/self.a) * (self.num_control_points-4)
