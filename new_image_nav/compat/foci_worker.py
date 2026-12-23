"""One exact-endpoint FOCI solve, isolated in the existing foci-mac environment."""
import json
import sys
import numpy as np
from foci.planners.planner import Planner
from foci.optim.initial_guess import _fit_spline_with_exact_endpoints
from foci.splines.bsplines import spline_eval


def solve(data):
    xy = np.asarray(data['seed'],float)
    xyz = np.column_stack((xy,np.zeros(len(xy))))
    length = np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
    n = min(24,max(9,5+int(np.ceil(length/.7))))
    last = xy[-1]-xy[np.flatnonzero(np.linalg.norm(xy-xy[-1],axis=1)>.15)[-1]]
    yaw = data['yaw']
    end_yaw = yaw + (np.arctan2(last[1],last[0])-yaw+np.pi)%(2*np.pi)-np.pi
    start, goal = np.r_[xyz[0],yaw], np.r_[xyz[-1],end_yaw]
    boundary = np.asarray(data['boundary'], float)
    means = np.column_stack((boundary,np.zeros(len(boundary))))
    covs = np.tile(np.eye(3)*(data['cell']*.5)**2,(len(means),1,1))
    # Three body centers on the Go2 longitudinal axis. Keep the floor plane fixed
    # to numerical tolerance. The caller separately checks the actual XY footprint.
    planner = Planner(means,covs,np.eye(3)*.047**2,n,max(48,int(length/.10)),
                      z_range=(-.001,.001),endpoint_mode='exact',
                      body_half_length=.18,body_radius=.20)
    # Use the same exact-mode Ipopt problem as Planner.plan, substituting the
    # map's clearance-aware Dijkstra seed for the independent voxel A* search.
    guess = _fit_spline_with_exact_endpoints(xyz,start,goal,n)
    params = np.r_[start,goal,max(2.5,1.65*length)]
    res = planner.solver(x0=guess,lbg=planner.lbg,ubg=planner.ubg,p=params)
    stats = planner.solver.stats()
    if not stats['success']:
        raise ValueError(stats['return_status'])
    g = np.asarray(res['g']).ravel()
    violation = max(np.max(planner.lbg-g),np.max(g-planner.ubg))
    if not np.isfinite(violation) or violation>.01:
        raise ValueError('FOCI constraints violated')
    ctrl = np.array(res['x']).reshape(4,n).T
    curve = np.asarray(spline_eval(ctrl,max(101,int(length/.02)+1)))
    if not np.isfinite(curve).all() or np.max(np.abs(curve[:,2]))>.002:
        raise ValueError('FOCI left the floor')
    return dict(xy=curve[:,:2].tolist(),solver=stats['return_status'],iterations=stats['iter_count'])


if __name__ == '__main__':
    print('FOCI_RESULT '+json.dumps(solve(json.load(sys.stdin)),allow_nan=False),flush=True)
