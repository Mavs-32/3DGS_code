"""Replan from a corrected estimated pose. Never read MuJoCo ground truth."""
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]


def project(route, point):
    delta = np.diff(route,axis=0)
    squared = (delta*delta).sum(axis=1)
    t = np.clip(((point-route[:-1])*delta).sum(axis=1)/np.maximum(squared,1e-12),0,1)
    distance = np.linalg.norm(point-(route[:-1]+t[:,None]*delta),axis=1)
    i = int(np.argmin(distance))
    return float(distance[i]),i


def optimize(grid, seed, yaw, timeout):
    root = Path(os.environ.get('FOCI_ROOT',ROOT.parent.parent/'foci-mac')).expanduser().resolve()
    python = os.environ.get('FOCI_PYTHON',str(root/'.venv/bin/python'))
    # Surface of occupied and unobserved cells, before robot inflation.
    open_mask = grid.floor & ~grid.obstacles
    edge = binary_dilation(open_mask) & ~open_mask
    xy = grid.world(np.argwhere(edge))
    xy = xy[cKDTree(seed).query(xy)[0] < 1.35]
    if not len(xy):
        raise ValueError('no local map boundary')
    request = dict(seed=seed.tolist(),yaw=float(yaw),boundary=xy.tolist(),cell=grid.config.resolution_m)
    env = dict(os.environ,PYTHONPATH=str(root),FOCI_WARP_DEVICE='cpu',MPLBACKEND='Agg',
               FOCI_IPOPT_MAX_ITER='120',OPENBLAS_NUM_THREADS='1')
    job = subprocess.run([python,str(Path(__file__).with_name('foci_worker.py'))],
                         input=json.dumps(request),text=True,capture_output=True,env=env,timeout=timeout)
    lines = [line for line in job.stdout.splitlines() if line.startswith('FOCI_RESULT ')]
    if job.returncode or not lines:
        raise ValueError('FOCI worker: '+(job.stderr.strip() or job.stdout.strip())[-240:])
    result = json.loads(lines[-1].split(' ',1)[1])
    return np.asarray(result.pop('xy'),float),result


def validate(grid, route, seed, pose, safety):
    """Check the planar route including connectors on the original fine grid."""
    if (route.ndim!=2 or route.shape[1]!=2 or len(route)<2 or not np.isfinite(route).all()
            or np.max(np.linalg.norm(route[[0,-1]]-seed[[0,-1]],axis=1))>.005):
        raise ValueError('invalid route or endpoint')
    route = route.copy()
    route[[0,-1]]=seed[[0,-1]]
    dist = np.linalg.norm(np.diff(route,axis=0),axis=1)
    cum = np.r_[0.,np.cumsum(dist)]
    if cum[-1] > 1.3*np.linalg.norm(np.diff(seed,axis=0),axis=1).sum() or cum[-1]<1e-6:
        raise ValueError('excessive detour or degenerate route')
    step = min(.02,grid.config.resolution_m/2)
    s = np.linspace(0,cum[-1],int(np.ceil(cum[-1]/step))+1)
    xy = np.column_stack([np.interp(s,cum,col) for col in route.T])
    cells = grid.cells(xy)
    if (cells<0).any() or (cells>=grid.free.shape).any() or not grid.free[tuple(cells.T)].all():
        raise ValueError('outside inflated free space')
    # Go2 follows XY tangents, not the optimizer's independent yaw variable.
    # Check swept body samples including the initial turn and intermediate turns.
    half = np.array(safety['body_half_size_m']) + safety['margin_m']
    axes = [np.linspace(-h,h,1+int(np.ceil(2*h/(step*1.6)))) for h in half]
    box = np.stack(np.meshgrid(*axes),axis=-1).reshape(-1,2)
    heading = np.arctan2(*np.gradient(xy,axis=0).T[::-1])
    theta = np.unwrap(np.r_[pose[2],heading])
    d = np.diff(theta)
    cnt = np.maximum(1,np.ceil(abs(d)*np.linalg.norm(half)/step).astype(int))
    ix = np.repeat(np.arange(len(xy)),cnt)
    frac = (np.arange(len(ix))-np.repeat(np.cumsum(cnt)-cnt,cnt)+1)/cnt[ix]
    angles = theta[ix]+d[ix]*frac
    for i in range(0,len(ix),128):
        k=ix[i:i+128]
        a=angles[i:i+128]
        c,sn=np.cos(a),np.sin(a)
        rot=np.array([[c,sn],[-sn,c]]).transpose(2,0,1)
        ids=grid.cells((box@rot+xy[k,None,:]).reshape(-1,2))
        if (ids<0).any() or (ids>=grid.floor.shape).any():
            raise ValueError('body outside map')
        idx=tuple(ids.T)
        if grid.obstacles[idx].any() or not grid.floor[idx].all():
            raise ValueError('body overlaps obstacle or unknown space')
    return route


class Replanner:
    def __init__(self,options):
        self.options = options
        self.reset()

    def reset(self):
        self.events = []
        self.previous_route = None
        self.last = -np.inf
        self.outside = 0

    def correct(self,nav,previous,when):
        pose = nav.tracker.x.copy()
        p = pose[:2]
        route, follower = nav.route,nav.follower
        goal = nav.goal.navigation_position_xy
        if np.linalg.norm(p-goal)<=nav.stopping_radius:
            return
        cfg = self.options
        jump = float(np.linalg.norm(p-previous[:2]))
        off,i = project(route,p)
        self.outside = self.outside+1 if off>=cfg['lateral_m'] else 0
        # A follower advancing only forward may have skipped a segment after drift.
        behind = i<follower.progress and np.linalg.norm(route[follower.progress]-p)>.45
        if jump<cfg['jump_m'] and self.outside<2 and not behind:
            return
        if when-self.last<cfg['cooldown_s'] and jump<cfg['jump_m']:
            return
        self.last,self.outside = when,0
        event = dict(frame_time=when,jump_m=jump,lateral_m=off,behind=bool(behind),xy=p.tolist(),
                     method='stop')
        self.events.append(event)
        started = time.monotonic()
        try:
            if not nav.map.is_free(p):
                raise ValueError('corrected pose outside traversable cells')
            seed = nav.guide.planner.path(p,goal)
            seed = seed[np.r_[True,np.linalg.norm(np.diff(seed,axis=0),axis=1)>1e-8]]
            if np.linalg.norm(seed[0]-p)>1e-6 or np.linalg.norm(seed[-1]-goal)>1e-6:
                raise ValueError('unreachable endpoint')
            safety = nav.config['gsnav']['safety']
            method = cfg.get('method', 'foci')
            if method == 'foci':
                try:
                    curve, stats = optimize(nav.map, seed, pose[2], cfg['timeout_s'])
                    event.update(stats)
                    candidate = validate(nav.map, curve, seed, pose, safety)
                except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    event['fallback_reason'] = str(exc)
                    method = 'dijkstra'
            if method == 'dijkstra':
                candidate = validate(nav.map, seed, seed, pose, safety)
            self.previous_route = route.copy()
            nav.install_route(candidate)
            event['method']=method
        except ValueError as exc:
            event['reason']=str(exc)
            raise ValueError('重规划未通过地图检查，已停止行走：'+str(exc)) from exc
        finally:
            event['wall_s']=round(time.monotonic()-started,3)
            print('REPLAN',json.dumps(event,ensure_ascii=False),flush=True)
