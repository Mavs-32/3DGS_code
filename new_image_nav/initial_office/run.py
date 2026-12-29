from pathlib import Path
import gc, json, math, sys
import cv2, numpy as np, torch
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.navigator import ImageGoal
from go2_gs_image_nav.localization import PoseEstimate
from go2_gs_image_nav.gsnav.scene import perturb_image
D=Path(__file__).resolve().parent
assert D in Path(live_sim.__file__).parents
print(live_sim.__file__,flush=True)
cv2.setNumThreads(1)
assert torch.backends.mps.is_available()
ref=json.loads((D.parent/'office_hall_no_tags_test.json').read_text())
seed=ref['summary']['seed']
start=tuple(ref['summary']['start'])
goal=np.array(ref['summary']['goal'])
def enc(x):return x.tolist()
def trial(mode):
    cfg=load_config(live_sim.DEFAULT_CONFIG)
    cfg['local_policy']['device']='mps'
    print(mode,seed,start,goal,cfg['local_policy'],flush=True)
    s=live_sim.Session(cfg,0,seed=seed,start=start)
    n=s.navigator
    trace=[]
    first=None
    def remaining():return float(np.linalg.norm(s.plant.xyyaw[:2]-goal))
    def record():
        nonlocal first
        t=s.step_index*s.control_period
        if s.plant.contact and first is None:first=t
        trace.append([t,*s.plant.xyyaw,*(n.tracker.x if n.tracker.x is not None else [None]*3),*s.command,remaining()])
        if s.step_index%300==0:print(mode,trace[-1],s.visual_counts,first,flush=True)
    try:
        z=cfg['camera']['body_height_m']
        if mode=='fixed':
            s.reset_navigation()
            n.goal=ImageGoal(goal.copy(),goal.copy(),None)
            s.goal_marker=goal.copy()
            s.capture()
            init=PoseEstimate(pose(*start,z=z)@s.scene.mount,0,0,0.,-1,0.)
            assert n.apply_image_pose(s.frame,init)[1]
            s.status='running'
        elif mode=='photo':
            dx,dy=goal-start[:2]
            T=pose(*goal,math.atan2(dy,dx),z=z)@s.scene.mount
            T[:2,3]=goal
            v=s.scene.renderer.render(T,s.scene.K,*s.scene.size)
            s.select_goal(perturb_image(v.rgb),v.K,T[:2,3].copy())
            cv2.imwrite(str(D/'target.png'),s.goal_rgb[:,:,::-1])
            s.begin()
        else:raise KeyError(mode)
        print('estimated goal',n.goal.navigation_position_xy,flush=True)
        record()
        while s.status in ('running','braking') and s.step_index*s.control_period<90:
            s.tick()
            record()
        if s.status in ('running','braking'):s.finish('failed','timeout')
    except ValueError as e:
        s.finish('failed',str(e))
        if not trace:record()
    route=n.route
    same=np.shape(route)==np.shape(ref['route']) and np.allclose(route,ref['route'],rtol=0,atol=1e-8)
    info=dict(mode=mode,seed=seed,start=start,goal=goal,estimated_goal=None if n.goal is None else n.goal.navigation_position_xy,
        same_route=same,controller=s.status,reason=s.reason,seconds=s.step_index*s.control_period,
        final=s.plant.xyyaw[:2],remaining_m=remaining(),estimated_remaining_m=s.goal_distances[0],min_m=min(r[-1] for r in trace),
        threshold=n.stopping_radius,passed=s.status=='reached' and remaining()<=n.stopping_radius and first is None and not s.plant.fallen,
        first_contact_s=first,contact=s.plant.contact,fallen=s.plant.fallen,visual=s.visual_counts)
    print(json.dumps(info,default=enc,ensure_ascii=False),flush=True)
    (D/(mode+'.json')).write_text(json.dumps(dict(summary=info,route=route,trace=trace),default=enc,ensure_ascii=False))
for mode in (sys.argv[1:] or ['fixed','photo']):
    trial(mode)
    gc.collect()
    torch.mps.empty_cache()
