"""Synthetic corridor fixture for the unchanged Go2 closed-loop controller."""
from pathlib import Path
import json,time,sys,collections,hashlib
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,cv2
from scipy.ndimage import label
ROOT=Path(__file__).resolve().parent
REC=ROOT
sys.path.insert(0,str(REC/'.runtime'))
from recovery import Recovery
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.gsnav.guide import VisualGuide
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.navigator import ImageGoal
from go2_gs_image_nav.localization import PoseEstimate
from go2_gs_image_nav.configuration import load_config,rig,intrinsics
from go2_gs_image_nav.navigation_map import NavigationMap
BASE=Path(live_sim.__file__).resolve().parents[1]
CHECK=[REC/a for a in ('depth.py','recovery.py','noise.npz','gate.py','covariance.py')]+[BASE/a for a in ('control.py','navigator.py','gsnav/navigator.py','gsnav/sim_sensors.py','gsnav/quadruped.py','gsnav/live_sim.py','config/recommended_10_15.json')]
def hashes():return {str(f.relative_to(REC)):hashlib.sha256(f.read_bytes()).hexdigest() for f in CHECK}
START=(0.,0.,0.)
GOAL=np.array([20.,0.])
BACK,FRONT,HALF,HEIGHT=-1.,21.,.80,2.6
def hallmap():
    cfg=NavigationMap.load(BASE/'assets/test2_corridor/navigation.npz').config
    h=cfg.resolution_m
    assert np.isclose(h,.05)
    origin=np.array([BACK-.10,-HALF-.10])
    shape=(round((FRONT-BACK+.20)/h),round((2*HALF+.20)/h))
    walls=np.ones(shape,bool);walls[2:-2,2:-2]=False
    return NavigationMap(~walls,walls,origin,cfg)

class Hall:
    """Analytic pinhole Z-depth, no texture or artificial keypoints."""
    def __init__(self,cfg):
        self.root=BASE/'assets/test2_corridor'
        self.map=hallmap()
        self.mount,self.K=rig(cfg),intrinsics(cfg)
        self.size=(cfg['camera']['width'],cfg['camera']['height'])
        self.renderer=self
        self.v,self.u=np.indices(self.size[::-1],dtype=float)
    def render(self,T,K,width=320,height=240):
        assert (width,height)==self.size
        a=(self.u-K[0,2])/K[0,0]; b=(self.v-K[1,2])/K[1,1]
        ranges=[]
        with np.errstate(divide='ignore',invalid='ignore'):
            for (lo,hi),row in zip([(BACK,FRONT),(-HALF,HALF),(0.,HEIGHT)],T[:3]):
                ray=row[0]*a+row[1]*b+row[2]
                z=(np.where(ray>0,hi,lo)-row[3])/ray
                ranges.append(np.where(z>0,z,np.inf))
        Z=np.minimum.reduce(ranges)
        assert np.isfinite(Z).all()
        colors=np.where(Z==ranges[2],np.where(T[2,0]*a+T[2,1]*b+T[2,2]>0,216,172),207)
        rgb=np.repeat(colors[:,:,None],3,axis=2).astype(np.uint8)
        return SimpleNamespace(rgb=rgb,depth_m=Z,alpha=np.ones_like(Z),K=K,T_navigation_camera=T)

def run(mode,seed):
    method="OD"
    ROOT=REC/'runs'/mode
    ROOT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    name=f'{method}_{seed}'
    out=ROOT/(name+'.json')
    if out.exists():print('Exists',name);return
    tic=time.monotonic();sha=hashes()
    cfg=load_config(BASE/'config/recommended_10_15.json')
    assert cfg['local_policy']['backend']=='straight' and not cfg.get('replan')
    # Known start and goal. Tracking uses only the synthetic SIFT gallery.
    # The upstream global atlas would load a scan unrelated to this scene.
    from go2_gs_image_nav.gsnav import atlas
    with patch.object(live_sim,'Scene',Hall), patch.object(
            atlas,'GaussianAtlas',return_value=SimpleNamespace(config=cfg)):
        s=live_sim.Session(cfg,0,seed=seed,start=START)
    nav=s.navigator
    nav.map=s.scene.map
    nav.guide=VisualGuide(nav.map,cfg)
    nav.components,_=label(nav.map.free)
    tr=nav.tracker=Recovery(s.scene.mount,method,mode)
    # Supply a known nominal start and navigation goal once. No visual anchor for calibration.
    s.reset_navigation()
    nav.goal=ImageGoal(GOAL.copy(),GOAL.copy(),None)
    s.goal_marker=GOAL.copy()
    s.capture()
    init=PoseEstimate(pose(*START,z=cfg['camera']['body_height_m'])@s.scene.mount,0,0,0.,-1,0.)
    assert nav.apply_image_pose(s.frame,init)[1]
    assert not tr.anchors and np.allclose(nav.route[-1],GOAL)
    s.status='running'
    def now():return round(s.step_index*s.control_period,6)
    ref=nav.reference
    def command():
        tr.flush(now())
        return ref()
    nav.reference=command
    db=nav.database
    get_frame=db.localize_frame
    queries=[]
    from go2_gs_image_nav.localization import build_database,VisualDatabase
    gallery=ROOT/'views'
    if not (gallery/'views.json').exists():
        poses=[pose(*p,ang,z=cfg['camera']['body_height_m'])@s.scene.mount
               for p in nav.map.anchors(spacing=cfg['database']['spacing_m'])
               for ang in np.linspace(0.,2*np.pi,cfg['database']['yaw_views'],endpoint=False)]
        # Database helper expects a 2D keypoint array even in empty views.
        # Omit empty reference images only; every live query is unmodified.
        poses=[T for T in poses if len(db.sparse.features.extract(s.scene.render(T,s.scene.K,*s.scene.size).rgb)[0])]
        print(build_database(gallery,s.scene,poses,s.scene.K,*s.scene.size),flush=True)
    db.sparse=VisualDatabase(gallery)
    # Tracking uses only this gallery. Reject unexpected global initialization queries.
    extract=db.sparse.features.extract
    def count(rgb):
        p,f=extract(rgb);queries[-1]['sift']=len(p)
        return p,f
    db.sparse.features.extract=count
    def localize(frame,**kw):
        queries.append(dict(time=now(),capture=round(frame.timestamp-1000,6)))
        assert kw.get('prior') is not None
        try:
            found=get_frame(frame,**kw)
            queries[-1]['inliers']=found.inliers
            return found
        except ValueError as e:
            queries[-1]['error']=str(e)
            tr.miss(frame,nav.renderer,now(),cfg['simulation']['visual_delay_s'])
            raise
    db.localize_frame=localize
    trace=[];joints=[];contact=None
    def sample():
        estimate,actual=s.goal_distances
        trace.append(dict(t=now(),actual=s.plant.xyyaw.tolist(),estimated=tr.x.tolist(),
            error=float(np.linalg.norm(tr.x[:2]-s.plant.xyyaw[:2])),remaining=float(actual),
            believed=float(estimate),cmd=s.command.tolist(),contact=s.plant.contact,status=s.status))
        joints.append(s.plant.data.qpos.copy())
    sample()
    while s.status in ('running','braking'):
        if now()>=90:
            s.finish('failed','timeout_90s')
            trace[-1]['status']=s.status
            break
        s.tick();sample()
        if contact is None and s.plant.contact:
            contact=trace[-1].copy()
            print(name,'first contact',contact,flush=True)
        if s.step_index%450==0:print(name,now(),trace[-1]['actual'],trace[-1]['estimated'],flush=True)
    assert hashes()==sha
    evt=tr.events
    assert len(evt)==s.visual_counts['no_match']
    assert len(queries)==len(evt)+sum('inliers' in q for q in queries)
    summary=dict(depth_mode=mode,method=method,seed=seed,elapsed=now(),status=s.status,reason=s.reason,
        reached=bool(s.status=='reached' and trace[-1]['remaining']<=nav.stopping_radius),
        radius=nav.stopping_radius,contact=contact,fallen=bool(s.plant.fallen),queries=len(queries),visual=s.visual_counts,
        max_sift=max([q['sift'] for q in queries],default=0),pairs=len(tr.samples),
        depth=dict(collections.Counter(e.get('reject','used' if e.get('fused') else 'pending') for e in evt)) if 'D' in method else {},
        last=trace[-1],closest=min(trace,key=lambda r:r['remaining']),wall_s=time.monotonic()-tic)
    payload=dict(summary=summary,start=START,goal=GOAL.tolist(),route=nav.route.tolist(),trace=trace,queries=queries,events=evt,hashes=sha)
    np.savez_compressed(ROOT/(name+'.npz'),qpos=np.asarray(joints))
    tmp=out.with_suffix('.part')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,default=lambda o:o.item()))
    tmp.rename(out)
    print(summary,flush=True)
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode",choices=["A","B","C","all"],default="C")
    cli.add_argument("--seeds",nargs="+",type=int,default=[12014,12015,12016])
    args=cli.parse_args()
    for mode in ("ABC" if args.mode=="all" else args.mode):
        for seed in args.seeds:run(mode,seed)
