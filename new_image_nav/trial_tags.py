"""Online tag comparison on the same 21 m hall as walk.py."""
from walk import (ROOT,REC,BASE,Hall,START,VisualGuide,Recovery,pose,ImageGoal,
                  PoseEstimate,load_config,label,live_sim,hashes)
import numpy as np, cv2, collections, json,sys,time,hashlib
from types import SimpleNamespace
from unittest.mock import patch
from go2_gs_image_nav.geometry import inverse
from rear import Rear,Reader,OFFSET,SPACING
from window import Online

def run(spec):
    group,goal,profile,seed,stress=spec
    GOAL=np.array([goal,0.])
    mode="C"
    tagged=group in 'CD'
    marks=Online(group)
    reader=Reader()
    method="D"
    ROOT=REC/'runs_fixed'
    ROOT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    name=f'{group}_{goal}_{profile}_{seed}_{stress}'
    out=ROOT/(name+'.json')
    if out.exists():print('Exists',name);return
    tic=time.monotonic();sha=hashes()
    cfg=load_config(BASE/'config/recommended_10_15.json')
    # Same brake trigger for C/D and matched control H. A keeps legacy setting.
    if group in 'HCD':cfg['local_policy']['stopping_radius_m']=.12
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
    observe=s.sensors.observe
    def sensor(view,base,xyyaw,interval):
        last=s.sensors.previous.copy()
        rgb,depth,valid,odometry=observe(view,base,xyyaw,interval)
        if profile in ('vary','high'):
            # Simulator only. Replace just the multiplier in FieldSensors;
            # translate the local increment in the previous odometry frame.
            factor=1.14 if profile=='high' else (.86,1.06,.78,1.04)[min(int(s.step_index*s.control_period//15),3)]
            delta=inverse(pose(*last,z=0.))@pose(*xyyaw,z=0.)
            # Use exact saved pre-step odometry rotation (see wrapper below).
            adjustment=before[:3,0]*(factor-.86)*delta[0,3]
            s.sensors.odometry[:3,3]+=adjustment
            odometry[:3,3]+=adjustment
        return rgb,depth,valid,odometry
    s.sensors.observe=sensor
    rear=Rear(s.scene,cfg,stress,seed)
    def rear_tick(t):
        if not tagged:return
        odom=s.frame.T_odometry_base
        f=rear.frame(s.plant,odom) if t else None
        drop=marks.capture(t,tr,odom,f,reader,cfg['simulation']['visual_delay_s'],OFFSET,SPACING)
        if drop:rear.release(drop,s.plant.xyyaw,t)
    capture=s.capture
    before=None
    def camera():
        nonlocal before
        before=s.sensors.odometry.copy()
        capture()
        if tr.x is not None:
            rear_tick(round(s.step_index*s.control_period,6))
    s.capture=camera
    s.capture()
    init=PoseEstimate(pose(*START,z=cfg['camera']['body_height_m'])@s.scene.mount,0,0,0.,-1,0.)
    assert nav.apply_image_pose(s.frame,init)[1]
    assert np.allclose(nav.route[-1],GOAL)
    s.status='running'
    rear_tick(0.)
    def now():return round(s.step_index*s.control_period,6)
    ref=nav.reference
    def command():
        tr.flush(now())
        marks.flush(tr,now())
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
    assert hashes()==sha
    evt=tr.events
    assert len(evt)==s.visual_counts['no_match']
    assert len(queries)==len(evt)+sum('inliers' in q for q in queries)
    summary=dict(visual_noise='fixed',group=group,goal_m=goal,profile=profile,stress=stress,detections=sum(len(e['obs']) for e in marks.log),fused=sum("fused_at" in e and bool(e['obs']) for e in marks.log),depth_mode=mode,method=method,seed=seed,elapsed=now(),status=s.status,reason=s.reason,
        reached=bool(s.status=='reached' and trace[-1]['remaining']<=.22),
        radius=.22,trigger=nav.stopping_radius,contact=contact,fallen=bool(s.plant.fallen),queries=len(queries),visual=s.visual_counts,
        max_sift=max([q['sift'] for q in queries],default=0),
        depth=dict(collections.Counter(e.get('reject','used' if e.get('fused') else 'pending') for e in evt)) if method == "D" else {},
        last=trace[-1],closest=min(trace,key=lambda r:r['remaining']),wall_s=time.monotonic()-tic)
    payload=dict(landmarks=rear.truth,marks=marks.log,summary=summary,start=START,goal=GOAL.tolist(),route=nav.route.tolist(),trace=trace,queries=queries,events=evt,hashes=sha)
    np.savez_compressed(ROOT/(name+'.npz'),qpos=np.asarray(joints))
    tmp=out.with_suffix('.part')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,default=lambda o:o.item()))
    tmp.rename(out)
    print(name,s.status,now(),round(trace[-1]['remaining'],3),summary['fused'],bool(contact),round(time.monotonic()-tic,2),flush=True)

if __name__=='__main__':
    import argparse,itertools
    from multiprocessing import get_context
    p=argparse.ArgumentParser()
    p.add_argument('--groups',default='AHCD')
    p.add_argument('--goals',nargs='+',type=int,default=[20,10])
    p.add_argument('--profiles',nargs='+',choices=['fixed','vary','high'],default=['fixed','vary'])
    p.add_argument('--seeds',nargs='+',type=int,default=[12014,12015,12016])
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--stress',nargs='+',default=['base'],choices=['base','n1','n3','bias','place','joint'])
    a=p.parse_args()
    jobs=[(g,x,b,i,j) for i,b,x,j,g in itertools.product(a.seeds,a.profiles,a.goals,a.stress,a.groups) if j=='base' or g in 'CD']
    if a.workers<=1 or len(jobs)==1:
        for job in jobs:run(job)
    else:
        if not (REC/'runs_fixed/views/views.json').exists():run(jobs.pop(0))
        with get_context('spawn').Pool(a.workers) as pool:
            list(pool.imap_unordered(run,jobs))
