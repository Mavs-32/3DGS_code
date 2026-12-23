"""Optional 3DGS scan trial using the original straight follower."""
import sys,json,math,time
from pathlib import Path
import cv2
import numpy as np
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.live_sim import Session
from recovery import Recovery
ROOT=Path(__file__).resolve().parent
TASK=json.loads((ROOT/'task.json').read_text())
WINDOWS={'normal':(None,None),'middle':(8.,18.),'end':(22.,None),'all':(0.,None)}
def run(mode,method,condition):
    backend="straight"
    assert method in ('G','O','D','OD','O3') and backend in ('temporal','straight')
    out=ROOT/'runs'/f'scan_{mode}_{method}_{condition}.json'
    out.parent.mkdir(exist_ok=True)
    if out.exists():raise FileExistsError(out)
    lo,hi=WINDOWS[condition]
    cfg=load_config(ROOT/'.runtime/go2_gs_image_nav/config/recommended_10_15.json')
    assert cfg['local_policy']['backend']==backend and not cfg.get('replan')
    cv2.setNumThreads(1)
    print('START',out.name,flush=True)
    started=time.monotonic()
    s=Session(cfg,0,seed=TASK['seed'],preset_goal=True)
    assert s.scene.tasks(TASK['seed'],1)[0]['id']==TASK['id']
    nav=s.navigator
    nav.tracker=Recovery(nav.tracker.T_base_camera,method,mode)
    tr=nav.tracker
    def t():return round(s.step_index*s.control_period,6)
    def error(x):return None if x is None else float(100*np.linalg.norm(x[:2]-s.plant.xyyaw[:2]))
    trace=[]; observations=[]; queries=[]; route=[]
    apply=s.apply_visual
    def logged(frame,e):
        row=dict(time=t(),capture=round(frame.timestamp-1000,6),inliers=int(e.inliers),before=error(tr.x))
        accepted=apply(frame,e)
        row.update(accepted=bool(accepted),after=error(tr.x),decision=getattr(tr,'decision',None),
                   gain=getattr(tr,'info',{}).get('gain_xy'),sigma_cm=getattr(tr,'info',{}).get('sigma_cm'))
        observations.append(row)
        return accepted
    s.apply_visual=logged
    try:
        s.begin()
        route=nav.route.tolist()
        # Install only after goal association and initial localization. Leave RGB-D,
        # pose prediction, the controller and the task unchanged.
        db=nav.database
        reference=nav.reference
        def command():
            tr.flush(t())
            return reference()
        nav.reference=command
        original=db.localize_frame
        features=db.sparse.features
        extract=features.extract
        def query(frame,**kw):
            stamp=round(frame.timestamp-1000,6)
            off=lo is not None and stamp>=lo and (hi is None or stamp<hi)
            q=dict(time=t(),capture=stamp,off=off,matched=False)
            queries.append(q)
            def filtered(rgb):
                p,d=extract(rgb)
                q['original']=len(p)
                if off:p,d=p[:0],d[:0]
                q['used']=len(p)
                return p,d
            features.extract=filtered
            try:
                est=original(frame,**kw)
                q['matched']=True
                return est
            except ValueError as exc:
                q['error']=str(exc)
                tr.miss(frame,nav.renderer,t(),cfg['simulation']['visual_delay_s'])
                raise
            finally:
                features.extract=extract
        db.localize_frame=query
        while s.status in ('running','braking'):
            if t()>=90:
                s.finish('failed','timeout_90s')
                break
            s.tick()
            if s.step_index%6==0:
                est,act=s.goal_distances
                trace.append(dict(time=t(),xy=s.plant.xyyaw[:2].tolist(),estimated=tr.x[:2].tolist(),
                    error_cm=error(tr.x),goal_cm=100*act,perceived_cm=100*est,contact=bool(s.plant.contact)))
            if s.step_index%300==0:print(t(),s.visual_counts,round(tr.scale,4),round(tr.turn,5),tr.events[-1:] ,flush=True)
    except ValueError as exc:
        s.finish('failed',str(exc))
    est,actual=s.goal_distances
    summary=dict(depth_mode=mode,backend=backend,method=method,condition=condition,window=[lo,hi],
        status=s.status,reason=s.reason,success=bool(s.status=='reached' and actual<=nav.stopping_radius),
        elapsed=t(),goal_cm=100*actual,estimated_cm=None if est is None else 100*est,
        contact=bool(s.plant.contact),fallen=bool(s.plant.fallen),visual=s.visual_counts,
        suppressed=sum(q['off'] for q in queries),radius=nav.stopping_radius,
        visual_interval=s.visual_interval,wall_s=time.monotonic()-started)
    assert all(q['used']==0 and not q['matched'] for q in queries if q['off'])
    obj=dict(recovery=tr.events,summary=summary,task=TASK,goal=s.goal_marker.tolist(),route=route,observations=observations,queries=queries,trace=trace)
    tmp=out.with_suffix('.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda o:o.item()))
    tmp.rename(out)
    print(summary,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
