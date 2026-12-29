"""Paired closed-loop Go2 tests. Only the rear tag subsystem differs."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import argparse,json,time,hashlib,sys
import numpy as np
import cv2
from scene_gs import Scene,START,GOAL,PLY,HERE,config,depth_color,write_map,gridmap
from go2_gs_image_nav import navigator
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.localization import VisualDatabase,Features,PoseEstimate
from go2_gs_image_nav.navigator import ImageGoal
from recovery import Recovery
from rear import Rear,Reader,OFFSET,SPACING
from window import Online

OUT=HERE/'results'
class BlankGallery(VisualDatabase):
    """A textureless map cannot train the 64-word index. Run the upstream
    extractor and its native pre-match check. Abort if a query needs an index."""
    def __init__(self,root):
        self.features=Features()
        self.query_counts=[]
        self.extract=self.features.extract
        def counted(rgb):
            p,d=self.extract(rgb)
            self.query_counts.append(len(p))
            if len(p)>=12:
                raise RuntimeError('Query passed feature gate, so a real index would be needed')
            return p,d
        self.features.extract=counted
    def localize_frame(self,frame,**kw):
        return self.localize(frame.rgb,frame.K,**kw)

def validate_scene(scene):
    ref=[]
    detector=Features()
    for x in (0,2.5,5,7.5,10.5,12.5):
        for angle in (0,-.12,.12,np.pi):
            f=scene.render([x,0,angle])
            ref.append([x,angle,len(detector.extract(f.rgb)[0]),int(f.rgb.min()),int(f.rgb.max())])
    print('reference views',len(ref),'max SIFT',max(r[2] for r in ref),flush=True)
    (OUT/'references.json').write_text(json.dumps(ref))
    assert not any(r[2] for r in ref)

class Trial(live_sim.Session):
    def __init__(self,scene,seed,enabled,rear_options=None):
        self.rear_options=rear_options or {}
        self.tags_enabled=enabled
        self.name=('D' if enabled else 'H')+'_'+str(seed)
        if '--demo' in sys.argv: self.name='demo_'+self.name
        with patch.object(live_sim,'Scene',return_value=scene),patch.object(navigator,'VisualDatabase',BlankGallery):
            super().__init__(scene.cfg,0,seed=seed,start=START)
        self.goal_marker=GOAL.copy()
        self.goal_rgb=scene.render([*GOAL,0]).rgb
        n=self.navigator
        n.tracker=Recovery(self.scene.mount,'D','C')
        query=n.database.localize_frame
        ref=n.reference
        def localize(frame,**kw):
            try:return query(frame,**kw)
            except ValueError as exc:
                if 'too few distinctive features' not in str(exc):raise
                n.tracker.miss(frame,n.renderer,self.seconds,self.delay)
                raise
        def command():
            n.tracker.flush(self.seconds)
            if self.tags_enabled:self.online.flush(n.tracker,self.seconds)
            return ref()
        n.reference=command
        n.database.localize_frame=localize

    @property
    def seconds(self):return round(self.step_index*self.control_period,6)
    def reset_navigation(self):
        super().reset_navigation()
        self.navigator.database.query_counts.clear()
        self.delay=self.config['simulation']['visual_delay_s']
        self.online=Online('D')
        self.reader=Reader()
        self.rear=Rear(SimpleNamespace(K=self.scene.K,render=self.scene.renderer.render,size=self.scene.size),self.config,'base',self.seed,**self.rear_options)
        self.rear_rgb=None
        self.active=False
        self.rows=[]
        self.qpos=[]
        self.counts=[]
        self.first_contact=None

    def capture(self):
        super().capture()
        if self.active:
            self.counts.append(len(self.navigator.database.extract(self.frame.rgb)[0]))
            if self.tags_enabled and self.step_index:self.rear_tick()
            if self.step_index==180:
                cv2.imwrite(str(OUT/(self.name+'_front.png')),self.frame.rgb[:,:,::-1])
                cv2.imwrite(str(OUT/(self.name+'_depth.png')),depth_color(self.frame.depth_m))
                if self.tags_enabled:cv2.imwrite(str(OUT/(self.name+'_rear.png')),self.rear_rgb[:,:,::-1])
    def rear_tick(self):
        t=self.seconds
        odom=self.frame.T_odometry_base
        frame=self.rear.frame(self.plant,odom) if t else None
        if frame is not None:self.rear_rgb=frame.rgb
        ident=self.online.capture(t,self.navigator.tracker,odom,frame,self.reader,self.delay,OFFSET,SPACING)
        if ident:self.rear.release(ident,self.plant.xyyaw,t)
    def begin(self):
        if self.status=='paused':
            self.status='running'
            return
        if self.status in ('running','braking'):return
        if self.status!='ready':self.reset()
        self.reset_navigation()
        n=self.navigator
        n.goal=ImageGoal(GOAL.copy(),GOAL.copy(),None)
        self.active=True
        self.capture()
        init=PoseEstimate(pose(*START,z=self.config['camera']['body_height_m'])@self.scene.mount,0,0,0.,-1,0.)
        if not n.apply_image_pose(self.frame,init)[1]:raise ValueError("initialization failed")
        if self.tags_enabled:self.rear_tick()
        self.status='running'
        self.sample()
        print('running',self.name,flush=True)
    def sample(self):
        if self.plant.contact and self.first_contact is None:self.first_contact=self.seconds
        self.rows.append([self.seconds,*self.plant.xyyaw,*self.navigator.tracker.x,*self.command])
        self.qpos.append(self.plant.data.qpos.copy())
    def tick(self):
        if self.status not in ('running','braking'):return
        super().tick()
        if self.seconds>=65 and self.status in ('running','braking'):self.finish('failed','timeout')
        self.sample()
        if self.step_index%300==0:print(self.name,self.seconds,'actual',self.plant.xyyaw.round(3),'estimate',self.navigator.tracker.x.round(3),'tags',self.online.count,flush=True)
        if self.status not in ('running','braking'):self.result()
    def result(self):
        n=self.navigator
        log=self.online.log
        pos=np.asarray(self.rows)[:,1:3]
        e=self.goal_distances[1]
        summary=dict(seed=self.seed,enabled=self.tags_enabled,status=self.status,reason=self.reason,seconds=self.seconds,
            start=START,goal=GOAL.tolist(),end=pos[-1].tolist(),remaining_m=e,believed_m=self.goal_distances[0],
            success=bool(self.status=='reached' and e<=.22 and not self.plant.contact and not self.plant.fallen),
            max_lateral=float(abs(pos[:,1]).max()),contact=bool(self.plant.contact),first_contact=self.first_contact,
            fallen=bool(self.plant.fallen),visual=self.visual_counts,icp=sum(bool(r.get('fused')) for r in n.tracker.events),
            tags=self.online.count,seen=sorted(set(i for r in log for i in r['obs'])),
            fused=sum(bool(r['obs']) and 'fused_at' in r for r in log),frames=len(self.counts),
            max_sift=max(self.counts),query_sift_max=max(n.database.query_counts,default=0),
            scene_sha256=hashlib.sha256(PLY.read_bytes()).hexdigest(),sensor_hz=5,stop_m=n.stopping_radius)
        if self.tags_enabled:
            summary.update(tag_cm=100*self.rear.side,rear_size=self.rear.size,
                           observed_frames=sum(bool(e['obs']) for e in log[1:]),rear_frames=len(log[1:]))
        print(json.dumps(summary),flush=True)
        report=dict(summary=summary,route=n.route.tolist(),trace=self.rows,marks=log,landmarks=self.rear.truth,
            icp=n.tracker.events,sift=self.counts,query_sift=n.database.query_counts)
        np.savez_compressed(OUT/(self.name+'.npz'),qpos=self.qpos)
        (OUT/(self.name+'.json')).write_text(json.dumps(report,ensure_ascii=False,default=lambda x:x.tolist()))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=[12014,12015,12016])
    ap.add_argument('--groups',choices=['H','D','HD'],default='HD')
    ap.add_argument('--demo',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    if not PLY.exists():write_map()
    gridmap().save(HERE/'navigation.npz')
    scene=Scene(config())
    if args.demo:
        # Keep interactive logs separate from the six fixed experiments.
        from viewer import launch
        launch(Trial(scene,args.seeds[0],args.groups!='H'))
        return
    validate_scene(scene)
    for seed in args.seeds:
        for group in args.groups:
            if args.resume and (OUT/f'{group}_{seed}.json').exists():continue
            now=time.monotonic()
            s=Trial(scene,seed,group=='D')
            s.begin()
            while s.status in ('running','braking'):s.tick()
            print('wall seconds',round(time.monotonic()-now,1),flush=True)
if __name__=='__main__':main()
