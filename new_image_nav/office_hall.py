"""Run the D trial in the downstairs strip of the office scan. Uses the original GUI and plant."""
import argparse, json, math, sys
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.navigator import ImageGoal
from go2_gs_image_nav.localization import PoseEstimate
from go2_gs_image_nav.geometry import pose
from recovery import Recovery
from rear import Reader, Rear, OFFSET, SPACING
from window import Online

START=(-10.975,-2.625,-.09)
GOAL=np.array([-.525,-3.525])
HERE=Path(__file__).resolve().parent

class Office(live_sim.Session):
    def __init__(self, *, tags_enabled=True,rear_options=None):
        self.rear_options=rear_options or {}
        self.tags_enabled=tags_enabled
        cfg=load_config(live_sim.ROOT/'config/recommended_10_15.json')
        assert cfg['local_policy']['backend']=='straight' and not cfg.get('replan')
        cfg['local_policy']['stopping_radius_m']=.12
        super().__init__(cfg,0,seed=12014,start=START)
        self.goal_marker=GOAL.copy()
        self.goal_rgb=self.scene.render([*GOAL,START[2]]).rgb
        n=self.navigator
        n.tracker=Recovery(self.scene.mount,'D','C')
        query=n.database.localize_frame
        ref=n.reference
        def localize(frame,**kw):
            try:return query(frame,**kw)
            except ValueError:
                n.tracker.miss(frame,n.renderer,self.seconds,self.delay)
                raise
        def command():
            n.tracker.flush(self.seconds)
            if self.tags_enabled:
                self.online.flush(n.tracker,self.seconds)
            return ref()
        n.reference=command
        n.database.localize_frame=localize

    @property
    def seconds(self):return round(self.step_index*self.control_period,6)

    def reset_navigation(self):
        super().reset_navigation()
        self.delay=self.config['simulation']['visual_delay_s']
        self.online=Online('D')
        self.reader=Reader()
        self.rear=Rear(SimpleNamespace(K=self.scene.K,render=self.scene.renderer.render,size=self.scene.size),self.config,'base',self.seed,**self.rear_options)
        self.rear_rgb=None
        self.active=False
        self.rows=[]

    def capture(self):
        super().capture()
        if self.active:self.rear_tick()

    def rear_tick(self):
        t=self.seconds
        odom=self.frame.T_odometry_base
        frame=self.rear.frame(self.plant,odom) if t else None
        if frame is not None:self.rear_rgb=frame.rgb
        ident=self.online.capture(t,self.navigator.tracker,odom,frame,self.reader,self.delay,OFFSET,SPACING)
        # The D graph uses x relative to its initial anchor. This hallway runs towards +X.
        self.online.log[-1]['x']+=START[0]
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
        self.capture()
        init=PoseEstimate(pose(*START,z=self.config['camera']['body_height_m'])@self.scene.mount,0,0,0.,-1,0.)
        if not n.apply_image_pose(self.frame,init)[1]:raise ValueError("初始化失败")
        if not np.all(n.route[:,1]<-2.0):raise ValueError('路线超出办公室外走廊')
        self.status='running'
        self.active=self.tags_enabled
        if self.active:self.rear_tick()
        print('规划路线',n.route[::40],n.route[-1],flush=True)

    def tick(self):
        if self.status not in ('running','braking'):return
        super().tick()
        if self.seconds>=65 and self.status in ('running','braking'):self.finish('failed','超时')
        self.rows.append([self.seconds,*self.plant.xyyaw,*self.navigator.tracker.x])
        if self.step_index%300==0:print(self.rows[-1],self.visual_counts,len(self.rear.cards),flush=True)
        if self.status not in ('running','braking'):self.result()

    def result(self):
        log=self.online.log
        pos=np.array(self.trace)[:,:2]
        cells=self.scene.map.cells(pos)
        summary=dict(status=self.status,reason=self.reason,seconds=self.seconds,
            tags_enabled=self.tags_enabled,seed=self.seed,
            goal=GOAL.tolist(),start=START,final=pos[-1].tolist(),remaining_m=self.goal_distances[1],
            planned_m=float(np.linalg.norm(np.diff(self.navigator.route,axis=0),axis=1).sum()),
            y_range=[float(pos[:,1].min()),float(pos[:,1].max())],free=bool(self.scene.map.free[tuple(cells.T)].all()),
            contact=bool(self.plant.contact),fallen=bool(self.plant.fallen), visual=self.visual_counts,
            icp=sum(bool(e.get('fused')) for e in self.navigator.tracker.events),
            tags=self.online.count,seen=sorted(set(i for r in log for i in r['obs'])),
            fused=sum(bool(r['obs']) and 'fused_at' in r for r in log))
        if self.tags_enabled:
            summary.update(tag_cm=100*self.rear.side,rear_size=self.rear.size,
                           observed_frames=sum(bool(e['obs']) for e in log[1:]),rear_frames=len(log[1:]))
        print(json.dumps(summary,ensure_ascii=False),flush=True)
        suffix='test' if '--headless' in sys.argv else 'live'
        if not self.tags_enabled:suffix='no_tags_'+suffix
        (HERE/f'office_hall_{suffix}.json').write_text(json.dumps(dict(summary=summary,trace=self.rows,
             route=self.navigator.route.tolist(),tags=self.rear.truth,marks=log),default=lambda x:x.item(),ensure_ascii=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--start',action='store_true')
    ap.add_argument('--no-tags',action='store_true',help='关闭后视贴标与滑动窗口，保留前视、EKF 及 ICP')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    print('加载办公室 3DGS 扫描、MuJoCo Go2 和走廊定位…',flush=True)
    session=Office(tags_enabled=not args.no_tags)
    if args.headless:
        session.begin()
        while session.status in ('running','braking'):session.tick()
    else:
        from office_hall_view import run
        run(session,args.start)
