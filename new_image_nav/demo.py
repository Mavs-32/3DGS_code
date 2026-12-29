"""Go2 fixed recording presets. Run each preset in a separate process."""
from pathlib import Path
from unittest.mock import patch
from argparse import ArgumentParser
import json,math,sys
ROOT=Path(__file__).resolve().parent
p=ArgumentParser(description='Go2 · 固定仿真演示，种子 12014')
p.add_argument('scene',choices=['office','blank'])
p.add_argument('mode',choices=['original','photo','icp','tags','noicp'])
p.add_argument('--headless',action='store_true')
p.add_argument('--smoke',action='store_true',help='自动检查窗口和前 12 个控制周期')
p.add_argument('--start',action='store_true')
from tag_options import add_tag_options, settings
add_tag_options(p)
args=p.parse_args()
rear_options=settings(p,args)
blank=args.scene=='blank'
original=args.mode in ('original','photo')
if blank and args.mode=='photo':p.error('无纹理走廊不能以目标照片初始化，请用 original')
if not blank and args.mode=='noicp':p.error('noicp 消融仅用于无纹理走廊')
sys.path.insert(0,str(ROOT/'blank_gs'))
if original:
    if not (ROOT/'initial_office/go2_gs_image_nav/config/baseline.json').is_file():
        p.error('请先运行 python prepare_demos.py --original')
    sys.path.insert(0,str(ROOT/'initial_office'))
import cv2,numpy as np
from go2_gs_image_nav.gsnav import live_sim
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.navigator import ImageGoal
from go2_gs_image_nav.localization import PoseEstimate
from go2_gs_image_nav.gsnav.scene import perturb_image
from go2_gs_image_nav import navigator
assert (ROOT/'initial_office' in Path(live_sim.__file__).parents)==original
cv2.setNumThreads(1)
if blank:
    if not (ROOT/'blank_gs/navigation.npz').exists():p.error('请先运行 python prepare_demos.py')
    import compare
    from scene_gs import Scene,START,GOAL,PLY,config,depth_color
else:
    import office_hall
    from office_hall import START,GOAL
OUT=ROOT/'demo_runs'
OUT.mkdir(exist_ok=True)
name=args.scene+'_'+args.mode
title={'original':'初版 · 给定坐标 · 无贴标无 ICP','photo':'初版 · 照片定位','icp':'几何控制 · ICP · 无贴标','tags':'几何控制 · ICP ＋ 在线贴标与滑窗','noicp':'几何控制 · 无贴标无 ICP'}[args.mode]
if args.mode=='tags':
    import rear
    cm=args.tag_cm if args.tag_cm is not None else 100*rear.SIDE
    w,h=args.rear or (320,240)
    title+=f'  |  黑框 {cm:g} cm · 后视 {w}×{h}'
    if args.tag_cm is not None or args.rear:
        OUT=OUT/f'{cm:g}cm_{w}x{h}'
        OUT.mkdir(exist_ok=True)
print(name,live_sim.__file__,OUT,flush=True)

class Initial(live_sim.Session):
    def __init__(self):
        cfg=load_config(live_sim.DEFAULT_CONFIG)
        cfg['local_policy']['device']='mps'
        if blank:
            cfg['map'].update(ply=str(PLY),source_up='z',floor_source=0.)
            cfg['gsnav']['localization']['gaussian_atlas']=False
            with patch.object(live_sim,'Scene',return_value=Scene(cfg)),patch.object(navigator,'VisualDatabase',compare.BlankGallery):
                super().__init__(cfg,0,seed=12014,start=START)
        else:super().__init__(cfg,0,seed=12014,start=START)
        dx,dy=GOAL-START[:2]
        T=pose(*GOAL,math.atan2(dy,dx),z=cfg['camera']['body_height_m'])@self.scene.mount
        T[:2,3]=GOAL
        v=self.scene.renderer.render(T,self.scene.K,*self.scene.size)
        self.select_goal(perturb_image(v.rgb),v.K,GOAL.copy())
    def reset_navigation(self):
        super().reset_navigation()
        self.rows=[];self.qpos=[]
        if blank:self.navigator.database.query_counts.clear()
    def begin(self):
        if self.status in ('running','braking','paused'):return super().begin()
        if self.status!='ready':self.reset()
        if args.mode=='photo':super().begin()
        else:
            self.reset_navigation()
            n=self.navigator
            n.goal=ImageGoal(GOAL.copy(),GOAL.copy(),None)
            self.capture()
            init=PoseEstimate(pose(*START,z=self.config['camera']['body_height_m'])@self.scene.mount,0,0,0.,-1,0.)
            if not n.apply_image_pose(self.frame,init)[1]:raise ValueError('起点初始化失败')
            self.status='running'
        self.record()
    def record(self):
        self.rows.append([self.step_index*self.control_period,*self.plant.xyyaw,*self.navigator.tracker.x,*self.command])
        self.qpos.append(self.plant.data.qpos.copy())
    def tick(self):
        if self.status not in ('running','braking'):return
        super().tick()
        self.record()
        t=self.rows[-1][0]
        if self.step_index%300==0:print(name,t,self.plant.xyyaw,self.visual_counts,flush=True)
        if self.status in ('running','braking') and t>=(65 if blank else 90):self.finish('failed','timeout')
        if self.status in ('reached','failed'):
            est,dist=self.goal_distances
            summary=dict(status=self.status,reason=self.reason,seed=self.seed,start=START,goal=GOAL,seconds=t,
                remaining_m=dist,believed_m=est,contact=self.plant.contact,fallen=self.plant.fallen,
                success=bool(self.status=='reached' and dist<=.22 and not self.plant.contact and not self.plant.fallen),
                visual=self.visual_counts,icp=0,tags=0,stop_m=self.navigator.stopping_radius,
                query_sift_max=max(self.navigator.database.query_counts,default=0) if blank else None)
            obj=dict(summary=summary,trace=self.rows,route=self.navigator.route,landmarks=[])
            print(json.dumps(summary,default=lambda v:v.tolist()),flush=True)
            np.savez_compressed(OUT/(name+'.npz'),qpos=self.qpos)
            (OUT/(name+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist()))
def build():
    if original:return Initial()
    if blank:
        compare.OUT=OUT
        s=compare.Trial(Scene(config()),12014,args.mode=='tags',rear_options=rear_options)
        s.name=name
        # Trial.finish zeroes the command before the final sample on timeout.
        # Log what MuJoCo actually received, including on that last step.
        step,sample=s.plant.step,s.sample
        applied=np.zeros(2)
        def logged_step(command,duration):
            applied[:]=command
            return step(command,duration)
        def logged_sample():
            sample()
            if s.step_index:s.rows[-1][-2:]=applied.tolist()
        s.plant.step=logged_step
        s.sample=logged_sample
        if args.mode=='noicp':
            s.navigator.tracker=compare.Recovery(s.scene.mount,'G','C')
        return s
    office_hall.HERE=OUT
    return office_hall.Office(tags_enabled=args.mode=='tags',rear_options=rear_options)
def main():
    s=build()
    print(title,flush=True)
    if args.headless:
        s.begin()
        while s.status in ('running','braking'):s.tick()
    else:show(s)
def show(s):
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk
    from go2_gs_image_nav.gsnav import live_view
    if original:
        Base=live_view.Application
    elif blank:
        from viewer import Window as Base
    else:
        from office_hall_view import HallApp as Base
    class Demo(Base):
        def __init__(self,root,s):
            super().__init__(root,s)
            root.title('Go2  |  '+('无纹理走廊' if blank else '办公室外走廊')+'  |  '+title)
            self.map.unbind('<Button-1>')
            if original:
                self.scene_view.camera.azimuth,self.scene_view.camera.elevation,self.scene_view.camera.distance=22,-56,3.55
            def labels(w):
                if isinstance(w,ttk.Button) and w.cget('text')=='打开目标图':w.pack_forget()
                if isinstance(w,ttk.Label):
                    t=w.cget('text')
                    if t.startswith('浅色可选目标'):w.configure(text='固定路线 · 起点与目标已设置')
                    if t=='目标照片' and args.mode!='photo':w.configure(text='前视深度 · 伪彩色' if blank else '目标位置参考图')
                for child in w.winfo_children():labels(child)
            labels(root)
            self.notice.set('按空格开始或暂停，点击「重置起点」重放。')
            self.draw_pending=True
        def pause(self):
            if s.status!='braking':super().pause()
        def draw(self):
            super().draw()
            if args.mode=='tags':
                log=s.online.log[1:]
                used=sum(bool(e['obs']) for e in log)
                self.metrics.set(self.metrics.get()+f'\n黑框 {cm:g} cm · 后视 {w}×{h} · 有效观测 {used}/{len(log)} 帧')
            if blank and original:
                self.put_image('goal',self.previews['goal'],depth_color(s.frame.depth_m)[:,:,::-1],(144,108))
            if args.mode=='noicp' and s.status=='running':self.status.set('正在行走 · 几何控制 · ICP 已关闭')
            if original or not blank:
                suffix='无贴标 · ICP 已关闭' if original else 'ICP 融合 '+str(sum(bool(e.get('fused')) for e in s.navigator.tracker.events))+' 次'
                self.metrics.set(self.metrics.get()+'\n'+suffix)
            if s.status in ('reached','failed') and s.goal_distances[1] is not None:
                e=s.goal_distances[1]
                ok=s.status=='reached' and e<=.22 and not s.plant.contact and not s.plant.fallen
                self.status.set(('达标' if ok else '未达标')+f' · 终点误差 {100*e:.1f} cm'+(' · 发生接触' if s.plant.contact else ' · 未检测到碰撞'))
    root=tk.Tk()
    app=Demo(root,s)
    if args.start or args.smoke:root.after(500,app.start)
    if args.smoke:
        def check():
            if s.step_index>=12 or s.status=='failed' or (app.job is None and app.notice.get()):
                app.draw()
                ImageTk.getimage(app.images['world']).save(OUT/(name+'_view.png'))
                print(name,s.status,s.step_index,app.status.get(),app.notice.get(),flush=True)
                app.close()
            else:root.after(200,check)
        root.after(800,check)
        root.after(60000,app.close)
    root.mainloop()
    if args.smoke:assert s.step_index>=12 and s.status=='paused'
if __name__=='__main__':main()
