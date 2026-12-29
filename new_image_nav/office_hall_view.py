"""Office corridor preset on the upstream Tk / MuJoCo window."""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
from PIL import ImageTk
from unittest.mock import patch
import numpy as np
from go2_gs_image_nav.gsnav import live_view
from go2_gs_image_nav.gsnav.scene_view import SceneView, GaussianMap, HeightSlice, GaussianRenderer

class DecoratedScan:
    """For the external view only. Draw the cards before compositing the robot."""
    def __init__(self, scan, session):
        self.scan, self.session = scan, session
    def render(self, *args):
        view = self.scan.render(*args)
        rear = self.session.rear
        if rear.cards:
            old = view.rgb.copy()
            rear(view,view.K)
            # Restore foreground scan surfaces above the floor.
            T = view.T_navigation_camera
            v,u = np.nonzero(np.any(view.rgb!=old,axis=2))
            K = view.K
            heights = T[2,3] + view.depth_m[v,u] * (T[2,2] +
                T[2,0]*(u-K[0,2])/K[0,0] + T[2,1]*(v-K[1,2])/K[1,1])
            mask = (heights>.18) & (view.alpha[v,u]>.9)
            view.rgb[v[mask],u[mask]] = old[v[mask],u[mask]]
        return view

class HallView(SceneView):
    def __init__(self,s):
        super().__init__(s)
        self.camera.azimuth,self.camera.elevation,self.camera.distance=22,-56,3.55
        frame = self.scan.frame
        self.cutaway=DecoratedScan(GaussianRenderer(HeightSlice(GaussianMap(self.scan_path),frame,1.55),frame),s)
        self.scan=DecoratedScan(self.scan,s)

class HallApp(live_view.Application):
    def __init__(self,root,s):
        with patch.object(live_view,'SceneView',HallView):
            super().__init__(root,s)
        mode='在线贴标与滑动窗口' if s.tags_enabled else '无贴标对照'
        root.title('Go2 · 办公室外走廊  |  3DGS + MuJoCo  |  '+mode)
        self.map.unbind('<Button-1>')
        def configure(w):
            if isinstance(w,ttk.Button) and w.cget('text')=='打开目标图':
                w.pack_forget()
            if isinstance(w,ttk.Label):
                text=w.cget('text')
                if text=='当前子目标': w.configure(text='后视 RGB · 地标' if s.tags_enabled else '后视已关闭')
                if text.startswith('浅色可选目标'): w.configure(text='固定路线 · 仅走办公室外走廊，起终点已设置')
                if text.startswith('蓝线为实际轨迹'): w.configure(text='橙线为规划，蓝线为实际轨迹。'+('紫色方块为已放地标。' if s.tags_enabled else ''))
            for child in w.winfo_children():configure(child)
        configure(root)
        self.notice.set('点击「开始 / 继续」运行。可用空格键暂停。')
        root.after(50,lambda:print('办公室外走廊窗口已就绪',root.winfo_width(),root.winfo_height(),flush=True))

    def pause(self):
        if self.session.status!='braking':super().pause()

    def draw(self):
        s=self.session
        super().draw()
        if s.rear_rgb is not None:
            self.put_image('subgoal',self.previews['subgoal'],s.rear_rgb,(144,108))
        else:
            self.put_image('subgoal',self.previews['subgoal'],np.zeros((108,144,3),np.uint8))
        for c in s.rear.truth:
            x,y=self.world_to_pixel((c['x'],c['y']))
            self.map.create_rectangle(x-2.5,y-2.5,x+2.5,y+2.5,fill='#7828b0',outline='white',tags='live')
        seen=s.online.log[-1]['obs'] if s.online.log else {}
        if s.tags_enabled:
            self.metrics.set(self.metrics.get()+'\n已放地标 '+str(s.online.count)+'　后视识别 ID '+(', '.join(map(str,seen)) or '—')+
                             '　滑动窗口 '+str(min(30,len(s.online.log)))+' 帧')
        else:
            self.metrics.set(self.metrics.get()+'\n无贴标对照 · 前向视觉 + 里程计 + EKF，失配时尝试 ICP')
        if s.seconds>8 and seen and not getattr(self,'saved',False):
            self.saved=True
            target=Path(__file__).resolve().parent
            ImageTk.getimage(self.images['world']).save(target/'office_hall_world.png')
            ImageTk.getimage(self.images['subgoal']).save(target/'office_hall_rear.png')
            print('已渲染办公室走廊与后视相机',s.seconds,seen,flush=True)
        if s.status=='reached':
            self.status.set(f'已停车 · 实际距终点 {s.goal_distances[1]*100:.1f} cm'+(' · 有接触' if s.plant.contact else ''))
            self.notice.set('点击「重置起点」可重新演示。')
        if s.status=='running' and s.visual_issue:
            self.status.set('正在导航 · 前视未匹配时尝试深度 ICP')

def run(session,autostart):
    root=tk.Tk()
    app=HallApp(root,session)
    if autostart:root.after(450,app.start)
    root.mainloop()
