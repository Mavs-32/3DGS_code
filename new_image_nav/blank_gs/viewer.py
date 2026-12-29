"""Show the live experiment with the standard Go2 Tk window."""
import tkinter as tk
from tkinter import ttk
from unittest.mock import patch
from go2_gs_image_nav.gsnav import live_view
from office_hall_view import HallView
from scene_gs import depth_color

class Window(live_view.Application):
    def __init__(self,root,s):
        with patch.object(live_view,'SceneView',HallView):
            super().__init__(root,s)
        mode='后视贴标与滑动窗口' if s.tags_enabled else '无贴标'
        root.title('Go2  |  无纹理 3DGS 走廊  |  '+mode)
        self.map.unbind('<Button-1>')
        def update(w):
            if isinstance(w,ttk.Button) and w.cget('text')=='打开目标图':w.pack_forget()
            if isinstance(w,ttk.Label):
                t=w.cget('text')
                if t=='目标照片':w.configure(text='前视深度 · 伪彩色')
                if t=='当前子目标':w.configure(text='后视 RGB' if s.tags_enabled else '后视未启用')
                if t.startswith('浅色可选目标'):w.configure(text='目标在 10.5 m，端墙在 24 m。灰色前视画面为均匀材质。')
                if t.startswith('3DGS 扫描场景'):w.configure(text='3DGS 合成走廊 · Go2 跟随视角')
                if t.startswith('蓝线为实际轨迹'):w.configure(text='蓝线为实际轨迹，橙线为规划，绿圈为估计位置。')
            for child in w.winfo_children():update(child)
        update(root)
        self.notice.set('空格键暂停 / 继续，拖动左图旋转视角。')
        root.after(100,lambda:print('窗口已就绪',flush=True))
    def pause(self):
        if self.session.status!='braking':super().pause()
    def draw(self):
        s=self.session
        super().draw()
        self.put_image('goal',self.previews['goal'],depth_color(s.frame.depth_m)[:,:,::-1],(144,108))
        if s.rear_rgb is not None:
            self.put_image('subgoal',self.previews['subgoal'],s.rear_rgb,(144,108))
        else:self.put_image('subgoal',self.previews['subgoal'],s.frame.rgb*0,(144,108))
        for m in s.rear.truth:
            x,y=self.world_to_pixel((m['x'],m['y']))
            self.map.create_rectangle(x-2,y-2,x+2,y+2,fill='#7929a6',outline='white',tags='live')
        tr=s.navigator.tracker
        if tr.x is not None:
            x,y=self.world_to_pixel(tr.x)
            self.map.create_oval(x-7,y-7,x+7,y+7,outline='#00a279',width=2,tags='live')
            self.metrics.set(self.metrics.get()+f'\n机身 X　估计 {tr.x[0]:.2f} m  /  实际 {s.plant.xyyaw[0]:.2f} m'+
                f'\n前视 SIFT {s.counts[-1]}　ICP 融合 {sum(bool(e.get("fused")) for e in tr.events)} 次'+
                f'　地标 {s.online.count} 个')
        if s.status=='running':
            self.status.set('正在行走 · '+('后视贴标与滑动窗口' if s.tags_enabled else '无贴标对照'))
        if s.status in ('reached','failed'):
            e=s.goal_distances[1]
            ok=s.status=='reached' and e<=.22 and not s.plant.contact and not s.plant.fallen
            self.status.set(('达标' if ok else '未达标')+f' · 终点误差 {e*100:.1f} cm'+(' · 发生接触' if s.plant.contact else ' · 无碰撞'))

def launch(session):
    root=tk.Tk()
    app=Window(root,session)
    root.after(500,app.start)
    root.mainloop()
