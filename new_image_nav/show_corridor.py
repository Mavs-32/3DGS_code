"""Read-only display of the live D trial, with isolated temporary output."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import cv2
import numpy as np
import mujoco as mj
import mujoco.viewer
import trial_tags as trial

HERE = Path(__file__).resolve().parent
CASE = ('D', 20, 'fixed', 12014, 'base')
class Closed(Exception):
    pass

def render_tags(scene, rear, x):
    scene.ngeom = 0
    def square(px, py, z, half, color, rot):
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_BOX, np.array([half,half,.0005]),
                        np.array([px,py,z]), rot, np.array(color, dtype=np.float32))
        scene.ngeom += 1
    if abs(20-x)<5:
        square(20,0,.001,.19,(.04,.76,.43,1),np.eye(3).ravel())
    for quad, card in rear.cards:
        center = quad.mean(axis=0)
        if abs(center[0]-x)>4: continue
        side=rear.side
        right, forward = (quad[1]-quad[0])/(1.5*side), (quad[3]-quad[0])/(1.5*side)
        rot = np.column_stack((forward,right,[0,0,1])).ravel()
        square(*center[:2],.001,.75*side,(1,1,1,1),rot)
        for i,j in np.argwhere(card[66:250:33,66:250:33]==0):
            pt = center + (side/6)*((i-2.5)*forward + (j-2.5)*right)
            square(*pt[:2],.0022,side/12*1.004,(.01,.01,.01,1),rot)

class Screen:
    handle = None
    image = None
    paused = False
    def key(self, key):
        if key == ord('P'): self.paused = not self.paused
    def draw(self, session):
        plant = session.plant
        if self.handle is None:
            self.copy = mj.MjData(plant.model)
            mj.mj_copyData(self.copy, plant.model, plant.data)
            if self.check:
                self.scene = mj.MjvScene(plant.model, maxgeom=1000)
            else:
                self.handle = mj.viewer.launch_passive(plant.model, self.copy, key_callback=self.key,
                                                        show_left_ui=False, show_right_ui=False)
                self.scene = self.handle.user_scn
                with self.handle.lock():
                    cam = self.handle.cam
                    cam.type = mj.mjtCamera.mjCAMERA_FREE
                    cam.azimuth, cam.elevation, cam.distance = 32, -43, 3.4
        x = plant.xyyaw[0]
        est = session.navigator.tracker.x[0]
        visible = ', '.join(map(str,self.online.log[-1]['obs'])) or '-'
        t = session.step_index * session.control_period
        status = (f'Go2   /   20 m   /   {session.status}    {t:.1f} s\n'
                  f'Black edge: {100*self.rear.side:g} cm   Rear: {self.rear.size[0]}x{self.rear.size[1]}\n'
                  f'Tags: {len(self.rear.cards)}    Seen: {visible}\n'
                  f'Estimated X: {est:.2f} m    True X: {x:.2f} m\nP: pause / resume')
        if self.check:
            mj.mj_copyData(self.copy,plant.model,plant.data)
            render_tags(self.scene, self.rear, x)
            return
        view = self.handle
        if not view.is_running(): raise Closed()
        with view.lock():
            mj.mj_copyData(self.copy,plant.model,plant.data)
            render_tags(self.scene, self.rear, x)
            view.cam.lookat[:] = [x-.27,0,.13]
        view.set_texts((mj.mjtFont.mjFONT_SHADOW, mj.mjtGridPos.mjGRID_TOPLEFT, status, ''))
        if self.image is not None:
            view.set_images((mj.MjrRect(12,12,320,240), self.image))
        view.sync()
        while self.paused:
            if not view.is_running(): raise Closed()
            time.sleep(.04)
            view.sync()

def main(check,options,smoke=False):
    ui = Screen()
    ui.check = check
    class Rear(trial.Rear):
        def __init__(self,scene,cfg,stress,seed):
            # The analytic renderer caches pixel rays. Never touch the front camera.
            if options['size'] and scene.size!=options['size']:
                scene=trial.Hall(cfg)
            super().__init__(scene,cfg,stress,seed,**options)
            if self.size!=scene.size:
                scene.size=self.size
                scene.v,scene.u=np.indices(self.size[::-1],dtype=float)
            ui.rear = self
        def frame(self,*a):
            f = super().frame(*a)
            assert f.rgb.shape[:2]==self.size[::-1]
            ui.image = cv2.resize(f.rgb,(320,240),interpolation=cv2.INTER_AREA)
            return f
    class Online(trial.Online):
        def __init__(self,*a):
            super().__init__(*a)
            ui.online = self
    class Session(trial.live_sim.Session):
        def tick(self):
            if not self.step_index: ui.draw(self)
            start = time.monotonic()
            super().tick()
            ui.draw(self)
            if smoke and self.step_index>=45:
                print('已验证 MuJoCo 窗口与后视画面',ui.rear.size,len(ui.rear.cards),flush=True)
                raise Closed()
            if not check: time.sleep(max(0,self.control_period-(time.monotonic()-start)))
    with tempfile.TemporaryDirectory(prefix='go2-live-') as directory:
        dest=Path(directory)/'runs_fixed'
        dest.mkdir()
        gallery=HERE/'runs_fixed/views'
        if gallery.is_dir(): (dest/'views').symlink_to(gallery)
        try:
            with patch.multiple(trial,REC=Path(directory),Rear=Rear,Online=Online),patch.object(trial.live_sim,'Session',Session):
                trial.run(CASE)
            if check:
                file = next(dest.glob('*.json'))
                run = json.loads(file.read_text())
                size=ui.rear.size
                cm=100*ui.rear.side
                old={ (320,240):'',(640,480):'hd' }.get(size)
                path=HERE/'tag-size'/f'{old}{cm:g}'/'runs_fixed'/file.name
                if size==(320,240) and cm==30:path=HERE/'runs_fixed'/file.name
                if old is not None and path.exists():
                    base=json.loads(path.read_text())
                    assert run['trace']==base['trace'] and run['marks']==base['marks']
                    print('Archived trace and observations match')
                m=run['marks'][1:]
                print('usable',sum(bool(e['obs']) for e in m),'/',len(m),'distance cm',round(100*run['summary']['last']['remaining'],2))
                s=run['summary']
                import csv
                with (HERE/'tag-size/tag-size.csv').open(encoding='utf-8-sig') as f:
                    for row in list(csv.reader(f))[1:]:
                        if row[0]==f'{size[0]}×{size[1]}' and float(row[1])==cm:
                            actual=[len(m),sum(bool(e['obs']) for e in m),sum(len(e['obs'])>=2 for e in m),
                                    round(100*s['last']['remaining'],2),bool(s['contact']),
                                    bool(s['reached'] and not s['contact'] and not s['fallen']),s['seed']]
                            assert list(map(str,actual))==row[3:],(actual,row)
                            print('与历史尺寸实验表一致')
                print('导航达标' if s['reached'] and not s['contact'] and not s['fallen'] else '导航未达标','碰撞',bool(s['contact']))
                print('仿真记录检查 PASS', len(run['trace']), 'frames,',len(ui.rear.cards),'markers')
            else:
                print('演示结束，关闭 MuJoCo 窗口即可退出。',flush=True)
                while ui.handle.is_running():
                    ui.handle.sync()
                    time.sleep(.05)
        except Closed:
            pass
        finally:
            if ui.handle is not None: ui.handle.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--smoke',action='store_true')
    from tag_options import add_tag_options,settings
    add_tag_options(parser)
    args=parser.parse_args()
    main(args.check,settings(parser,args),args.smoke)
