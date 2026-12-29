"""Synchronized third-person physics replay. Annotations are added after the runs."""
from functools import lru_cache
import subprocess,sys,json
import mujoco as mj
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from scene_gs import HERE,START,GOAL,gridmap
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from rear import DICT
out=HERE/'results'
demo=HERE.parent/'demo_runs'
first='blank_noicp' if '--controlled' in sys.argv else 'blank_original'
collision=json.loads((demo/(first+'_verified.json')).read_text())['first_contact']
paths=[demo/first,out/'H_12014',out/'D_12014']
runs=[json.loads(p.with_suffix('.json').read_text()) for p in paths]
joints=[np.load(p.with_suffix('.npz'))['qpos'] for p in paths]
assert all(len(a['trace'])==len(q) and a['summary']['seed']==12014 for a,q in zip(runs,joints))
plant=Go2Plant(gridmap(),START)
m,d=plant.model,plant.data
m.geom_matid[plant.ground_id]=-1
m.geom_rgba[plant.ground_id]=[.48,.52,.54,1]
for k in plant.obstacles:m.geom_rgba[k]=[.4,.47,.51,.55]
r=mj.Renderer(m,height=368,width=592)
cam=mj.MjvCamera()
cam.distance,cam.azimuth,cam.elevation=3.45,52,-56
opt=mj.MjvOption()
opt.geomgroup[:]=0
opt.geomgroup[0]=opt.geomgroup[2]=1
ident=np.eye(3).ravel()
def box(pt,size,color,R=ident):
    geom=r.scene.geoms[r.scene.ngeom]
    mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_BOX,np.array(size),np.array(pt),R,np.array(color,np.float32))
    r.scene.ngeom+=1
@lru_cache(None)
def pixels(tag):
    marker=cv2.aruco.generateImageMarker(DICT,tag,180)
    return np.argwhere(marker[15::30,15::30]==0)
def view(i,k):
    run=runs[i]
    d.qpos[:]=joints[i][k]
    mj.mj_forward(m,d)
    x,y=d.qpos[:2]
    cam.lookat[:]=[x-.10,0,.1]
    r.update_scene(d,camera=cam,scene_option=opt)
    box([GOAL[0],0.,.0006],[.018,.8,.0005],[.96,.56,.05,1])
    for a in run['landmarks']:
        if a['t']>run['trace'][k][0] or abs(a['x']-x)>3:continue
        yaw=run['trace'][round(a['t']*30)][3]
        c,s=np.cos(yaw),np.sin(yaw)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        pt=np.array([a['x'],a['y'],.002])
        box(pt,[.225,.225,.0006],[1,1,1,1],R.ravel())
        for row,col in pixels(a['id']):
            box(pt+R@[(row-2.5)*.05,(col-2.5)*.05,.0015],[.0252,.0252,.0007],[.01,.01,.01,1],R.ravel())
    return Image.fromarray(r.render())
@lru_cache(None)
def font(size):
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',size)
def frame(k):
    img=Image.new('RGB',(1920,880),'#102338')
    p=ImageDraw.Draw(img)
    def text(x,y,s,n=26,c='#f3f8fd'):
        p.text((x,y),s,font=font(n),fill=c,anchor='lm')
    text(36,52,'无纹理 3DGS 走廊    /    Go2 定位对照',39)
    text(1380,52,'MuJoCo 物理回放    2×       %4.1f s'%(k/30),27,'#9bc1d7')
    for i,(a,q) in enumerate(zip(runs,joints)):
        j=min(k,len(q)-1)
        x=36+i*628
        accent=('#ffa59d','#ffc689','#6ce3cc')[i]
        title=('初版神经网络' if first=='blank_original' else '几何控制')+' · 无贴标、无 ICP'
        text(x,124,(title,'几何控制 · 仅 ICP','几何控制 · ICP ＋ 在线贴标与滑窗')[i],29,accent)
        img.paste(view(i,j),(x,162))
        t,X,Y,_,est,_,_,_,_=a['trace'][j]
        status='行走中'
        if i==0 and t>=collision:status='已碰墙'
        if k>=len(q)-1:status=['碰墙 · 超时','已停 · 未达标','已停 · 达标'][i]
        text(x,581,status,28,accent)
        text(x+350,581,'仿真时间   %.1f s'%t,24)
        text(x,634,'距目标    %.2f m'%np.hypot(X-GOAL[0],Y),26)
        text(x+295,634,'横向偏移    %.2f m'%abs(Y),26)
        count=sum(z['t']<=t and bool(z.get('fused')) for z in a.get('icp',[]))
        text(x,686,'ICP 融合   %d 次'%count,24)
        text(x+295,686,'地标   %d 个'%sum(z['t']<=t for z in a['landmarks']),24)
        def px(v):return int(x+8+v*44)
        p.line((px(0),752,px(13),752),fill='#486079',width=6)
        p.line((px(0),752,px(X),752),fill=accent,width=6)
        p.line((px(10.5),731,px(10.5),773),fill='#ffad42',width=5)
        p.ellipse((px(X)-9,743,px(X)+9,761),fill=accent)
    text(36,828,'橙线仅在回放中标注目标位置（10.5 m）。达标条件为停车时距目标不超过 22 cm 且全程无碰撞、无跌倒。',25,'#b5ccdb')
    text(1602,828,'随机种子   12014',24,'#b5ccdb')
    return img
try:
    dest=demo/('three_way' if first=='blank_original' else 'controlled')
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1920x880','-pix_fmt','rgb24','-r','15','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest.with_suffix('.mp4'))],stdin=subprocess.PIPE)
    last=max(map(len,joints))-1
    for k in range(0,last,4):
        img=frame(k)
        if k%400==0:print(k,flush=True)
        proc.stdin.write(img.tobytes())
    img=frame(last)
    img.save(dest.with_suffix('.png'))
    for _ in range(42):proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert not proc.wait()
finally:r.close()
