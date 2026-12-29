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
runs=[json.loads((out/(g+'_12014.json')).read_text()) for g in 'HD']
joints=[np.load(out/(g+'_12014.npz'))['qpos'] for g in 'HD']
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
    img=Image.new('RGB',(1280,760),'#102338')
    p=ImageDraw.Draw(img)
    def text(x,y,s,n=22,c='#f3f8fd'):
        p.text((x,y),s,font=font(n),fill=c,anchor='lm')
    text(36,46,'无纹理 3DGS 走廊   /   Go2 定位对照',32)
    text(858,46,'MuJoCo 物理回放    2×     %.1f s'%(k/30),22,'#9bc1d7')
    for i,(a,q) in enumerate(zip(runs,joints)):
        j=min(k,len(q)-1)
        x=36+i*616
        accent=('#ffbf87','#6ce3cc')[i]
        text(x,107,('无贴标','在线贴标 ＋ 滑动窗口')[i],26,accent)
        text(x+382,107,('已停车' if k>=len(q)-1 else '行走中')+'   %.1f s'%(j/30),20)
        img.paste(view(i,j),(x,143))
        t,X,Y,_,est,_,_,_,_=a['trace'][j]
        text(x,551,'实际 X   %.2f m'%X,23,accent)
        text(x+240,551,'估计 X   %.2f m'%est,23)
        text(x,603,'距目标   %.2f m'%np.hypot(X-GOAL[0],Y),23)
        if i:text(x+240,603,'已放地标   %d 个'%sum(z['t']<=t for z in a['landmarks']),23)
        def px(v):return int(x+8+v*44)
        p.line((px(0),658,px(13),658),fill='#486079',width=5)
        p.line((px(0),658,px(X),658),fill=accent,width=5)
        p.line((px(10.5),641,px(10.5),675),fill='#ffad42',width=4)
        p.ellipse((px(X)-8,650,px(X)+8,666),fill=accent)
    text(36,716,'橙线为回放标注的 10.5 m 目标位置，机器人相机中没有这条线。',20,'#b5ccdb')
    text(1024,716,'随机种子   12014',20,'#b5ccdb')
    return img
try:
    if '--preview' in sys.argv:
        frame(906).save(HERE/'preview.png')
    else:
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1280x760','-pix_fmt','rgb24','-r','30','-i','-','-an','-c:v','libx264','-threads','3','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(HERE/'Go2-comparison.mp4')],stdin=subprocess.PIPE)
        last=max(map(len,joints))-1
        for k in range(0,last+1,2):
            img=frame(k)
            if k%240==0:print(k,flush=True)
            proc.stdin.write(img.tobytes())
        img=frame(last)
        img.save(HERE/'stop.png')
        for _ in range(66):proc.stdin.write(img.tobytes())
        proc.stdin.close()
        assert not proc.wait()
finally:r.close()
