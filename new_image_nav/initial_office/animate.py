from check import D,files,read,grid,np
from PIL import Image,ImageDraw,ImageFont
runs=[read(p) for p in files]
goal=np.array(runs[0][0]['goal'])
assert all(s.get('seed',12014)==12014 and s['goal']==goal.tolist() and s['start']==runs[0][0]['start'] for s,_,_ in runs)
colors=['#c63837','#8a42bc','#135ba6','#b4540b']
names=['初版 · 给定坐标','初版 · 照片定位','改进版 · 无贴标','改进版 · 贴标＋滑窗']
img=Image.new('RGB',(1560,958),'#f6f9fa')
draw=ImageDraw.Draw(img)
def label(x,y,t,n=26,c='#183447',anchor='lm'):
    draw.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n),fill=c,anchor=anchor)
def marker(pt,r,col):
    x,y=pt
    draw.ellipse((x-r,y-r,x+r,y+r),fill=col,outline='white',width=3)
label(54,56,'办公室外走廊  /  初版和改进版的实际行走轨迹',40)
label(55,112,'MuJoCo  ·  同一起终点  ·  种子 12014  ·  浅色为可通行区，虚线圈为距目标 22 cm 的范围',25,'#506a77')
left,top,w,h=54,158,1452,373
x0,y0=-11.85,-1.98
scale=113
v,u=np.indices((h,w))
cells=grid.cells(np.dstack([x0+u/scale,y0-v/scale]))
rgb=np.full((h,w,3),[49,69,82],np.uint8)
valid=(cells>=0).all(-1)&(cells<np.array(grid.free.shape)).all(-1)
a,b=cells[valid].T
for m,c in [(grid.floor,[137,156,164]),(grid.free,[225,234,230]),(grid.obstacles,[134,98,79])]:
    mask=valid.copy()
    mask[valid]=m[a,b]
    rgb[mask]=c
img.paste(Image.fromarray(rgb),(left,top))
def xy(pt):return left+(pt[0]-x0)*scale,top+(y0-pt[1])*scale
import subprocess
base=img.copy()
def frame(t):
    global img,draw
    img=base.copy()
    draw=ImageDraw.Draw(img)
    label(1500,56,f'2× 回放     {t:4.1f} s',28,'#506a77','rm')
    parts=[]
    for i,(s,tr,err) in enumerate(runs):
        j=max(1,np.searchsorted(tr[:,0],t+1e-6,side='right'))
        part=tr[:j]
        parts.append((s,part,err[:j]))
        pts=[xy(p) for p in part[:,1:3]]
        if len(pts)>1:draw.line(pts,fill=colors[i],width=9 if i%2==0 else 4)
    for i,(s,tr,err) in enumerate(parts):marker(xy(tr[-1,1:3]),11 if i%2==0 else 8,colors[i])
    marker(xy(s['start']),10,'#117366')
    x,y=xy(goal)
    for deg in range(0,360,30):
        r=scale*.22
        draw.arc((x-r,y-r,x+r,y+r),deg,deg+18,fill='#142c39',width=3)
    marker((x,y),7,'#142c39')
    label(x-77,y+11,'目标',21)
    label(55,583,'行走与停车结果',32)
    label(853,583,'定位误差随时间变化（米）',32)
    for x,txt in zip([55,376,505,682],['版本与输入','用时','距目标','状态']):label(x,645,txt,23,'#506a77')
    for i,(s,tr,err) in enumerate(parts):
        y=696+i*52
        draw.line((56,y,94,y),fill=colors[i],width=7)
        label(109,y,names[i],25,colors[i])
        label(376,y,f"{tr[-1,0]:.1f} s",25)
        label(505,y,f"{100*np.linalg.norm(tr[-1,1:3]-goal):.1f} cm",25)
        ok=s['remaining_m']<=.22 and not s['contact'] and not s['fallen']
        if t+1e-6<s['seconds']:label(682,y,'行走中',24,'#506a77')
        else:label(682,y,'达标' if ok else '未达标',25,'#107968' if ok else '#b22c31')
    for k in range(5):
        y=850-k*53
        draw.line((927,y,1498,y),fill='#d4dfe3',width=2)
        label(911,y,f'{k/2:g}',20,'#506a77','rm')
        label(927+k*142,877,f'{k*12.5:g} s',20,'#506a77','mm')
    for i,(s,tr,e) in enumerate(parts):
        if len(e)>1:draw.line([(927+568*u/50,850-106*z) for u,z in zip(tr[:,0],e)],fill=colors[i],width=4)
    label(55,924,'定位误差为估计位置与仿真真值之间的距离。初版停车触发半径 22 cm，改进版 12 cm。每组各跑一次。',23,'#506a77')
    return img
dst=D.parent/'demo_runs'/'office.mp4'
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s','1560x958','-pix_fmt','rgb24','-r','15','-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
for k in range(351):
    im=frame(min(k/7.5,46.6))
    proc.stdin.write(im.tobytes())
for _ in range(42):proc.stdin.write(im.tobytes())
proc.stdin.close()
assert not proc.wait()
