"""Compare the two office corridor runs without changing the experiment."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from go2_gs_image_nav.gsnav.live_sim import ROOT
from go2_gs_image_nav.navigation_map import NavigationMap
home=Path(__file__).resolve().parent
runs=[json.loads((home/f'office_hall_{k}test.json').read_text()) for k in ('no_tags_','')]
a,b=runs
assert not a['tags'] and not a['marks'] and not a['summary']['fused']
assert a['route']==b['route'] and a['summary']['start']==b['summary']['start'] and a['summary']['goal']==b['summary']['goal']
grid=NavigationMap.load(ROOT/'assets/test2_corridor/navigation.npz')
goal=np.array(a['summary']['goal'])
img=Image.new('RGB',(1560,865),'#f6f9fa')
draw=ImageDraw.Draw(img)
def label(x,y,t,n=28,c='#183447'):
    draw.text((x,y),t,font=ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n),fill=c,anchor='lm')
colors=['#135ba6','#b4540b']
label(54,56,'办公室外走廊  /  两次实际行走轨迹',40)
label(55,112,'同一起终点与规划路线   ·   随机种子 12014   ·   仅切换在线贴标和滑动窗口',25,'#506a77')
for i,run in enumerate(runs):
    info=run['summary']
    track=np.array(run['trace'])[:,1:3]
    assert abs(np.linalg.norm(track[-1]-goal)-info['remaining_m'])<1e-7
    assert bool(grid.free[tuple(grid.cells(track).T)].all())==info['free']
    print(info)
    x=995+269*i
    draw.line((x,60,x+42,60),fill=colors[i],width=7)
    label(x+52,60,('无贴标','贴标＋滑窗')[i],28,colors[i])
def marker(pt,r,col):
    x,y=pt
    draw.ellipse((x-r,y-r,x+r,y+r),fill=col,outline='white',width=3)
left,top=54,164
w,h=1452,302
scale=120
x0,y0=-11.85,-2.02
v,u=np.indices((h,w))
cells=grid.cells(np.dstack([x0+u/scale,y0-v/scale]))
rgb=np.full((h,w,3),[49,69,82],np.uint8)
for m,c in [(grid.floor,[137,156,164]),(grid.free,[225,234,230]),(grid.obstacles,[134,98,79])]:
    rgb[m[cells[:,:,0],cells[:,:,1]]]=c
img.paste(Image.fromarray(rgb),(left,top))
def to_map(pt):
    return left+(pt[0]-x0)*scale,top+(y0-pt[1])*scale
def to_zoom(pt):
    return 1120+(pt[0]-goal[0])*560,660-(pt[1]-goal[1])*560
label(55,526,'停车点放大图',33)
label(55,580,'圆心为目标，虚线表示 22 cm 达标范围',24)
for t in range(0,360,10):
    draw.arc((1120-123,660-123,1120+123,660+123),t,t+6,fill='#658285',width=3)
draw.line((663,660,1490,660),fill='#d4dfe3',width=2)
draw.line((1120,507,1120,815),fill='#d4dfe3',width=2)
for i,d in enumerate(runs):
    track=np.array(d['trace'])[:,1:3]
    pts=[to_map(p) for p in track]
    draw.line(pts,fill=colors[i],width=8 if i==0 else 4)
    tail=[to_zoom(p) for p in track if p[0]>goal[0]-.79]
    draw.line(tail,fill=colors[i],width=6)
    marker(tail[-1],11,colors[i])
    s=d['summary']
    label(55,659+65*i,('无贴标','贴标＋滑窗')[i],28,colors[i])
    label(284,659+65*i,f"{s['remaining_m']*100:.1f} cm",30,colors[i])
    label(470,659+65*i,'有接触' if s['contact'] else '无碰撞',26,colors[i])
marker(to_map(d['summary']['start']),10,'#117366')
marker(to_map(goal),10,'#d02c4b')
marker(to_zoom(goal),10,'#d02c4b')
label(1140,694,'目标',22,'#bc2844')
label(55,815,'MuJoCo 单次对照仿真  /  轨迹取自机身实际坐标',22,'#506a77')
img.save(home/'office_hall_comparison.png')
img.resize((780,433)).save(home/'office_hall_comparison_small.png')
