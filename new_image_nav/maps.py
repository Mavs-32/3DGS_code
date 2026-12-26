"""Offline path charts made from the actual 30 Hz logs."""
import json,math,base64,zlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
def load(name):return json.loads((ROOT/'runs_fixed'/f'{name}.json').read_text())
S=2
W,H=1680,1270
canvas=Image.new('RGB',(S*W,S*H),'#ffffff')
d=ImageDraw.Draw(canvas)
ink='#112c42';muted='#466379'; grid='#dbe6ec';wall='#7b94a6';plan='#9154ac';actual='#007d80'; orange='#d37b08';red='#ce4041';blue='#2063be'
@lru_cache(None)
def font(sz,b):
    return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',int(sz*S),index=2 if b else 0)
def text(x,y,s,sz=23,col=ink,b=0,a='lm'):
    d.text((x*S,y*S),s,font=font(sz,b),fill=col,anchor=a)
def rect(x,y,w,h,fill):
    d.rectangle((x*S,y*S,(x+w)*S,(y+h)*S),fill)
def line(pts,color,w):
    d.line([(round(S*x),round(S*y)) for x,y in pts],fill=color,width=round(S*w),joint='curve')
def circle(x,y,r,fill,stroke=None,width=1):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill,stroke,round(S*width))
def goal(x,y,r):
    circle(x,y,r,None,red,2.6)
    for dx,dy in [(1,0),(0,1)]:line([(x-dx*7,y-dy*7),(x+dx*7,y+dy*7)],red,3)
def tag(x,y):
    rect(x-5.5,y-5.5,11,11,'#fff')
    rect(x-4.5,y-4.5,9,9,orange)
def dash(pts,c,width=2.3,period=17):
    tot=0
    for (x,y),(a,b) in zip(pts,pts[1:]):
        dist=math.hypot(a-x,b-y)
        i=0
        while i<dist-1e-7:
            v=(i+tot)%period
            v=0 if period-v<1e-7 else v
            j=min(dist,i+max(1e-5,(period*.57 if v<period*.57 else period)-v))
            if v<period*.57:line([(x+i*(a-x)/dist,y+i*(b-y)/dist),(x+j*(a-x)/dist,y+j*(b-y)/dist)],c,width)
            i=j
        tot+=dist
names=['A_20_fixed_12014_base','D_20_fixed_12014_base','D_20_fixed_12014_bias']
titles=['原算法，无标记','动态贴标＋滑动窗口','动态贴标＋滑动窗口，深度偏大 2%']
captions=['碰墙后超时','停车达标','提前停车']
def drawmap(log,l,cy,w,lower,zoom):
    p=w/(21-lower)
    v=.8*p
    xy=lambda pt:(l+(pt[0]-lower)*p,cy-pt[1]*p)
    rect(l,cy-v,w,2*v,'#f3f8fa')
    ticks=[19,19.5,20,20.5,21] if zoom else [0,5,10,15,20,21]
    for x in ticks:
        xx=xy([x,0])[0]
        line([(xx,cy-v),(xx,cy+v)],grid,1.5)
        if zoom or cy>580:text(xx,cy+v+23,f'{x:g}',19,muted,0,'mm')
    if zoom:
        for y in [-.4,0,.4]:
            yy=cy-y*p
            line([(l,yy),(l+w,yy)],grid,1)
            if y:text(l+5,yy-14,f'{y:+.1f}',16,muted)
    line([(l,cy-v),(l+w,cy-v),(l+w,cy+v),(l,cy+v)],wall,5)
    if not zoom:line([(l,cy-v),(l,cy+v)],wall,5)
    pts=[xy(pt) for pt in log['route'] if pt[0]>=lower]
    tr=[xy(r['actual']) for r in log['trace'] if r['actual'][0]>=lower]
    line(tr,actual,4.6 if zoom else 4)
    dash(pts,plan,2.5 if zoom else 2)
    for m in log['landmarks']:
        if m['x']>=lower:tag(*xy([m['x'],m['y']]))
    if not zoom:
        x,y=tr[0]
        circle(x,y,6,blue,'white',1.5)
    x,y=tr[-1]
    circle(x,y,8 if zoom else 6,actual,'white',2)
    gx,gy=xy((20,0))
    if zoom:
        goal(gx,gy,p*.22)
        text(gx,gy+.22*p+22,'目标',19,red,1,'mm')
    else:goal(gx,gy,p*.22)
    if zoom and log['summary']['contact']:
        tx,ty=xy(log['summary']['contact']['actual'])
        line([(tx,ty-12),(tx,ty-48),(tx-28,ty-48)],red,2)
        text(tx-36,ty-50,'首次碰墙',18,red,1,'rm')
    return v
def static():
    text(56,52,'Go2 走廊行走轨迹对比',40,ink,1)
    text(1625,54,'仿真俯视图   /   目标 20 m   /   里程低估 14%   /   种子 12014',23,muted,0,'rm')
    line([(56,116),(108,116)],actual,5);text(120,116,'实际轨迹',23)
    dash([(290,116),(340,116)],plan,3);text(353,116,'规划路线',23)
    tag(536,116);text(554,116,'贴码中心',23)
    circle(737,116,6,blue);text(753,116,'出发点',23)
    circle(916,116,8,actual,'white',1.5);text(934,116,'机身最终位置',23)
    goal(1185,116,13);text(1211,116,'目标与 22 cm 验收范围',23)
    for i,key in enumerate(names):
        log=load(key); tr=log['trace']; last=tr[-1]
        y=178+184*i
        text(56,y,f'0{i+1}   {titles[i]}',25,ink,1)
        note=f"{len(log['landmarks'])} 张码    ·    " if i else ''
        text(1623,y,note+captions[i]+f"    ·    距目标 {100*last['remaining']:.2f} cm",23,actual if i==1 else red,1,'rm')
        drawmap(log,58,y+82,1564,-1,False)
    text(56,764,'终点放大',30,ink,1)
    text(1624,764,'横轴为前进距离，纵轴为横向偏移，单位均为米',21,muted,0,'rm')
    for i,key in enumerate(names):
        log=load(key);last=log['trace'][-1];x,y=last['actual'][:2]
        l=58+i*534
        text(l,821,f'0{i+1}    '+['无标记','动态贴标','动态贴标，深度偏大 2%'][i],22,ink,1)
        drawmap(log,l,1003,496,18.5,True)
        text(l+248,1224,f'机身中心  ( {x:.3f},  {y:+.3f} )',21,muted,0,'mm')
    canvas.resize((W,H),Image.Resampling.LANCZOS).save(ROOT/'results_fixed/paths.png')
if __name__=='__main__':static()
