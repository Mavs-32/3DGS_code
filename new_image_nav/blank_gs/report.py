"""Single reporting figure from logged sensor images, traces and audited CSV."""
from pathlib import Path
import json,csv
from functools import lru_cache
import numpy as np
from PIL import Image,ImageDraw,ImageFont
here=Path(__file__).resolve().parent
out=here/'results'
im=Image.new('RGB',(1600,1070),'#f5f8fa')
p=ImageDraw.Draw(im)
navy='#163148';grey='#4c6879';orange='#ba4d11';green='#007871'
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def txt(x,y,t,n=28,c=navy,a='lm'):p.text((x,y),t,font=font(n),fill=c,anchor=a)
txt(60,68,'无纹理走廊中的 Go2 停车误差',45)
txt(1535,68,'MuJoCo  /  3DGS     ·     目标 10.5 m',29,grey,'rm')
for i,(src,label) in enumerate(zip(['front','depth','rear'],['前视 RGB　零个 SIFT 特征点','前视深度　紫色为无效区域','后视 RGB　行走中放置的地标'])):
    x=60+510*i
    im.paste(Image.open(out/f'D_12014_{src}.png').resize((455,341)),(x,127))
    txt(x,502,label,26)
txt(60,559,'同一时刻的传感器画面    /    种子 12014，仿真第 6 秒',24,grey)
p.line((60,606,1535,606),fill='#c1d4df',width=2)
txt(60,664,'机身停止后到目标点的距离',34)
txt(1535,664,'同一条路线  ·  三组配对试验  ·  单位为厘米',24,grey,'rm')
with open(out/'metrics.csv') as f:rows=list(csv.DictReader(f))
px=lambda x:286+6.32*x
for j,seed in enumerate(('12014','12015','12016')):
    y=750+j*103
    txt(60,y,'种子 '+seed,24,grey)
    for i,g in enumerate('HD'):
        r=next(a for a in rows if a['seed']==seed and a['group']==g)
        color=[orange,green][i]
        yy=y-19+38*i
        v=float(r['error_cm'])
        p.rounded_rectangle((px(0),yy-11,px(v),yy+11),radius=4,fill=color)
        txt(px(max(22,v))+16,yy,f"{v:.1f}  "+['无贴标','贴标＋滑窗'][i],23,color)
for y in range(706,1000,14):
    p.line((px(22),y,px(22),y+7),fill=navy,width=2)
txt(px(22),1029,'22 cm 达标线',23,grey,'mm')
txt(1535,1029,'两组均启用里程计、前向视觉定位、EKF 和深度 ICP',23,grey,'rm')
im.save(here/'comparison.png')
im.resize((800,535)).save(here/'small.png')
