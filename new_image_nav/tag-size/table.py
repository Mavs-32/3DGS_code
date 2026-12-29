from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import csv
from functools import lru_cache
home=Path(__file__).resolve().parent
data=list(csv.reader((home/'tag-size.csv').open(encoding='utf-8-sig')))[1:]
im=Image.new('RGB',(1800,1012),'#F6F9FC')
d=ImageDraw.Draw(im)
ink='#112E45';muted='#486579';green='#006C63';red='#B13628'
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Hiragino Sans GB.ttc',n)
def text(x,y,t,n=29,c=ink,al='lm',b=0):d.text((x,y),t,font=font(n),fill=c,anchor=al,stroke_width=b)
text(60,69,'地标尺寸与后视分辨率如何影响停车精度？',51,b=1)
text(62,139,'20 米合成走廊   /   MuJoCo   ·   ICP ＋ 在线贴标与滑动窗口   ·   种子 12014   ·   每组 1 次',28,muted)
cols=[160,361,565,800,1035,1240,1438,1634]
d.rounded_rectangle((55,193,1745,262),radius=10,fill=ink)
for x,t in zip(cols,['后视分辨率','黑框边长','含白边边长','有效帧 / 总帧','有效帧占比','多码帧','终点误差','导航结果']):text(x,228,t,28,'white','mm')
for i,row in enumerate(data):
    res,side,full,frames,used,multi,err,hit,ok,seed=row
    y=299+68*i
    bg=('#E1F1FC' if side=='5' else ('white' if i%2 else '#EFF4F8'))
    d.rectangle((55,y-33,1745,y+33),fill=bg)
    if i==6:d.line((55,y-34,1745,y-34),fill='#7995A9',width=3)
    if side=='5':d.rectangle((55,y-33,63,y+33),fill='#1778B2')
    for j,(x,t) in enumerate(zip(cols,[res,side+' cm',full+' cm',used+' / '+frames,f'{int(used)/int(frames):.1%}',multi,err+' cm','达标' if ok=='True' else ('碰撞超时' if hit=='True' else '停车超差')])):
        text(x,y,t,28,ink if j<7 else (green if ok=='True' else red),'mm',int(side=='5' and j in (1,4,6)))
d.rounded_rectangle((55,842,1745,920),radius=12,fill='#D7EFEB')
text(82,881,'同为 5 cm 黑框，分辨率从 320×240 提高到 640×480 后，有效帧占比从 18.3% 升至 73.4%。',32,green,b=1)
text(60,964,'有效帧至少含一个可用地标。多码帧至少含两个。达标要求实际停车距离不超过 22 cm，全程无碰撞、无跌倒。',25,muted)
im.save(home/'tag-size.png')
im.resize((900,506),Image.Resampling.LANCZOS).save(home/'preview.png')
