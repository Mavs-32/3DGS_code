import json
from pathlib import Path
import numpy as np
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.gsnav.live_sim import ROOT
grid=NavigationMap.load(ROOT/'assets/test2_corridor/navigation.npz')
D=Path(__file__).resolve().parent
files=[D/'fixed.json',D/'photo.json',D.parent/'office_hall_no_tags_test.json',D.parent/'office_hall_test.json']
def read(p):
    r=json.loads(p.read_text())
    s=r['summary']
    a=np.array(r['trace'],dtype=float)
    xy=a[:,1:3]
    d=np.linalg.norm(xy-s['goal'],axis=1)
    assert abs(d[-1]-s['remaining_m'])<1e-6
    if 'min_m' in s:assert abs(np.min(d)-s['min_m'])<1e-6
    outside=[v[0] for v in a if not grid.is_free(v[1:3])]
    err=np.linalg.norm(a[:,4:6]-xy,axis=1)
    print(p.name, 'first outside',outside[:1],'end free',grid.is_free(xy[-1]),'end in map',grid.in_bounds(grid.cells(xy[-1])), 'min dist',d.min(),'at',a[d.argmin(),0],'xy span',xy.min(axis=0),xy.max(axis=0),'end err',err[-1],'max err',err.max())
    return s,a,err
if __name__=='__main__':
    for p in files:
        if p.exists():read(p)
