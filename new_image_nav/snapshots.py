"""Re-create recorded sensor frames via physics replay and the original sensor seed."""
from walk import Hall,BASE,load_config,hallmap,START,ROOT
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from rear import Rear,Reader
import json,cv2,numpy as np
def export():
    p=ROOT/'runs_fixed/D_20_fixed_12014_base.json'
    d=json.loads(p.read_text())
    cfg=load_config(BASE/'config/recommended_10_15.json')
    camera=Rear(Hall(cfg),cfg,'base',12014)
    plant=Go2Plant(hallmap(),START)
    plant.initialise()
    reader=Reader()
    saved=[]
    for j,row in enumerate(d['trace']):
        if j:plant.step(row['cmd'],1/30)
        if j%6 or j//6>=len(d['marks']):continue
        m=d['marks'][j//6]
        assert m['t']==row['t']
        if j:
            # Body tilt/height retained by the odometry model, translation and yaw cancel in Reader.
            f=camera.frame(plant,plant.transform)
            obs=dict(reader.read(f,row['estimated'][2]))
            ids=sorted(int(i) for i in m['obs'])
            assert set(ids)==set(obs)
            if (len(saved)==0 and len(ids)==1) or (len(saved)==1 and len(ids)==2) or (len(saved)==2 and 1 not in ids and 2 in ids and len(ids)==1):
                name=f'rear{len(saved)}.png'
                assert cv2.imwrite(str(ROOT/'results_fixed'/name),cv2.cvtColor(f.rgb,cv2.COLOR_RGB2BGR))
                saved.append(dict(t=m['t'],ids=ids,name=name))
        if m['drop']:camera.release(m['drop'],plant.xyyaw,row['t'])
    assert len(saved)==3
    print('All image ID sets agree',saved)
    (ROOT/'results_fixed/frames.json').write_text(json.dumps(saved))
if __name__=='__main__': export()
