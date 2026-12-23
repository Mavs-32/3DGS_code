"""Replay logged controls with original physics. Label contacts at 200 Hz."""
from pathlib import Path
import json,sys,numpy as np,mujoco
from unittest.mock import patch
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
out=Path(__file__).resolve().parent/'runs'

import walk
mjstep=mujoco.mj_step
results={}
for path in sorted(out.glob('?/OD_*.json')):
    d=json.loads(path.read_text())
    q=np.load(path.with_suffix('.npz'))['qpos']
    plant=Go2Plant(walk.hallmap(),walk.START)
    plant.initialise()
    assert np.allclose(plant.data.qpos,q[0],rtol=0,atol=1e-12)
    walls={}
    for i in plant.obstacles:
        x,y,_=plant.model.geom_pos[i]
        walls[i]='end' if x>20 else 'start' if x<0 else 'right' if y<0 else 'left'
    hits={}
    def recorded_step(m,data):
        mjstep(m,data)
        for c in data.contact:
            for i in (c.geom1,c.geom2):
                if i in walls:hits.setdefault(walls[i],row['t'])
    with patch.object(mujoco,'mj_step',recorded_step):
        for j,row in enumerate(d['trace'][1:],1):
            plant.step(row['cmd'],1./30)
            assert np.allclose(plant.data.qpos,q[j],atol=1e-11,rtol=0), (j,abs(plant.data.qpos-q[j]).max())
    first=d['summary']['contact']
    assert min(hits.values(),default=None)==(first['t'] if first else None)
    results[str(path.relative_to(out))]=hits
    print(path,hits,flush=True)
(out/'contact_check.json').write_text(json.dumps(results,indent=2))
