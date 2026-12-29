import json, torch,numpy as np
from scene_gs import gridmap, START, GOAL, HERE
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
torch.set_num_threads(1)
out=HERE.parent/'demo_runs'
for name in ['blank_original','blank_noicp']:
    data=json.loads((out/(name+'.json')).read_text())
    q=np.load(out/(name+'.npz'))['qpos']
    sim=Go2Plant(gridmap(),START)
    sim.initialise()
    first=None
    rows=np.asarray(data['trace'])
    assert len(rows)==len(q)
    for k,row in enumerate(rows):
        if k:sim.step(row[-2:],1/30)
        if first is None and sim.contact:first=k/30
        assert np.max(abs(sim.data.qpos-q[k]))<1e-8,(k,name)
        assert np.max(abs(sim.xyyaw-row[1:4]))<1e-8
    s=data['summary']
    assert s['contact']==sim.contact and s['fallen']==sim.fallen and s['icp']==0
    assert abs(s['remaining_m']-np.linalg.norm(sim.xyyaw[:2]-GOAL))<1e-8
    print('PASS',name,first,s['status'],s['remaining_m'],abs(rows[:,2]).max(),flush=True)
    (out/(name+'_verified.json')).write_text(json.dumps(dict(first_contact=first,lateral_max=abs(rows[:,2]).max())))
