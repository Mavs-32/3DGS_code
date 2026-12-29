"""Replay logged controls, check experiment invariants and export per-run CSV."""
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
from scene_gs import PLY,gridmap,START,GOAL,HERE
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from go2_gs_image_nav.localization import Features
import torch
import cv2
torch.set_num_threads(1)
root=HERE/'results'
digest=hashlib.sha256(PLY.read_bytes()).hexdigest()
det=Features()
ref=json.loads((root/'references.json').read_text())
assert max(v[2] for v in ref)==0
assert len(ref)==24
def check(p):
    run=json.loads(p.read_text())
    s=run['summary']
    assert digest==s['scene_sha256']
    trace=np.array(run['trace'])
    poses=np.load(p.with_suffix('.npz'))['qpos']
    assert len(poses)==len(trace)
    assert s['stop_m']==.12 and np.allclose(s['goal'],GOAL) and np.allclose(s['start'],START)
    assert len(run['sift'])==s['frames'] and max(run['sift'])==0
    assert len(run['query_sift'])==s['visual']['no_match'] and not any(run['query_sift'])
    assert not (s['visual']['accepted'] or s['visual']['rejected'])
    assert len(run['icp'])==s['visual']['no_match']
    assert not len(det.extract(cv2.imread(str(root/(p.stem+'_front.png')))[:,:,::-1])[0])
    assert (len(run['marks'])>0)==s['enabled']
    assert (len(run['landmarks'])>0)==s['enabled']
    if s['enabled']:
        for r in run['marks']:
            for key in r['obs']:
                assert run['landmarks'][int(key)-1]['t']<r['t']
    plant=Go2Plant(gridmap(),START)
    plant.initialise()
    for j,row in enumerate(trace):
        if j:plant.step(row[-2:],1/30)
        assert np.max(abs(plant.data.qpos-poses[j]))<1e-9,(p,j)
        assert np.max(abs(plant.xyyaw-row[1:4]))<1e-9,(p,j)
    assert bool(plant.fallen)==s['fallen'] and bool(plant.contact)==s['contact']
    err=np.linalg.norm(plant.xyyaw[:2]-GOAL)
    assert abs(err-s['remaining_m'])<1e-9
    assert s['success']==(s['status']=='reached' and not plant.contact and not plant.fallen and err<=.22)
    ranks=[r.get('rank',0) for r in run['icp'] if r.get('fused')]
    print('PASS',p.stem,len(trace),round(100*err,2),'cm',s['contact'],s['success'],flush=True)
    return run['route'],dict(group=p.stem[0],seed=s['seed'],seconds=s['seconds'],error_cm=round(100*err,3),
        x_m=round(plant.xyyaw[0],5),y_m=round(plant.xyyaw[1],5),max_abs_y_cm=round(s['max_lateral']*100,2),
        accepted=s['visual']['accepted'],miss=s['visual']['no_match'],sift_max=s['max_sift'],frames=s['frames'],
        icp_fused=len(ranks),rank_two=ranks.count(2),tags=s['tags'],tag_updates=s['fused'],
        hit=int(s['contact']),fell=int(s['fallen']),passed=int(s['success']))
if __name__=='__main__':
    rows=[]
    original=None
    for seed in range(12014,12017):
        for g in 'HD':
            p=root/f'{g}_{seed}.json'
            if not p.exists() and '--partial' in sys.argv:continue
            route,row=check(p)
            if original is not None:assert np.allclose(route,original,atol=1e-12,rtol=0)
            if g=="H": paired=route
            elif (root/f"H_{seed}.json").exists():assert paired==route
            original=route
            rows.append(row)
    if len(rows)==6:
        with (root/'metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        for g in 'HD':
            group=[r for r in rows if r['group']==g]
            print(g,{k:sum(r[k] for r in group) for k in ('passed','hit','frames','icp_fused','rank_two','miss')},
                  np.mean([r['error_cm'] for r in group]),np.mean([r['seconds'] for r in group]))
