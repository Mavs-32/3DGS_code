"""Check every simulated trajectory and aggregate metrics using ground truth only offline."""
from pathlib import Path
from unittest.mock import patch
import numpy as np, json, csv, itertools,sys
root=Path(__file__).resolve().parent
runs=root/'runs_fixed'
art=root/'results_fixed'
art.mkdir(exist_ok=True)
cases=[(20,'fixed'),(10,'fixed'),(20,'vary'),(10,'vary'),(20,'high'),(13,'fixed')]
letters='AHCD'
def verify(path):
    import walk,mujoco
    from go2_gs_image_nav.gsnav.quadruped import Go2Plant
    d=json.loads(path.read_text())
    q=np.load(path.with_suffix('.npz'))['qpos']
    p=Go2Plant(walk.hallmap(),walk.START)
    p.initialise()
    assert np.allclose(p.data.qpos,q[0],atol=1e-11,rtol=0)
    assert len(q)==len(d['trace'])
    mjstep=mujoco.mj_step
    hits={}
    walls={}
    for i in p.obstacles:
        x,y,_=p.model.geom_pos[i]
        walls[i]='end' if x>20 else 'start' if x<0 else 'right' if y<0 else 'left'
    def step(m,data):
        mjstep(m,data)
        for c in data.contact:
            for i in (c.geom1,c.geom2):
                if i in walls:hits.setdefault(walls[i],row['t'])
    with patch.object(mujoco,'mj_step',step):
        for j,row in enumerate(d['trace'][1:],1):
            p.step(row['cmd'],1/30)
            assert np.max(abs(p.data.qpos-q[j]))<1e-10,(path,j)
            assert np.max(abs(p.xyyaw-row['actual']))<1e-10,(path,j)
    s=d['summary']
    assert min(hits.values(),default=None)==(s['contact']['t'] if s['contact'] else None)
    return path.stem,hits

from window import Chain, Window
from statistics import mean
from collections import defaultdict
stresses=['base','n1','n3','place','bias','joint']
def expected():
    return {f'{g}_{x}_{b}_{seed}_{j}' for g in letters for x,b in cases
            for seed in (12014,12015,12016) for j in (stresses if x==20 and g in 'CD' else ['base'])}

def analyze(files):
    refs={}
    out=[]
    for p in files:
        d=json.loads(p.read_text())
        s=d['summary']
        a=d['trace']
        g,x,b,seed,j=s['group'],s['goal_m'],s['profile'],s['seed'],s['stress']
        assert refs.setdefault((x,seed),d['route'])==d['route']
        assert abs(s['trigger']-(.22 if g=='A' else .12))<1e-8 and s['radius']==.22
        assert s['reached']==(s['status']=='reached' and a[-1]['remaining']<=.22)
        tags=d['landmarks']
        logs=d['marks']
        assert bool(logs)==bool(tags)==(g in 'CD')
        visible=set()
        dr=0.
        ndrop=0
        residuals=[]
        for k,m in enumerate(logs):
            dr+=m['dx']
            if m['drop']:
                assert k==0 or dr>=.8
                ndrop+=1
                assert ndrop==m['drop']==tags[ndrop-1]['id'] and tags[ndrop-1]['t']==m['t']
                dr=0.
            else: assert dr<.8 or ndrop==49
            if 'fused_at' in m:assert .15<=m['fused_at']-m['t']<.2
            ix=round(m['t']*30)
            assert abs(a[ix]['t']-m['t'])<1e-5
            for ident,z in m['obs'].items():
                obj=tags[int(ident)-1]
                assert obj['t']<m['t']
                visible.add(int(ident))
                residuals.append(100*(z-(a[ix]['actual'][0]-obj['x'])))
        assert ndrop==len(tags)
        xx=[abs(r['estimated'][0]-r['actual'][0])*100 for r in a]
        out.append(dict(case=p.stem,group=g,goal=x,profile=b,seed=seed,stress=j,trigger_cm=round(100*s['trigger']),
               success=int(s['reached'] and not s['contact'] and not s['fallen']),status=s['status'],
               collision=int(bool(s['contact'])),fallen=int(s['fallen']),seconds=s['elapsed'],
               final_cm=100*a[-1]['remaining'],signed_x_cm=100*(a[-1]['actual'][0]-x),mean_abs_x_cm=mean(xx),
               peak_x_cm=max(xx),drop=ndrop,seen=len(visible),multi=sum(len(m['obs'])>=2 for m in logs),
               fused=s['fused'],obs=len(residuals),signed_obs_cm=mean(residuals) if residuals else '',
               abs_obs_cm=mean(map(abs,residuals)) if residuals else '',sift=s['visual']['accepted']))
    return out

def write(name,rows):
    with (art/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,5) if type(v)==float else v for k,v in r.items()})

def table(rows):
    result=[]
    for j,g in [('all',g) for g in letters]+list(itertools.product(stresses,'CD')):
        sel=[r for r in rows if r['group']==g and ((j=='all' and r['stress']=='base') or
             (j==r['stress'] and r['goal']==20))]
        if not sel:continue
        mean_key=lambda k:mean(r[k] for r in sel)
        item=dict(suite=j,group=g,n=len(sel),ok=sum(r['success'] for r in sel),
            hits=sum(r['collision'] for r in sel),end_cm=mean_key('final_cm'),x_mae_cm=mean_key('mean_abs_x_cm'),
            worst_cm=max(r['final_cm'] for r in sel),signed_cm=mean_key('signed_x_cm'),tags=mean_key('drop'))
        print(j,g,item['ok'],'/',len(sel),'hits',item['hits'],'end, mae, max, signed, tags',
              *[round(k,2) for k in list(item.values())[5:]],flush=True)
        result.append(item)
    return result

if __name__=='__main__':
    files=sorted(runs.glob('*_*.json'))
    if '--partial' not in sys.argv: assert {p.stem for p in files}==expected()
    rows=analyze(files)
    summ=table(rows)
    if '--partial' not in sys.argv:
        write('episodes.csv',rows)
        write('summary.csv',summ)
    if '--replay' in sys.argv:
        from multiprocessing import get_context
        results={}
        with get_context('spawn').Pool(4) as pool:
            for k,v in pool.imap_unordered(verify,files):
                results[k]=v
                if len(results)%20==0:print('verified',len(results),flush=True)
        (art/'replay.json').write_text(json.dumps(results,sort_keys=True,indent=1))
        print('All',len(results),'replays agree.')
