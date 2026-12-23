"""Generate causal training examples from simulated trajectories."""
import json, math
import numpy as np
from gate import ROOT,encode,motion,wrap

def examples(case,count,*,variance=False):
    d=json.loads((ROOT/'data'/f'{case}.json').read_text())
    assert d['task']['case']==case and case in (4,6,8,5,*range(10,31))
    rows=d['rows']
    assert len(rows)>=15
    rng=np.random.default_rng(4130+case)
    out=[]
    for rep in range(count):
        init=rows[0]
        prior=np.array(init['visual'])
        last=np.array(init['odom'])
        history=[(prior.copy(),last)]
        remaining=0
        for row in rows[1:]:
            m=np.array(row['visual'])
            odom=np.array(row['odom'])
            dx,dy,da=motion(last,odom)
            c,s=math.cos(prior[2]),math.sin(prior[2])
            prior+=np.array([dx*c-dy*s,dx*s+dy*c,da])
            prior[2]=wrap(prior[2])
            if rep:
                # Replay synthetic tracking jumps and occasional wrong visual associations.
                if rng.random()<.05:
                    angle=rng.uniform(-np.pi,np.pi)
                    prior[:2]+=rng.uniform(.10,.60)*np.array([np.cos(angle),np.sin(angle)])
                if not remaining and rng.random()<.085:
                    remaining=int(rng.choice([1,1,1,2,3]))
                    angle=rng.uniform(-np.pi,np.pi)
                    offset=rng.uniform(.09,.55)*np.array([np.cos(angle),np.sin(angle)])
                    rot=rng.normal(0,.045)
                if remaining:
                    m[:2]+=offset
                    m[2]+=rot
                    remaining-=1
                m[:2]+=rng.normal(0,.008,2)
            x=encode(prior,m,odom,row['n'],row['n']/max(1,row['matches']),4. if row['px'] is None else row['px'],history)
            # Ground truth is used only for the target, never for features or replay policy.
            truth=np.array(row['truth'][:2])
            before=np.linalg.norm(prior[:2]-truth)
            after=np.linalg.norm(m[:2]-truth)
            if variance:
                angle=wrap(m[2]-row['truth'][2])
                out.append((x,after**2/2,angle**2))
            else:
                out.append((x,before,after))
            history=(history+[(m.copy(),odom)])[-3:]
            last=odom
            if not rep or rng.random()<.78:prior=m.copy()
    return out

def unpack(records):
    x,b,a=zip(*records)
    return np.stack(x),np.array(b),np.array(a)
