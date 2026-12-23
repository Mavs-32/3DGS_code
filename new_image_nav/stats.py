from pathlib import Path
import numpy as np, json, csv, sys, collections
out=Path(__file__).resolve().parent/'runs'
verified=json.loads((out/'contact_check.json').read_text())
rows=[]
base=None
for path in [out/k/f'OD_{s}.json' for k in 'ABC' for s in (12014,12015,12016)]:
    d=json.loads(path.read_text())
    if not base:base=d
    assert base['hashes']==d['hashes'] and np.allclose(d['route'],base['route'],rtol=0,atol=1e-12)
    s=d['summary'];t=d['trace'];ev=d['events'];q=np.load(path.with_suffix('.npz'))['qpos']
    assert len(q)==len(t)
    assert s['radius']==.22
    assert np.max(abs(q[:,:2]-np.array([r['actual'][:2] for r in t])))<.005
    assert all(r['actual']==b['actual'] and r['estimated']==b['estimated'] for r,b in zip(t[:20],json.loads((out/'A'/path.name).read_text())['trace'][:20]))
    hits=verified[str(path.relative_to(out))]
    h=s['contact'];c=s['closest']
    assert min(hits.values(),default=None)==(h['t'] if h else None)
    if not h:h={'t':None,'actual':[None,None]}
    e=[r for r in ev if r.get('fused')]
    pre=[r for r in t if r['t']<=24]
    inside=[r for r in t if r['remaining']<=s['radius']]
    print(path.parent.name,s['seed'],hits,'near',round(c['remaining'],4),'est',round(c['believed'],4),'est_min',min(r['believed'] for r in t),'depth',len(e),'rank',collections.Counter(r.get('rank') for r in e))
    rows.append(dict(variant=path.parent.name,seed=s['seed'],time_s=s['elapsed'],reached=s['reached'],inside_22cm=bool(inside),first_inside_s=inside[0]['t'] if inside else '',first_contact_s=h['t'],contact_x_m=h['actual'][0],contact_y_m=h['actual'][1],walls_replayed='+'.join(hits),min_goal_m=c['remaining'],closest_s=c['t'],estimated_distance_at_closest_m=c['believed'],estimated_x_at_closest_m=c['estimated'][0],final_goal_m=s['last']['remaining'],mean_abs_y_first24_m=np.mean([abs(r['actual'][1]) for r in pre]),max_abs_y_to_contact_m=max(abs(r['actual'][1]) for r in t if h['t'] is None or r['t']<=h['t']),visual_accepted=s['visual']['accepted'],depth_fused=len(e),depth_attempts=len(ev),last_depth_attempt_fused_s=e[-1]['t'] if e else '',**{f'reject_{k}':s['depth'].get(k,0) for k in ('few_pairs','no_depth','poor_fit','jump','innovation','degenerate')}))
with (out/'summary.csv').open('w',encoding='utf-8-sig') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
for key in 'ABC':
    print(key,{k:round(float(np.mean([r[k] for r in rows if r['variant']==key and r[k] is not None] or [np.nan])),5) for k in ['contact_x_m','min_goal_m','final_goal_m','mean_abs_y_first24_m','max_abs_y_to_contact_m','depth_fused']})
