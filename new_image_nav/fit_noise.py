import json
import numpy as np
import torch
from torch import nn
from train import examples,unpack,ROOT


# Historical offline baseline only. Navigation does not import this module.
# Skip the current EKF innovation: a biased prior need not mean a bad image.
def select(x):
    return np.concatenate((x[...,:3],x[...,7:]),axis=-1)

class Noise:
    def __init__(self,path=ROOT/'noise.npz'):
        with np.load(path,allow_pickle=False) as file:
            self.p=dict(file)
        self.fixed=self.p['fixed']

    def __call__(self,x):
        p=self.p
        z=np.clip((select(x)-p['mean'])/p['sd'],-6,6)
        for k in range(3):
            z=z@p[f'w{k}'].T+p[f'b{k}']
            if k<2:z=np.tanh(z)
        return np.exp(np.clip(z+p['offset'],p['lo'],p['hi']))

TRAIN=tuple(map(int,json.loads((ROOT/'counts.json').read_text())))
assert len(TRAIN)==12 and not set(TRAIN)&{0,2,5}

def data(rows):
    x,a,b=unpack(rows)
    return x,np.stack((a,b),axis=1)

def measure(net,rows):
    x,y=data(rows)
    result={}
    for key,v in [('G',net(x)),('H',np.broadcast_to(net.fixed,y.shape))]:
        nll=.5*((np.log(v)+y/v)*[2,1]).sum(axis=1)
        result[key]=dict(n=len(x),avg_nll=float(nll.mean()),rms_pred_cm=float(100*np.sqrt(2*v[:,0].mean())),
            rms_obs_cm=float(100*np.sqrt(2*y[:,0].mean())),coverage95=float(np.mean(2*y[:,0]<=5.991*v[:,0])))
    return result

def main():
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    clean=[r for c in TRAIN for r in examples(c,1,variance=True)]
    allrows=[r for c in TRAIN for r in examples(c,48,variance=True)]
    assert (len(clean),len(allrows))==(662,31776)
    x,y=data(allrows)
    z=select(x)
    mean=z.mean(0)
    sd=z.std(0).clip(.01)
    X=torch.from_numpy(np.clip((z-mean)/sd,-6,6))
    Y=torch.tensor(y,dtype=torch.float32)
    lo=np.log(np.square([.005,.003])).astype('float32')
    hi=np.log(np.square([.60,.50])).astype('float32')
    fixed=np.clip(data(clean)[1].mean(0),np.exp(lo),np.exp(hi))
    offset=np.log(fixed).astype('float32')
    net=nn.Sequential(nn.Linear(24,24),nn.Tanh(),nn.Linear(24,12),nn.Tanh(),nn.Linear(12,2))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    def logvar(t):
        return (net(t)+torch.from_numpy(offset)).clamp(torch.from_numpy(lo),torch.from_numpy(hi))
    weights=torch.tensor([2.,1.])
    for _ in range(32):
        for b in torch.randperm(len(Y)).split(128):
            lv=logvar(X[b])
            loss=.5*((lv+Y[b]*torch.exp(-lv))*weights).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    p=dict(mean=mean,sd=sd,lo=lo,hi=hi,offset=offset,fixed=fixed)
    for k,j in enumerate((0,2,4)):
        p[f'w{k}']=net[j].weight.detach().numpy()
        p[f'b{k}']=net[j].bias.detach().numpy()
    out=ROOT/'runs'/'training'
    out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'noise.npz',**p)
    model=Noise(out/'noise.npz')
    np.testing.assert_allclose(model(x[:500]),logvar(X[:500]).exp().detach().numpy(),rtol=1e-5,atol=1e-8)
    val=examples(5,1,variance=True)
    stress=examples(5,17,variance=True)[len(val):]
    metrics=dict(routes=TRAIN,pairs=len(clean),samples=len(allrows),fixed_sigma=np.sqrt(fixed).tolist(),
                 validation=measure(model,val),stress=measure(model,stress))
    (out/'noise_metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
