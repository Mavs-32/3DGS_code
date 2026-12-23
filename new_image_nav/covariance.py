"""Heteroscedastic visual noise for an SE(2) EKF. No access to ground truth."""
import numpy as np
from gate import ROOT, encode, PoseTracker, wrap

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

class CovTracker(PoseTracker):
    def __init__(self,mount,method):
        super().__init__(mount,mode='tuned',reanchor=False)
        if method not in ('G','H'):raise ValueError(method)
        self.method=method
        self.noise=Noise()
        self.reset()

    def reset(self):
        super().reset()
        self.history=[]
        self.info={}
        self.decision='init'

    def correct(self,estimate,odom,epoch):
        self.info={}
        if self.epoch is not None and epoch!=self.epoch:
            self.decision='stale'
            return False
        if self.last_odometry is None:self.predict(odom,epoch)
        m=self.measurement(estimate,odom)
        if not np.isfinite(m).all():
            self.decision='invalid'
            return False
        now=self.last_odometry.copy()
        if self.x is None:
            self.history=[(m.copy(),now)]
            self.x=m.copy()
            self.P=np.diag(self.noise.fixed[[0,0,1]]).astype(float)
            self.decision='init'
            return True
        n=estimate.inliers
        px=estimate.reprojection_median_px
        x=encode(self.x,m,now,n,n/max(1,estimate.matches),
                 4. if px is None or not np.isfinite(px) else px,self.history)
        self.history=(self.history+[(m.copy(),now)])[-3:]
        variance=self.noise(x) if self.method=='G' else self.noise.fixed
        R=np.diag(variance[[0,0,1]]).astype(float)
        residual=m-self.x
        residual[2]=wrap(residual[2])
        # A large discrepancy that agrees with two previous image motions
        # indicates an uncertain prior. Increase P along the disputed direction.
        consistent=all(x[j] and x[j+1]<.6 and x[j+5]<.14 and x[j+6]<.10 for j in (7,14))
        inflation=bool(n>=25 and np.linalg.norm(residual[:2])>.25 and consistent)
        P=self.P.copy()
        if inflation:P[:2,:2]+=np.outer(residual[:2],residual[:2])
        K=np.linalg.solve((P+R).T,P.T).T
        self.x+=K@residual
        self.x[2]=wrap(self.x[2])
        I=np.eye(3)-K
        post=I@P@I.T+K@R@K.T
        self.P=(post+post.T)*.5
        self.decision='prior_inflated' if inflation else 'weighted'
        self.info=dict(features=x.tolist(),sigma_cm=float(np.sqrt(R[0,0])*100),
                       yaw_sigma_rad=float(np.sqrt(R[2,2])),gain_xy=float((K[0,0]+K[1,1])/2),
                       gain_yaw=float(K[2,2]),gain=K.tolist(),innovation=residual.tolist(),
                       prior_cov=P.tolist(),post_cov=self.P.tolist())
        return True
