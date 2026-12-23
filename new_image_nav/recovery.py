"""Online calibration from synchronized pose pairs, plus optional depth fallback."""
from collections import deque
import numpy as np
from go2_gs_image_nav.geometry import inverse, pose, wrap
from covariance import CovTracker

def flat(T):
    return np.array([*T[:2,3], np.arctan2(T[1,0],T[0,0])])

def local(a,b):
    return flat(inverse(pose(*a))@pose(*b))

class Recovery(CovTracker):
    def __init__(self,mount,variant,depth_mode="C"):
        if depth_mode not in ("A","B","C"):raise ValueError(depth_mode)
        self.depth_mode=depth_mode
        self.variant=variant
        self.min_pairs=3 if variant=='O3' else 5
        super().__init__(mount,'G')

    def reset(self):
        super().reset()
        self.anchors=deque(maxlen=18)
        self.samples=deque(maxlen=100)
        self.scale=1.
        self.turn=0.
        self.missing=False
        self.events=[]
        self.pending_depth=None

    def correct(self,estimate,odom,epoch):
        ok=super().correct(estimate,odom,epoch)
        if not ok:return False
        self.missing=False
        if 'O' not in self.variant or estimate.inliers<25:return True
        # Match at capture time, before EKF fusion. Compare nearly straight chords.
        vis=flat(estimate.T_navigation_camera@inverse(self.T_base_camera))
        raw=flat(odom)
        for v0,o0 in self.anchors:
            a,b=local(v0,vis),local(o0,raw)
            if not (0.85<b[0]<2.6 and abs(b[1])<.35 and abs(b[2])<.4):continue
            ratio=a[0]/b[0]
            drift=wrap(a[2]-b[2])/np.linalg.norm(b[:2])
            if .70<ratio<1.35 and abs(drift)<.10 and abs(a[1]-b[1])<.18:
                self.samples.append((ratio,drift))
        self.anchors.append((vis,raw))
        if len(self.samples)>=self.min_pairs:
            self.scale,self.turn=np.median(self.samples,axis=0)
        return True

    def predict(self,T,epoch):
        active=self.epoch==epoch and self.x is not None and self.missing and 'O' in self.variant and len(self.samples)>=self.min_pairs
        if not active:return super().predict(T,epoch)
        # Scale only the body-forward increment. Keep raw odometry for delayed image poses.
        delta=inverse(self.last_odometry)@T
        delta[0,3]*=self.scale
        yaw_corr=self.turn*np.linalg.norm((inverse(self.last_odometry)@T)[:2,3])
        result=super().predict(self.last_odometry@delta@pose(0,0,yaw_corr,z=0.),epoch)
        self.last_odometry=T.copy()
        return result

    def miss(self,frame,renderer,now,delay):
        self.missing=True
        row=dict(t=now,scale=self.scale,turn=self.turn,pairs=len(self.samples))
        self.events.append(row)
        if 'D' in self.variant:
            from depth import align
            result=align(frame,self.x.copy(),renderer,row,mode=self.depth_mode)
            if result is not None:
                self.pending_depth=(now+delay,result,row)

    def flush(self,now):
        if self.pending_depth is None or self.pending_depth[0]>now+1e-6:return
        _,res,row=self.pending_depth
        self.pending_depth=None
        if not self.missing:return
        from depth import fuse
        fuse(self,res,row)
