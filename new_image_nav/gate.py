"""Neural update gate. Inference only sees pose estimates, odometry and visual quality."""
from pathlib import Path
import math
import numpy as np
from go2_gs_image_nav.navigator import PoseTracker
from go2_gs_image_nav.geometry import inverse,wrap

ROOT=Path(__file__).resolve().parent

def motion(a,b):
    delta=inverse(a)@b
    return np.array([delta[0,3],delta[1,3],math.atan2(delta[1,0],delta[0,0])])

def relative(a,b):
    x,y=b[:2]-a[:2]
    c,s=math.cos(a[2]),math.sin(a[2])
    return np.array([c*x+s*y,c*y-s*x,wrap(b[2]-a[2])])

def encode(prior,m,odom,n,ratio,px,history):
    err=relative(prior,m)
    x=[math.log1p(n),ratio,min(4.,px),*np.abs(err),np.linalg.norm(err[:2])]
    for k in (1,2,3):
        if len(history)<k:
            x.extend([0.]*7)
            continue
        prev,old=history[-k]
        pred=motion(old,odom)
        diff=relative(prev,m)-pred
        diff[2]=wrap(diff[2])
        x.extend([1.,np.linalg.norm(pred[:2]),abs(pred[2]),*np.abs(diff),np.linalg.norm(diff[:2])])
    return np.asarray(x,dtype=np.float32)
