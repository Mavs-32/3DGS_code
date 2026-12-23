"""Projective point-to-plane ICP of a depth frame against one map rendering.
Only depth, intrinsics, sensor extrinsics and odometric attitude/height enter.
"""
import numpy as np
from go2_gs_image_nav.geometry import pose, inverse, transform, wrap

def align(frame,x,renderer,row,mode="A"):
    if mode not in ("A","B","C"):raise ValueError(mode)
    K=frame.K
    h,w=frame.depth_m.shape
    def reject(reason):
        row['reject']=reason
        return None
    v,u=np.mgrid[2:h-2:3,2:w-2:3]
    z=frame.depth_m[v,u]
    good=frame.valid[v,u] & (z>.22)&(z<7)&np.isfinite(z)
    if good.sum()<150:return reject('no_depth')
    # SE(2) estimate plus tilt and height from odometry. No global plant pose.
    O=frame.T_odometry_base
    attitude=inverse(pose(*O[:2,3],np.arctan2(O[1,0],O[0,0]),z=0.))@O
    T=pose(*x,z=0.)@attitude@frame.T_base_camera
    T[:2,3]-=x[:2]   # world axes, local origin at the estimated robot
    camera=T.copy()
    camera[:2,3]+=x[:2]
    ref=renderer.render(camera,K,w,h)
    def lift(u,v,z):
        return transform(T,np.stack([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z],axis=-1))
    live=lift(u[good],v[good],z[good])
    vv,uu=np.indices((h,w))
    Z=ref.depth_m
    target=lift(uu,vv,Z)
    l,r,b,a=[np.roll(target,j,axis=k) for k,j in [(1,2),(1,-2),(0,2),(0,-2)]]
    normals=np.cross(r-l,a-b)
    length=np.linalg.norm(normals,axis=-1)
    normals/=np.maximum(length[...,None],1e-12)
    valid=(ref.alpha>.8)&(Z>.2)&(Z<8)&(length>1e-7)&(abs(normals[...,2])<.85)
    valid&=(np.linalg.norm(r-l,axis=-1)<.16)&(np.linalg.norm(a-b,axis=-1)<.16)
    step=np.zeros(3)
    for it in range(9):
        X=transform(pose(*step,z=0.),live)
        cam=transform(inverse(T),X)
        uu=np.rint(K[0,0]*cam[:,0]/np.maximum(.1,cam[:,2])+K[0,2]).astype(int)
        vv=np.rint(K[1,1]*cam[:,1]/np.maximum(.1,cam[:,2])+K[1,2]).astype(int)
        idx=np.where((uu>=2)&(vv>=2)&(uu<w-2)&(vv<h-2)&(cam[:,2]>.2))[0]
        xj,yj=uu[idx],vv[idx]
        idx=idx[valid[yj,xj] & (abs(cam[idx,2]-Z[yj,xj])<.24)]
        if len(idx)<110:return reject('few_pairs')
        xj,yj=uu[idx],vv[idx]
        N=normals[yj,xj]
        err=((X[idx]-target[yj,xj])*N).sum(1)
        J=np.c_[N[:,:2],N[:,1]*(X[idx,0]-step[0])-N[:,0]*(X[idx,1]-step[1])]
        weights=1/(1+(err/.04)**2)
        H=(J.T*weights)@J
        # Keep the original spectral criteria, applying them to each mode.
        if mode=="C":
            eig,V=np.linalg.eigh(H/weights.sum())
            keep=eig>=max(.006,eig[-1]/1500.)
            if not keep.any():return reject('degenerate')
            U=V[:,keep]
            row['rank']=int(keep.sum())
        else:
            eig=np.linalg.eigvalsh(H/weights.sum())
            if mode=="A" and (eig[0]<.006 or eig[-1]/eig[0]>1500):return reject('degenerate')
            keep=np.ones(3,dtype=bool)
        grad=J.T@(weights*err)
        if keep.all():
            inc=-np.linalg.solve(H+np.eye(3)*.01,grad)
        else:
            inc=-U@((U.T@grad)/(eig[keep]*weights.sum()+.01))
        if np.linalg.norm(step[:2]+inc[:2])>.28 or abs(step[2]+inc[2])>.14:
            return reject('jump')
        if np.linalg.norm(inc)<.00025 or it==8:break
        step+=inc
    med=float(np.median(abs(err)))
    row.update(pairs_depth=len(idx),median_cm=100*med,shift=step.tolist(),weak=eig[0])
    if med>.045 or np.linalg.norm(inc)>.015:return reject('poor_fit')
    # Correlated pixels: retain a noise floor, downweight weak geometric directions.
    D=np.diag([.025**2,.025**2,.015**2])
    if keep.all():
        R=D+max(.006,med)**2*np.linalg.inv(H/weights.sum())/10
        return x,step,R,np.eye(3) if mode=="C" else None
    R=U.T@D@U+np.diag(max(.006,med)**2/eig[keep]/10)
    row['observed_fraction']=np.diag(U@U.T).tolist()
    return x,U@(U.T@step),R,U

def fuse(tr,res,row):
    x,step,R,U=res
    shift=step.copy()
    shift[:2]+=(pose(0,0,step[2])[:2,:2]-np.eye(2))@(tr.x[:2]-x[:2])
    P=tr.P
    if U is None:
        if shift@np.linalg.solve(P+R,shift)>16.27:
            row['reject']='innovation'
            return
        K=np.linalg.solve((P+R).T,P.T).T
        tr.x+=K@shift
        tr.x[2]=wrap(tr.x[2])
        I=np.eye(3)-K
        post=I@P@I.T+K@R@K.T
        tr.P=(post+post.T)/2
        row['fused']=True
        return
    H=U.T
    innovation=H@shift
    S=H@P@U+R
    if innovation@np.linalg.solve(S,innovation)>16.27:
        row['reject']='innovation'
        return
    # Project the gain as well so even correlated P cannot shift a null mode.
    K=(U@H)@np.linalg.solve(S.T,(P@U).T).T
    correction=K@innovation
    row['correction']=correction.tolist()
    assert np.linalg.norm(correction-U@(H@correction))<1e-9
    tr.x+=correction
    tr.x[2]=wrap(tr.x[2])
    I=np.eye(3)-K@H
    post=I@P@I.T+K@R@K.T
    tr.P=(post+post.T)/2
    assert np.linalg.eigvalsh(tr.P)[0]>-1e-10
    row['fused']=True
