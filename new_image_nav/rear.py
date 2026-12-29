"""Simulated applicator and rear-view sensor. No truth in returned observations."""
from types import SimpleNamespace
import cv2
import numpy as np
from go2_gs_image_nav.geometry import pose, inverse, xyzrpy
from go2_gs_image_nav.gsnav.sim_sensors import FieldSensors
DICT=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
SIDE=.30
OFFSET=-.30
SPACING=.80

class Rear:
    def __init__(self,scene,cfg,stress,seed,*,side_m=None,size=None):
        self.scene=scene
        self.side=SIDE if side_m is None else side_m
        self.size=size or scene.size
        K=np.array(scene.K,dtype=float,copy=True)
        if self.size!=scene.size:
            # Fixed horizontal field of view, square pixels, pixel-center convention.
            scale=self.size[0]/scene.size[0]
            K[:2]*=scale
            K[:2,2]+=(scale-1)/2
            K[1,2]+=(self.size[1]-scene.size[1]*scale)/2
        self.sensor=FieldSensors(K,cfg['gsnav']['sim2real'],seed+210000)
        self.sensor.reset((0,0,0))
        self.mount=pose(0,0,np.pi,z=0.)@xyzrpy([.26,0,.1,-np.pi/2-np.deg2rad(22),0,-np.pi/2])
        self.cards=[]
        self.truth=[]
        self.stress=stress
        self.place=np.random.default_rng(seed+450000)
        self.noise=np.random.default_rng(seed+850000)

    def release(self,ident,xyyaw,t):
        assert ident==len(self.cards)+1 and ident<50
        x,y,a=xyyaw
        dx,dy=self.place.normal(0,.03 if self.stress in ('place','joint') else 0,2)
        along=np.array([np.cos(a),np.sin(a),0])
        right=np.array([-np.sin(a),np.cos(a),0])
        c=np.array([x,y,0.])+along*(OFFSET+dx)+right*dy
        self.truth.append(dict(id=ident,t=t,x=c[0],y=c[1]))
        i=ident
        down=along
        card=np.full((300,300),255,np.uint8)
        card[50:250,50:250]=cv2.aruco.generateImageMarker(DICT,i,200)
        quad=np.array([c+.75*self.side*(a*right+b*down) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])
        self.cards.append((quad,card))
    def __call__(self,view,K):
        T=view.T_navigation_camera
        for q,card in self.cards:
            p=(q-T[:3,3])@T[:3,:3]
            if p[:,2].min()<.1 or p[:,2].min()>8:continue
            pts=p@K.T
            pts=pts[:,:2]/pts[:,2:]
            h,w=view.rgb.shape[:2]
            x,y,r,b=np.clip(np.r_[np.floor(pts.min(0)-1),np.ceil(pts.max(0)+2)],0,[w,h,w,h]).astype(int)
            if r<=x or b<=y:continue
            dst=((pts-[x,y]+.5)*3-.5).astype(np.float32)
            H=cv2.getPerspectiveTransform(np.float32([[0,0],[299,0],[299,299],[0,299]]),dst)
            tile=cv2.warpPerspective(card,H,(3*(r-x),3*(b-y)),borderValue=128)
            tile=cv2.resize(tile,(r-x,b-y),interpolation=cv2.INTER_AREA)
            region=view.rgb[y:b,x:r]
            mask=tile!=128
            region[mask]=tile[mask,None]

    def frame(self,plant,odom):
        K=self.sensor.K
        T=plant.transform
        view=self.scene.render(T@self.mount,K,*self.size)
        self(view,K)
        rgb,z,valid,_=self.sensor.observe(view,T,plant.xyyaw,.2)
        # Common-mode Z perturbation per frame, cannot average it away across pixels.
        sigma={'n1':.01,'n3':.03,'joint':.03}.get(self.stress,0.)
        if self.stress in ('bias','joint'):z[valid]*=1.02
        z[valid]+=self.noise.normal(0,sigma)
        return SimpleNamespace(rgb=rgb,depth_m=z,valid=valid,K=K,
                               T_odometry_base=odom,T_base_camera=self.mount)

class Reader:
    def __init__(self):
        self.detector=cv2.aruco.ArucoDetector(DICT)

    def read(self,f,yaw):
        corners,ids,_=self.detector.detectMarkers(f.rgb)
        if ids is None:return
        O=f.T_odometry_base
        tilt=inverse(pose(*O[:2,3],np.arctan2(O[1,0],O[0,0]),z=0.))@O
        T=pose(0.,0.,yaw,z=0.)@tilt@f.T_base_camera
        for ident,c in zip(ids.flatten(),corners):
            ident=int(ident)
            p=c.reshape(4,2)
            if cv2.contourArea(p)<90:continue
            # Intersect the two diagonals (a foreshortened square is not symmetric).
            a,b,d,e=np.c_[p,np.ones(4)]
            center=np.cross(np.cross(a,d),np.cross(b,e))
            if abs(center[2])<1e-6:continue
            center/=center[2]
            # Fit inverse Z as an affine function of pixel coordinates inside the tag.
            mask=np.zeros(f.valid.shape,np.uint8)
            cv2.fillConvexPoly(mask,np.rint(.76*p+.24*center[:2]).astype(np.int32),1)
            v,u=np.nonzero((mask>0)&f.valid)
            if len(u)<30:continue
            A=np.c_[u-center[0],v-center[1],np.ones(len(u))]
            z=f.depth_m[v,u]
            if not np.all(z>.2):continue
            beta=np.linalg.lstsq(A,1./z,rcond=None)[0]
            if not .14<beta[2]<4:continue
            res=np.median(np.abs(1./(A@beta)-z))
            if not res<.04:continue
            local=T[:3,3]+T[:3,:3]@np.linalg.solve(f.K,center)/beta[2]
            if abs(local[2])>.09:continue
            yield ident,float(-local[0])
