"""Procedurally author an SH0 PLY of a uniform hallway and the matching collision grid."""
from pathlib import Path
import numpy as np
from go2_gs_image_nav.map import GaussianMap,MapFrame
from go2_gs_image_nav.rendering import GaussianRenderer
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.configuration import load_config,rig,intrinsics
from go2_gs_image_nav.gsnav.live_sim import ROOT
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.localization import Features
import cv2,time,json
HERE=Path(__file__).resolve().parent
PLY=HERE/'uniform_corridor.ply'
LO=np.array([-1.,-.80,0.])
HI=np.array([24.,.80,2.60])
START=(0.,0.,0.)
GOAL=np.array([10.5,0.])
def write_map():
    # Each splat has two long in-plane axes, one thin surface normal.
    fields='x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split()
    dtype=np.dtype([(k,'<f4') for k in fields])
    surfaces=[]
    for axis in range(3):
        i,j=[k for k in range(3) if k!=axis]
        def grid(k):
            n=round((HI[k]-LO[k])/.04)
            return LO[k]+(np.arange(n)+.5)*(HI[k]-LO[k])/n
        u,v=np.meshgrid(grid(i),grid(j))
        for end in (LO,HI):
            pts=np.zeros(u.size,dtype=dtype)
            pts['xyz'[i]]=u.ravel()
            pts['xyz'[j]]=v.ravel()
            pts['xyz'[axis]]=end[axis]
            pts['rot_0']=1.
            pts['opacity']=5.
            for k in range(3):
                pts['scale_'+str(k)]=np.log(.001 if k==axis else .047)
                pts['f_dc_'+str(k)]=(190/255-.5)/.28209479177387814
            surfaces.append(pts)
    data=np.concatenate(surfaces)
    with PLY.open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(data)+''.join('property float '+k+'\n' for k in fields)+'end_header\n').encode())
        data.tofile(f)
    print(PLY,len(data),flush=True)
def gridmap():
    cfg=NavigationMap.load(ROOT/'assets/test2_corridor/navigation.npz').config
    assert cfg.resolution_m==.05
    walls=np.ones(tuple(np.rint((HI-LO)[:2]/cfg.resolution_m).astype(int)+4),bool)
    walls[2:-2,2:-2]=False
    return NavigationMap(~walls,walls,LO[:2]-.1,cfg)
def config():
    cfg=load_config(ROOT/'config/recommended_10_15.json')
    cfg['map'].update(ply=str(PLY),source_up='z',floor_source=0.)
    cfg['local_policy']['stopping_radius_m']=.12
    cfg['gsnav']['localization']['gaussian_atlas']=False
    return cfg
class Scene:
    def __init__(self,cfg):
        self.root=HERE
        self.map=gridmap()
        self.mount,self.K=rig(cfg),intrinsics(cfg)
        self.size=(320,240)
        self.renderer=GaussianRenderer(GaussianMap(PLY),MapFrame('z'))
        self.cfg=cfg
    def render(self,xyz):
        return self.renderer.render(pose(*xyz,z=self.cfg['camera']['body_height_m'])@self.mount,self.K,*self.size)
def depth_color(d):
    return cv2.applyColorMap(np.uint8(255*np.clip(np.log1p(d)/np.log(9),0,1)),cv2.COLORMAP_VIRIDIS)
if __name__=='__main__':
    import sys
    if '--build' in sys.argv:write_map()
    if '--probe' in sys.argv:
        scene=Scene(config())
        f=Features()
        print('device',scene.renderer.device,flush=True)
        all_counts=[]
        for i,(x,y,t) in enumerate([(0,0,0),(4,0,0),(10.5,0,0),(12,0,0),(12,.04,.12),(13,0,0),(14,0,0),(16,0,0)]):
            now=time.monotonic()
            im=scene.render([x,y,t])
            n=len(f.extract(im.rgb)[0])
            all_counts.append(n)
            print(x,n,im.rgb.min(),im.rgb.max(),im.alpha.min(),np.percentile(im.depth_m,[0,50,99,100]),time.monotonic()-now,flush=True)
            if i==0:
                cv2.imwrite(str(HERE/'forward.png'),im.rgb[:,:,::-1])
                cv2.imwrite(str(HERE/'depth.png'),depth_color(im.depth_m))
