"""Independent sensor-only tests. No scene files or simulator state needed."""
import unittest
import numpy as np
from types import SimpleNamespace as NS
from go2_gs_image_nav.geometry import pose,camera_matrix
from recovery import Recovery
from depth import align,fuse

class Box:
    def __init__(self,end=3.):self.end=end
    def render(self,T,K,w,h):
        v,u=np.indices((h,w))
        rays=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)],-1)@T[:3,:3].T
        with np.errstate(divide='ignore',invalid='ignore'):
            d=(self.end-T[0,3])/rays[...,0]
            y=(np.sign(rays[...,1])*.8-T[1,3])/rays[...,1]
        z=np.minimum(d,y)
        return NS(depth_m=z,alpha=np.ones_like(z))

def capture(box):
    K=camera_matrix(160,120)
    mount=np.eye(4)
    mount[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]]
    view=box.render(mount,K,160,120)
    return NS(K=K,T_base_camera=mount,T_odometry_base=np.eye(4),
              depth_m=view.depth_m,valid=view.depth_m<7)

class Checks(unittest.TestCase):
    def test_parallel(self):
        # Infinite parallel walls: forward motion is unobservable.
        box=Box(100.)
        row={}
        self.assertIsNone(align(capture(box),np.zeros(3),box,row))
        self.assertEqual(row['reject'],'degenerate')

    def test_corner(self):
        box=Box()
        x=np.array([-.05,.04,.018])
        row={}
        sol=align(capture(box),x.copy(),box,row)
        self.assertIsNotNone(sol,row)
        tr=NS(x=x.copy(),P=np.eye(3)*.04)
        fuse(tr,sol,row)
        self.assertLess(np.linalg.norm(tr.x),.012)
        self.assertTrue((np.linalg.eigvalsh(tr.P)>0).all())

    def test_empty(self):
        box=Box()
        f=capture(box)
        f.valid[:]=False
        row={}
        self.assertIsNone(align(f,np.zeros(3),box,row))
        self.assertEqual(row['reject'],'no_depth')

    def test_cold_and_reset(self):
        tr=Recovery(np.eye(4),'O')
        tr.predict(np.eye(4),'start')
        tr.x=np.zeros(3);tr.P=np.eye(3)*.01
        tr.missing=True
        tr.predict(pose(.22,0,0,z=0.),'start')
        self.assertAlmostEqual(tr.x[0],.22)
        tr.samples.extend([(1.2,0)]*6);tr.scale=1.2
        tr.predict(pose(.42,0,0,z=0.),'start')
        self.assertAlmostEqual(tr.x[0],.46)
        self.assertAlmostEqual(tr.last_odometry[0,3],.42)
        tr.predict(np.eye(4),'next')
        self.assertEqual(tr.scale,1.)
        self.assertFalse(tr.samples)

if __name__=='__main__':unittest.main(verbosity=2)
