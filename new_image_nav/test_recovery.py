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

    def test_raw_odometry_during_dropout(self):
        for method in ("G", "D"):
            with self.subTest(method=method):
                tr = Recovery(np.eye(4), method)
                # Repeated visual displacements exceed odometry by 10%.
                for i in range(10):
                    odom = pose(.2*i, 0, 0, z=0.)
                    tr.predict(odom, 1)
                    obs = NS(T_navigation_camera=pose(.22*i, 0, 0, z=0.),
                             inliers=60, matches=100, reprojection_median_px=.6)
                    self.assertTrue(tr.correct(obs, odom, 1))
                box = Box()
                frame = capture(box)
                frame.valid[:] = False
                tr.miss(frame, box, 2., .15)
                self.assertEqual(tr.events[-1].get("reject"), "no_depth" if method == "D" else None)
                before = tr.x.copy()
                tr.predict(pose(2., 0, .03, z=0.), 1)
                np.testing.assert_allclose(tr.x - before, [.2, 0, .03], atol=1e-9)
                tr.predict(np.eye(4), 2)
                self.assertFalse(tr.missing)
                self.assertFalse(tr.events)

    def test_removed_modes(self):
        for method in ("O", "OD", "O3"):
            with self.assertRaises(ValueError):
                Recovery(np.eye(4), method)

if __name__=='__main__':unittest.main(verbosity=2)
