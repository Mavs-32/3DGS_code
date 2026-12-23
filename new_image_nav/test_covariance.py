import unittest
from types import SimpleNamespace
import numpy as np
from covariance import CovTracker,Noise,select
from fit_noise import TRAIN
from go2_gs_image_nav.geometry import pose

def observation(x,y=0,a=0):
    return SimpleNamespace(T_navigation_camera=pose(x,y,a,z=0.),inliers=60,matches=100,reprojection_median_px=.6)

class TestFilter(unittest.TestCase):
    def test_data(self):
        self.assertTrue(set((0,2,5,13)).isdisjoint(TRAIN))
        self.assertEqual(len(set(TRAIN)),12)

    def test_no_prior_leakage(self):
        model=Noise()
        x=np.zeros(28,np.float32)
        y=x.copy()
        y[3:7]=1.
        np.testing.assert_array_equal(select(x),select(y))
        np.testing.assert_array_equal(model(x),model(y))
        self.assertTrue(np.all(model(x)>0))

    def test_weights(self):
        positions=[]
        for sigma in [.01,.06,.25]:
            tr=CovTracker(np.eye(4),'H')
            tr.correct(observation(0),np.eye(4),0)
            tr.P=np.eye(3)*.0025
            tr.noise.fixed[:2]=[sigma**2,.01**2]
            tr.correct(observation(.10),np.eye(4),0)
            self.assertAlmostEqual(tr.x[0],.10*.0025/(.0025+sigma**2))
            positions.append(tr.x[0])
        self.assertGreater(positions[0],positions[1])
        self.assertGreater(positions[1],positions[2])

    def test_wrap_and_reset(self):
        tr=CovTracker(np.eye(4),'G')
        tr.correct(observation(0,a=np.pi-.01),np.eye(4),1)
        tr.correct(observation(0,a=-np.pi+.01),np.eye(4),1)
        self.assertAlmostEqual(tr.info['innovation'][2],.02)
        last=tr.x.copy()
        self.assertFalse(tr.correct(observation(1),np.eye(4),2))
        np.testing.assert_array_equal(last,tr.x)
        tr.predict(np.eye(4),2)
        self.assertIsNone(tr.x)
        self.assertFalse(tr.history)

    def test_jump_context(self):
        for m in ['G','H']:
            tr=CovTracker(np.eye(4),m)
            for _ in range(3):tr.correct(observation(0),np.eye(4),0)
            tr.x[1]+=.5
            tr.correct(observation(0),np.eye(4),0)
            self.assertEqual(tr.decision,'prior_inflated')
            tr.correct(observation(0,.6),np.eye(4),0)
            self.assertEqual(tr.decision,'weighted')
            self.assertTrue(np.all(np.linalg.eigvalsh(tr.P)>0))

    def test_delayed_update(self):
        tr=CovTracker(np.eye(4),'G')
        tr.correct(observation(0),np.eye(4),0)
        tr.predict(pose(.1,0,0,z=0),0)
        tr.correct(observation(0),np.eye(4),0)
        self.assertAlmostEqual(tr.x[0],.1)
        self.assertEqual(tr.info['innovation'][0],0.)

if __name__=='__main__':unittest.main(verbosity=2)
