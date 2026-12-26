import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from go2_gs_image_nav.geometry import pose
from recovery import Recovery
from covariance import CovTracker


def observation(x, y=0, a=0, n=60):
    return SimpleNamespace(T_navigation_camera=pose(x,y,a,z=0.), inliers=n)


class FixedFilter(unittest.TestCase):
    def test_both_variants_without_weights(self):
        with patch('numpy.load', side_effect=AssertionError('tried to load a model')):
            for mode in ('G','D'):
                tr = Recovery(np.eye(4), mode)
                for x in [0, .01, .02]:
                    self.assertTrue(tr.correct(observation(x),np.eye(4),1))
                np.testing.assert_allclose(tr.R.diagonal(), [.0028479846]*2+[.00036221444])
                self.assertAlmostEqual(tr.info['gain_xy'],1/3)
                self.assertEqual(tr.use_depth,mode=='D')

    def test_weights(self):
        for sigma in [.01,.06,.25]:
            tr=CovTracker(np.eye(4),variance=(sigma**2,.01**2))
            tr.correct(observation(0),np.eye(4),0)
            tr.P=np.eye(3)*.0025
            tr.correct(observation(.10),np.eye(4),0)
            self.assertAlmostEqual(tr.x[0],.10*.0025/(.0025+sigma**2))

    def test_wrap_and_reset(self):
        tr=CovTracker(np.eye(4))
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
        for m in ['G','D']:
            tr=Recovery(np.eye(4),m)
            for _ in range(3):tr.correct(observation(0),np.eye(4),0)
            tr.x[1]+=.5
            tr.correct(observation(0),np.eye(4),0)
            self.assertEqual(tr.decision,'prior_inflated')
            tr.correct(observation(0,.6),np.eye(4),0)
            self.assertEqual(tr.decision,'weighted')
            self.assertTrue(np.all(np.linalg.eigvalsh(tr.P)>0))

    def test_delayed_update(self):
        tr=CovTracker(np.eye(4))
        tr.correct(observation(0),np.eye(4),0)
        tr.predict(pose(.1,0,0,z=0),0)
        tr.correct(observation(0),np.eye(4),0)
        self.assertAlmostEqual(tr.x[0],.1)
        self.assertEqual(tr.info['innovation'][0],0.)

if __name__=='__main__':unittest.main(verbosity=2)
