import unittest
import numpy as np
from window import Window,Chain
class Check(unittest.TestCase):
    def test_no_self_calibration(self):
        for engine in (Window(),Chain()):
            for k in range(120):
                x,v=engine.step(k,.086 if k else 0,k//10+1 if k%10==0 else 0,-.3,{})
                self.assertAlmostEqual(x,.086*k)
                self.assertGreater(v,0)

    def test_known_distance(self):
        for engine in (Window(),Chain()):
            engine.step(0,0,1,-.30,{})
            for k in range(1,21):
                x,v=engine.step(k,.10 if k!=12 else .086,0,-.30,{1:.1*k+.30})
            self.assertLess(abs(x-2.),.001)

    def test_marginalization_equals_full(self):
        small,full=Window(7),Window(100)
        for k in range(36):
            obs={} if k<5 else {1: k*.07+.3+np.sin(k)*.005}
            args=(k,.06,1 if not k else 0,-.3,obs)
            a=small.step(*args)
            b=full.step(*args)
            np.testing.assert_allclose(a,b,atol=1e-10,rtol=0.)
            self.assertLessEqual(len(small.keys),8)

    def test_updates_past_landmark(self):
        w=Window()
        w.step(0,0,1,-.3,{})
        w.step(1,.86,2,-.3,{})
        before=w.x[w.keys.index(-2)]
        x,_=w.step(2,.86,0,-.3,{1:2.3,2:1.3})
        self.assertGreater(w.x[w.keys.index(-2)],before+.07)
        self.assertGreater(x,1.95)
        self.assertLess(x,2.01)
