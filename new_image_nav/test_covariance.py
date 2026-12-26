import unittest
import numpy as np
from pathlib import Path
from fit_noise import Noise, select, TRAIN

class TestFilter(unittest.TestCase):
    def test_data(self):
        self.assertTrue(set((0,2,5,13)).isdisjoint(TRAIN))
        self.assertEqual(len(set(TRAIN)),12)

    @unittest.skipUnless(Path(__file__).with_name("noise.npz").exists(), "archived weights absent")
    def test_no_prior_leakage(self):
        model=Noise()
        x=np.zeros(28,np.float32)
        y=x.copy()
        y[3:7]=1.
        np.testing.assert_array_equal(select(x),select(y))
        np.testing.assert_array_equal(model(x),model(y))
        self.assertTrue(np.all(model(x)>0))
