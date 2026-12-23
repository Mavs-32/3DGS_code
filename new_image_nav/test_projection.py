"""Simulation-independent checks of depth mode C."""
import unittest
from types import SimpleNamespace
import numpy as np
from depth import align, fuse
from test_recovery import Box, capture


class ProjectionTests(unittest.TestCase):
    def test_parallel_walls_preserve_forward_prediction(self):
        box = Box(100.)
        prior = np.array([.7, .03, .012])
        cov = np.eye(3) * .04
        cov[0, 1] = cov[1, 0] = .01
        tr = SimpleNamespace(x=prior.copy(), P=cov.copy())
        row = {}
        result = align(capture(box), prior, box, row, mode='C')
        self.assertIsNotNone(result, row)
        self.assertEqual(row['rank'], 2)
        fuse(tr, result, row)
        self.assertTrue(row['fused'])
        self.assertAlmostEqual(tr.x[0], prior[0], places=8)
        self.assertAlmostEqual(tr.P[0, 0], cov[0, 0], places=8)
        self.assertLess(np.linalg.norm(tr.x[1:]), .01)
        self.assertGreater(np.linalg.eigvalsh(tr.P).min(), 0)

    def test_corner_all_modes(self):
        for key in 'ABC':
            with self.subTest(mode=key):
                box = Box()
                prior = np.array([-.05, .04, .018])
                row = {}
                result = align(capture(box), prior, box, row, mode=key)
                self.assertIsNotNone(result, row)
                tr = SimpleNamespace(x=prior.copy(), P=np.eye(3)*.04)
                fuse(tr, result, row)
                self.assertLess(np.linalg.norm(tr.x), .012)

    def test_missing_depth_all_modes(self):
        box = Box()
        f = capture(box)
        f.valid[:] = False
        for key in 'ABC':
            row = {}
            self.assertIsNone(align(f, np.zeros(3), box, row, mode=key))
            self.assertEqual(row['reject'], 'no_depth')
