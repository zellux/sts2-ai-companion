"""Run with python -m unittest sts2_rl.optim.it13_test_soft."""
import unittest

import numpy as np

from .it13_soft import distribution


class TargetTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(cand=np.array([[2, 0, -1]]), action_mask=np.array([[True, True, True, False]]),
                         q=np.array([[0.13, 0.12, np.nan]]), se=np.array([[0.02, 0.02, np.nan]]),
                         probs=np.array([[0., 1., np.nan]]))

    def test_order_and_padding(self):
        expected = 1 / (1 + np.exp(-2))
        for shift in (0, 100):
            self.data["q"] += shift
            np.testing.assert_allclose(distribution(self.data, .005, 0, False), [[1-expected, 0, expected, 0]])

    def test_prior_and_temperature(self):
        base = distribution(self.data, .005, 0, False)
        for alpha, adaptive in ((.1, False), (0, True)):
            p = distribution(self.data, .005, alpha, adaptive)
            self.assertTrue(.5 < p[0, 2] < base[0, 2])
        self.data["se"][:] = 0
        self.data["probs"][:] = .5
        np.testing.assert_allclose(distribution(self.data, .005, .1, True), base)

    def test_illegal(self):
        self.data["action_mask"][0, 2] = False
        with self.assertRaises(ValueError):
            distribution(self.data, .005, 0, False)
