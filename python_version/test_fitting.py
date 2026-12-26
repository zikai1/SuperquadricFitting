"""Run with python -m unittest -v from python_version."""

import unittest

import numpy as np

from demo import example
from superquadric import (
    clustering_fitting, clustering_fitting_deform, distance_deformable,
    fuzzy_correspondence, numerical_fitting, robust_fitting, sample,
    superquadrics_fitting,
)
from superquadric.baselines import _jacobian, _residual


class FittingTests(unittest.TestCase):
    rigid = np.array([.6, 1.3, 2., 1.3, .8, .3, .2, -.7, 3., 4., 5.])
    tapered = np.r_[rigid, .35, -.25]

    def test_matlab_reference(self):
        for x in (self.rigid, self.tapered):
            p = sample(x)
            self.assertEqual(p.shape, (878, 3))
            self.assertLess(distance_deformable(p.T, x).max(), 1e-12)
            fit = clustering_fitting(p.T, len(x) == 13, tolerance=1e-10)
            self.assertLess(distance_deformable(p, fit).mean(), 1e-6)

    def test_partial_rigid(self):
        truth, p = example(False, 7)
        self.assertEqual(len(p), len(sample(truth)) // 2)
        fit = clustering_fitting(p)
        self.assertLess(distance_deformable(sample(truth), fit).mean(), 1e-3)

    def test_deformable(self):
        _, p = example(True, 7)
        fit = clustering_fitting_deform(p)
        self.assertEqual(fit.shape, (13,))
        self.assertLess(distance_deformable(p, fit).mean(), 1e-3)

    def test_weights(self):
        w = fuzzy_correspondence(np.array([0., 1., 50.]), .1, .1, .01)
        self.assertTrue(1 >= w[0] > w[1] > w[2] >= 0)

    def test_analytic_jacobian(self):
        x = self.tapered
        p = sample(x)[::10] + .02

        def f(y):
            return _residual(y, p, "Vol_Power_IO")

        numeric = np.column_stack([(f(x+d) - f(x-d))/2e-6 for d in np.eye(13)*1e-6])
        np.testing.assert_allclose(_jacobian(x, p), numeric, atol=1e-6)

    def test_baselines(self):
        p = sample(self.rigid, .4)
        for method in ("Radial", "Vanilla_IO", "Power_IO", "Vol_Power_IO",
                       "Normal", "Reproject"):
            with self.subTest(method=method):
                fit = superquadrics_fitting(p, method)
                self.assertTrue(np.isfinite(fit).all())
                if method == "Radial":
                    self.assertLess(distance_deformable(p, fit).mean(), 1e-4)
        fit, weights = robust_fitting(p, rng=2)
        self.assertTrue(np.isfinite(fit).all())
        self.assertTrue(np.all((weights >= 0) & (weights <= 1)))
        p = sample(self.tapered, .4)
        self.assertLess(distance_deformable(p, numerical_fitting(p, True)).mean(), 1e-4)

    def test_bad_cloud(self):
        for p in (np.ones((10, 3)), np.zeros((10, 2)), np.full((10, 3), np.nan)):
            with self.assertRaises(ValueError):
                clustering_fitting(p)

    def test_small_exponents_and_bending(self):
        x = self.rigid.copy()
        x[:2] = .01
        self.assertTrue(np.isfinite(sample(x, bend=(.1, .3))).all())
        self.assertLess(distance_deformable(sample(x), x).max(), 1e-10)


if __name__ == "__main__":
    unittest.main()
