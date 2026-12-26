"""Three-start clustering fit for rigid and tapered superquadrics."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .geometry import canonical, cloud, radial


def initialize(points, deformable, normalize=True, global_axes=False):
    p = cloud(points)
    center = p.mean(axis=0)
    p = p - center
    if np.linalg.matrix_rank(p) < 3:
        raise ValueError("The point cloud must span three dimensions")
    scale = p.max() / 10 if normalize else 1.
    p /= scale
    # The inertia tensor trace(A) I - A has the same axes in reverse order.
    axes = np.linalg.eigh(p.T @ p)[1][:, ::-1]
    starts = []
    for i, j in ((0, 2), (0, 1), (1, 2)):
        u, v = axes[:, i], axes[:, j]
        frame = np.column_stack((u, v, np.cross(u, v)))
        angles = Rotation.from_matrix(frame).as_euler("ZYX")
        radii = np.median(abs(p if global_axes else p @ frame), axis=0)
        starts.append(np.r_[1., 1., radii, angles, np.zeros(5 if deformable else 3)])
    volume = np.prod(np.ptp(p @ axes, axis=0))
    return p, center, scale, volume, starts


def bounds(p, deformable, exponent=1e-6, radius=0.001, multiplier=4):
    limit = multiplier * np.max(abs(p))
    if limit <= radius:
        raise ValueError("Rescale the cloud to larger units")
    hi = np.repeat([2., limit, 2*np.pi, limit], [2, 3, 3, 3])
    lo = -hi
    lo[:2] = exponent
    lo[2:5] = radius
    if deformable:
        return np.r_[lo, -1., -1.], np.r_[hi, 1., 1.]
    return lo, hi


def fuzzy_correspondence(dist, sigma2, w, p0, regularization=3.):
    """Inlier probabilities evaluated in log space."""
    if w == 0:
        return np.ones_like(dist)
    log_odds = np.log(w * p0 / (1-w)) + 1.5 * np.log(2*np.pi*sigma2)
    return expit(-np.square(dist) / (sigma2 * regularization) - log_odds)


def _one_step(x):
    # scipy >= 1.16 stops after the first accepted trust-region iteration.
    raise StopIteration


def _iterate(p, x, limits, volume, w, max_iter, tolerance):
    variance = volume**(1/3) / 10
    previous = np.inf
    x = np.clip(x, *limits)
    for iteration in range(1, max_iter + 1):
        d = radial(canonical(p, x), x)
        weights = fuzzy_correspondence(d, variance, w, 1/volume)
        mass = weights.sum()
        if mass < 1e-12:
            return np.inf, x
        root = np.sqrt(weights)

        def residual(params):
            return root * radial(canonical(p, params), params)

        result = least_squares(residual, x, bounds=limits, callback=_one_step)
        x = result.x
        cost = 2 * result.cost
        variance = max(cost / (3 * mass), 1e-14)
        if (iteration > 1 and cost < tolerance) or (
            iteration > 5 and previous - cost < 0.1 * cost
        ):
            break
        previous = cost
    return cost, x


def clustering_fitting(points, deformable=False, *, outlier_ratio=0.1, max_iter=20, tolerance=1e-3):
    """Return 11 parameters, or 13 with tapering, in original cloud units."""
    if not 0 <= outlier_ratio < 1 or max_iter < 1:
        raise ValueError("Require 0 <= outlier_ratio < 1 and max_iter >= 1")
    p, center, scale, volume, starts = initialize(points, deformable)
    limits = bounds(p, deformable)
    results = [_iterate(p, x, limits, volume, outlier_ratio, max_iter, tolerance) for x in starts]
    cost, best = min(results, key=lambda pair: pair[0])
    if not np.isfinite(cost):
        raise RuntimeError("All initializations lost inlier support")
    best[2:5] *= scale
    best[8:11] = best[8:11] * scale + center
    return best


def clustering_fitting_deform(points, deformable=True, **options):
    return clustering_fitting(points, deformable, **options)
