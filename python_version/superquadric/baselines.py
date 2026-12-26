"""Comparison methods from matlab_version/utilities."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import xlogy

from .fitting import bounds, initialize
from .geometry import canonical, gauge, pair_norm, radial, rotation


def _shares(a, b, e):
    m = np.maximum(a, b)
    m = np.where(m > 0, m, 1.)
    u, v = (a/m)**(2/e), (b/m)**(2/e)
    return u / np.where(u+v > 0, u+v, 1.)


def _entropy(p):
    return -xlogy(p, p) - xlogy(1-p, 1-p)


def _gradient(q, x):
    """Derivatives of the squared gauge in local Cartesian coordinates."""
    a, b, c = np.abs(q / x[2:5]).T
    xy = pair_norm(a, b, x[1])
    s = _shares(xy, c, x[0])
    t = _shares(a, b, x[1])
    h = pair_norm(xy, c, x[0])**2
    factors = 2 * h[:, None] * np.column_stack((s*t, s*(1-t), 1-s))
    grad = factors * q / np.maximum(q*q, (1e-7*x[2:5])**2)
    return h, s, t, factors, grad


def _jacobian(x, p):
    q = canonical(p, x)
    axes = x[2:5]
    h, s, t, factors, grad = _gradient(q, x)
    de = np.column_stack((h*_entropy(s), h*s*_entropy(t)))
    da = ((h[:, None]-1)/2 - factors) / axes
    extra = np.empty((len(p), 0))
    if len(x) == 13:
        z = q[:, 2:] / axes[2]
        f = 1 + z*x[11:]
        f = np.where(abs(f) < 1e-12, 1e-12, f)
        extra = -factors[:, :2] * z / f
        da[:, 2] -= extra @ x[11:] / axes[2]
        grad[:, 2] -= (factors[:, :2] / f) @ x[11:] / axes[2]
        grad[:, :2] /= f
    r = rotation(x)
    # Intrinsic ZYX rotation axes expressed in world coordinates.
    directions = np.array([[0, 0, 1], [-np.sin(x[5]), np.cos(x[5]), 0], r[:, 0]])
    dt = -grad @ r.T
    angles = np.cross(p - x[8:11], dt) @ directions.T
    return np.sqrt(np.prod(axes)) * np.column_stack((de, da, angles, dt, extra))


def _residual(x, p, method):
    q = canonical(p, x)
    if method == "Radial":
        return radial(q, x)
    g = gauge(q, x)
    if method == "Vanilla_IO":
        return g**(2/x[0]) - 1
    if method == "Power_IO":
        return g*g - 1
    if method == "Vol_Power_IO":
        return np.sqrt(np.prod(x[2:5])) * (g*g - 1)
    if method in ("Reproject", "Normal"):
        # Preserve the spherical angles of the axis-normalized point.
        a, b, c = (q / x[2:5]).T
        r = np.hypot(a, b)
        length = np.hypot(r, c)
        r_safe = np.where(r > 0, r, 1)
        length = np.where(length > 0, length, 1)
        xy = np.column_stack((a / r_safe, b / r_safe))
        projected = np.empty_like(q)
        projected[:, :2] = (r/length)[:, None]**x[0] * np.sign(xy) * abs(xy)**x[1]
        projected[:, 2] = np.sign(c) * abs(c/length)**x[0]
        projected[g == 0, 2] = 1
        projected *= x[2:5]
        delta = q - projected
        d = np.linalg.norm(delta, axis=1)
        if method == "Normal":
            normal = _gradient(projected, x)[-1]
            d += abs((delta*normal).sum(axis=1)) / np.maximum(
                np.linalg.norm(normal, axis=1), 1e-12
            )
        return d
    raise ValueError(f"Unknown cost function: {method}")


def _fit(points, method, deformable, analytic):
    p, center, _, _, starts = initialize(points, deformable, False, analytic)
    limits = bounds(p, deformable, 1e-6 if analytic else 0.1, 0.01)
    fits = [
        least_squares(lambda x: _residual(x, p, method), np.clip(start, *limits),
                      bounds=limits, max_nfev=150,
                      jac=(lambda x: _jacobian(x, p)) if analytic else "2-point")
        for start in starts
    ]
    best = min(fits, key=lambda fit: fit.cost).x
    best[8:11] += center
    return best


def numerical_fitting(points, deformable=False):
    """Volume-weighted power objective with an analytic Jacobian."""
    return _fit(points, "Vol_Power_IO", deformable, True)


def superquadrics_fitting(points, cost_function_type="Radial", deformable=False):
    return _fit(points, cost_function_type, deformable, False)


def robust_fitting(points, deformable=False, *, rng=None):
    """Random-subset reweighting. Return parameters and per-point weights."""
    rng = np.random.default_rng(rng)
    p, center, _, _, starts = initialize(points, deformable, False, True)
    limits = bounds(p, deformable, 0.1, 0.01, 2)
    results = []

    def residual(x, data):
        return _residual(x, data, "Vol_Power_IO")

    for start in starts:
        x = least_squares(residual, np.clip(start, *limits), args=(p,),
                          bounds=limits, max_nfev=3).x
        w = np.ones(len(p))
        for _ in range(30):
            square = residual(x, p)**2
            mse = max(np.average(square, weights=w), 1e-15)
            while np.count_nonzero(square < 4*mse) < 0.7*len(p):
                mse *= 2
            w = np.clip(2 - square/(2*mse), 0, 1)
            idx = rng.choice(len(p), int(0.7*len(p)), replace=False)
            trial = least_squares(lambda y: w[idx]*residual(y, p[idx]), x,
                                  bounds=limits, max_nfev=3).x
            cost = np.mean(w*w*square)
            new = np.mean((w*residual(trial, p))**2)
            if new < cost:
                x, cost = trial, new
            if cost < 1e-3:
                break
        results.append((cost, x, w))
    _, best, weights = min(results, key=lambda item: item[0])
    best[8:11] += center
    return best, weights
