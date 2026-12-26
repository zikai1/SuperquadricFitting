"""Superquadric geometry in row-major (N, 3) coordinates."""

from math import cos, pi, sin

import numpy as np
from scipy.spatial.transform import Rotation


def cloud(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or 3 not in p.shape or not p.size or not np.isfinite(p).all():
        raise ValueError("Expected finite (N, 3) or (3, N) points")
    return p if p.shape[1] == 3 else p.T


def parameters(x):
    x = np.asarray(x, dtype=float)
    if x.shape not in ((11,), (13,)) or not np.isfinite(x).all():
        raise ValueError("Expected 11 rigid or 13 deformable parameters")
    if min(x[:5]) <= 0:
        raise ValueError("Exponents and radii must be positive")
    return x


def rotation(x):
    return Rotation.from_euler("ZYX", x[5:8]).as_matrix()


def canonical(points, x):
    q = (points - x[8:11]) @ rotation(x)
    if len(x) == 13:
        factor = 1 + q[:, 2:] / x[4] * x[11:]
        q[:, :2] /= np.where(abs(factor) < 1e-12, 1e-12, factor)
    return q


def world(q, x, bend=None):
    q = q.copy()
    if len(x) == 13:
        q[:, :2] *= 1 + q[:, 2:] / x[4] * x[11:]
    if bend is not None:
        curvature, angle = bend
        if curvature:
            direction = np.array([cos(angle), sin(angle)])
            radius = 1 / curvature - q[:, :2] @ direction
            gamma = q[:, 2] * curvature
            q[:, :2] += (radius * (1 - np.cos(gamma)))[:, None] * direction
            q[:, 2] = radius * np.sin(gamma)
    return q @ rotation(x).T + x[8:11]


def pair_norm(a, b, e):
    # Factor out the larger coordinate before raising to large powers.
    hi = np.maximum(a, b)
    ratio = np.minimum(a, b) / np.where(hi == 0, 1, hi)
    return hi * (1 + ratio ** (2 / e)) ** (e / 2)


def gauge(q, x):
    a, b, c = np.abs(q / x[2:5]).T
    return pair_norm(pair_norm(a, b, x[1]), c, x[0])


def radial(q, x):
    g = gauge(q, x)
    r = np.linalg.norm(q, axis=1)
    return np.divide(r, g, out=np.full_like(r, min(x[2:5])), where=g > 0) - r


def distance_deformable(points, x):
    """Absolute radial residuals after removing pose and optional taper."""
    x = parameters(x)
    return abs(radial(canonical(cloud(points), x), x))


def _octant(a, b, e, step):
    # Pilu & Fisher (1995), as used by the MATLAB EMS sampler.
    theta = 0.0
    for _ in range(10000):
        c, s = cos(theta), sin(theta)
        yield c**e, s**e
        if theta < 0.01:
            u = step / b + theta**e
            if u >= 1:
                return
            theta = u ** (1 / e)
        else:
            theta += step / (e * np.hypot(a * c**e * s / c, b * s**e * c / s))
        if theta >= pi / 4:
            return
    raise ValueError("Increase arclength to reduce the sampling density")


def _quarter(a, b, e, step):
    mid = cos(pi / 4)**e
    return np.array([*_octant(a, b, e, step), (mid, mid),
                     *[(v, u) for u, v in _octant(b, a, e, step)][::-1]])


def sample(x, arclength=0.2, percentage=1.0, *, rng=None, bend=None):
    """Sample a surface, optionally retaining a random nearest-neighbor patch."""
    x = parameters(x)
    if not np.isfinite(arclength) or arclength <= 0 or not 0 < percentage <= 1:
        raise ValueError("Require arclength > 0 and 0 < percentage <= 1")
    e1, e2 = np.maximum(x[:2], 0.007)
    a, b, c = x[2:5]
    rings = []
    for radius, height in _quarter((a+b)/2, c, e1, arclength):
        if radius == 0:
            rings.append(np.array([[0., 0., c]]))
            continue
        xy = _quarter(a, b, e2, arclength / radius) * [a, b] * radius
        ring = np.vstack((xy, xy[:-1] * [-1, 1], -xy[1:], xy[1:-1] * [1, -1]))
        rings.append(np.column_stack((ring, np.full(len(ring), c * height))))
    upper = np.vstack(rings[1:])
    points = world(np.vstack((rings[0], upper, upper * [1, 1, -1])), x, bend)
    if percentage == 1:
        return points
    center = points[np.random.default_rng(rng).integers(len(points))]
    order = np.argsort(np.linalg.norm(points - center, axis=1))
    return points[order[:int(len(points) * percentage)]]
