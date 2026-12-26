"""Matplotlib helpers. Both functions accept the same 3D axes."""

import numpy as np

from .geometry import cloud, parameters, world


def show_points(ax, points, **options):
    style = dict(s=6, color="#d54b2f", depthshade=False, linewidths=0)
    return ax.scatter(*cloud(points).T, **{**style, **options})


def show_superquadrics(ax, x, *, resolution=96, bend=None, **options):
    x = parameters(x)

    def quarter(e):
        u = np.linspace(0., 1., resolution//4 + 1)
        # Use a slope parameter to cover flat faces even at small exponents.
        a = (1 + u**(2/e))**(-e/2)
        b = a*u
        return np.r_[a, b[-2::-1]], np.r_[b, a[-2::-1]]

    r, z = quarter(x[0])
    a, b = quarter(x[1])
    ring = np.column_stack((a, b))
    ring = np.vstack((ring, ring[-2::-1]*[-1, 1], -ring[1:], ring[-2::-1]*[1, -1]))
    r, z = np.r_[r[:0:-1], r], np.r_[-z[:0:-1], z]
    q = np.empty((len(r), len(ring), 3))
    q[:, :, :2] = r[:, None, None] * ring
    q[:, :, 2] = z[:, None]
    xyz = world(q.reshape(-1, 3) * x[2:5], x, bend).reshape(q.shape)
    style = dict(color="#337dc1", alpha=0.62, linewidth=0, rstride=1, cstride=1)
    surface = ax.plot_surface(*np.moveaxis(xyz, -1, 0), **{**style, **options})
    ax.set_box_aspect([np.ptp(lim) for lim in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())])
    return surface
