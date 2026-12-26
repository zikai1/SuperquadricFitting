"""Shared driver for the two MATLAB test_main examples."""

import argparse
import numpy as np

from superquadric import (
    clustering_fitting, distance_deformable, sample, show_points, show_superquadrics,
)


def example(deformable, seed, percentage=None):
    rng = np.random.default_rng(seed)
    shape = rng.uniform([0.007, 0.007], [0.5 if deformable else 2, 2])
    axes = rng.uniform(0.5, 3, 3)
    translation = rng.uniform(-1, 1, 3)
    angles = rng.normal(size=3)
    x = np.r_[shape, axes, angles/np.linalg.norm(angles), translation]
    if deformable:
        x = np.r_[x, rng.random(2)]
    if percentage is None:
        percentage = 1. if deformable else 0.5
    return x, sample(x, 0.2, percentage, rng=rng)


def main(deformable=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--percentage", type=float, help="Fraction of points retained")
    parser.add_argument("--save", help="Write the figure to a file")
    parser.add_argument("--no-show", action="store_true", help="Skip interactive display")
    args = parser.parse_args()
    truth, points = example(deformable, args.seed, args.percentage)
    fit = clustering_fitting(points, deformable)
    error = distance_deformable(points, fit).mean()
    print("Ground truth:", truth)
    print("Fitted:", fit)
    print(f"{len(points)} points, mean radial error = {error:.6g}")
    if args.save or not args.no_show:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(projection="3d", computed_zorder=False)
        show_points(ax, points, zorder=3, alpha=0.78)
        show_superquadrics(ax, fit, resolution=56)
        ax.set(xlabel="X", ylabel="Y", zlabel="Z",
               title="ClusterFit | " + ("Tapered" if deformable else "Rigid"))
        if args.save:
            fig.savefig(args.save, dpi=160, bbox_inches="tight")
        if not args.no_show:
            plt.show()
        plt.close(fig)
