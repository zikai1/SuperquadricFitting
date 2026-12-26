# Superquadric fitting in Python

Python implementation of **A Holistic Method for Superquadric Fitting Using Unsupervised Clustering Analysis** (TPAMI 2026), Mingyang Zhao, AMSS, CAS.

| Rigid, 50% observed | Tapered, fully observed |
| --- | --- |
| ![Rigid fit](images/rigid.png) | ![Tapered fit](images/taper.png) |

Red dots show observations. The blue surface shows the fitted model. Both examples use seed 7.

## Quick start

Use Python 3.11 or later. From this directory, run the following in a virtual environment.

```bash
python -m pip install -r requirements.txt
python test_main.py
python test_main_deform.py
```

To save figures on a headless machine or reproduce the tests, run

```bash
python test_main.py --seed 7 --percentage 0.5 --save rigid.png --no-show
python test_main_deform.py --seed 7 --save tapered.png --no-show
python -m unittest -v
```

## Fit your own points

Use a headerless CSV with one XYZ point per row. The input must be finite and span three dimensions. MATLAB-style arrays of shape (3, N) are also accepted. A 3 by 3 array is interpreted as three rows of points.

```python
import numpy as np
from superquadric import clustering_fitting, distance_deformable

points = np.loadtxt("cloud.csv", delimiter=",", usecols=(0, 1, 2))
params = clustering_fitting(points, deformable=True)
print(params)
print("Mean radial error", distance_deformable(points, params).mean())
np.savetxt("parameters.csv", params[None, :], delimiter=",")
```

Set `deformable=False` for a rigid fit. The parameter order follows MATLAB.

| Python slice | Meaning |
| --- | --- |
| `x[0:2]` | Latitude and longitude exponents |
| `x[2:5]` | Positive semi-axes in input units |
| `x[5:8]` | Intrinsic ZYX Euler angles in radians |
| `x[8:11]` | XYZ translation in input units |
| `x[11:13]` | Optional X and Y taper coefficients in [-1, 1] |

The taper multiplies local X and Y by `1 + k*z/az` before rotation and translation. The radial residual is measured after undoing taper. Equivalent axis orientations may change Euler angles and taper signs. Compare fitted surfaces or residuals when checking results.

## MATLAB correspondence

- `clustering_fitting` and `clustering_fitting_deform` share the same three initial orientations, fuzzy inlier weighting and bounded trust-region optimization. The default outlier ratio is 0.1. The optimizer takes one accepted step per outer iteration, up to 20 iterations. SciPy 1.16 or later provides the callback used for this step.
- `sample(x, arclength=0.2, percentage=1.0, rng=7)` combines spherical-product sampling and random nearest-neighbor cropping. The sampler floors exponents at 0.007. Optional `bend=(curvature, angle)` uses a circular arc with angle in radians, with the straight shape at zero curvature. Bending is available for sampling and display only.
- `show_points(ax, points)` and `show_superquadrics(ax, x)` use Matplotlib 3D axes.
- `superquadrics_fitting(points, cost_function_type, deformable=False)` supports Vanilla_IO, Power_IO, Vol_Power_IO, Radial, Reproject and Normal. The MATLAB source omits the angular reprojection helpers. The last two methods use spherical angles of axis-normalized coordinates and, for Normal, the implicit surface gradient. They are independent implementations.
- `numerical_fitting` uses an analytic Jacobian for the volume-weighted power objective. `robust_fitting` returns both parameters and inlier weights. These baselines also support 13 parameters when tapering is enabled. All bounded solvers use SciPy's trust-region reflective method.

## Numerical checks

The default absolute stopping threshold is 0.001 on the normalized weighted sum of squares. Different solvers can terminate at different iterations. For clean synthetic data, try `tolerance=1e-10`. A relative improvement below 10% after five iterations can also stop the fit. Sparse or heavily occluded clouds can yield ambiguous solutions.

For the two surfaces in `test_matlab_reference`, MATLAB R2022a and Python generated 878 points each at spacing 0.2. The largest absolute coordinate difference was below 6e-15. Mean radial errors on the MATLAB-generated clouds in a local check were

| Surface | MATLAB defaults | Python defaults | Python tolerance 1e-10 |
| --- | ---: | ---: | ---: |
| Rigid | 6.26e-9 | 1.86e-5 | 5.76e-9 |
| Tapered | 1.85e-7 | 1.07e-4 | 6.06e-13 |

The unit tests generate their own clouds and require no MATLAB installation.

## Acknowledgements

The sampling method follows Pilu and Fisher, *Equal-Distance Sampling of Superellipse Models* (1995), via the MATLAB sampler by Weixiao Liu in [EMS](https://github.com/bmlklwx/EMS-superquadric_fitting).
