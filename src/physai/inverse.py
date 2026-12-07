"""Synthetic observations and the finite-difference bounded least-squares baseline."""

import numpy as np
from scipy.optimize import minimize_scalar

from .heat import Problem, analytic, fd_field, interpolate


def make_observations(problem: Problem, alpha_true, seed, n_max):
    """Draw sparse interior points and a unit-noise direction once per seed.

    Every (count, noise) condition of a seed uses a prefix of these points and scales the
    same noise vector, so conditions differ only in the factor under study.
    Returns (x, t, u_clean, z); data for a condition is (x[:n], t[:n], u_clean[:n] + s*z[:n]).
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.02, 0.98, n_max)
    t = rng.uniform(0.02, 1.0, n_max) * problem.t_final
    z = rng.standard_normal(n_max)
    return x, t, analytic(x, t, alpha_true, problem.coeffs), z


def fd_inverse(problem: Problem, data, nx=64, n_scan=12):
    """Bounded scalar least squares: min_alpha mean((FTCS(alpha) - y)^2), alpha in bounds.

    A coarse log-spaced scan over the prior bounds (endpoints included) guards against local
    minima, then bounded Brent refines inside the bracket around the best scan point.
    The lower-misfit of the best scan point and the refined point is returned; a failed
    refinement falls back to the best scan point. Brent never evaluates the bracket ends, so
    this is what lets an optimum exactly on a prior bound be returned.
    No extra regularisation: one scalar plus hard bounds is already well posed here.
    Returns (alpha_hat, n_forward_solves).
    """
    x, t, y = data
    calls = 0

    def misfit(alpha):
        nonlocal calls
        calls += 1
        xg, tg, U = fd_field(alpha, problem, nx)
        return float(np.mean((interpolate(xg, tg, U, x, t) - y) ** 2))

    lo, hi = problem.alpha_bounds
    grid = np.geomspace(lo, hi, n_scan)
    grid[0], grid[-1] = lo, hi  # exact bounds despite floating-point geomspace
    scan = [misfit(a) for a in grid]
    i = int(np.argmin(scan))
    bracket = (grid[max(i - 1, 0)], grid[min(i + 1, n_scan - 1)])
    res = minimize_scalar(misfit, bounds=bracket, method="bounded", options={"xatol": 1e-6})
    if res.success and res.fun < scan[i]:
        return float(res.x), calls
    return float(grid[i]), calls
