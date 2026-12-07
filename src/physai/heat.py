"""1D dimensionless heat equation u_t = alpha * u_xx on x in [0, 1], t in [0, T].

Homogeneous Dirichlet boundaries u(0, t) = u(1, t) = 0 and a multimode initial state
u(x, 0) = sum_k b_k sin(k pi x), whose exact solution is
u(x, t) = sum_k b_k exp(-alpha (k pi)^2 t) sin(k pi x).
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator


@dataclass(frozen=True)
class Problem:
    """Everything a solver may know. Deliberately has no true-alpha field."""

    coeffs: tuple[float, ...] = (1.0, 0.5, 0.25)
    t_final: float = 0.2
    alpha_bounds: tuple[float, float] = (0.1, 2.0)


def initial(x, coeffs):
    x = np.asarray(x, dtype=float)
    return sum(b * np.sin(k * np.pi * x) for k, b in enumerate(coeffs, start=1))


def analytic(x, t, alpha, coeffs):
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    return sum(
        b * np.exp(-alpha * (k * np.pi) ** 2 * t) * np.sin(k * np.pi * x)
        for k, b in enumerate(coeffs, start=1)
    )


def stable_steps(alpha_max, t_final, nx, cfl=0.4):
    """Smallest step count with r = alpha_max * dt / dx^2 <= cfl (FTCS needs r <= 1/2)."""
    return math.ceil(alpha_max * t_final * nx**2 / cfl)


def ftcs(alpha, coeffs, t_final, nx, nt):
    """Explicit forward-time centred-space scheme. Returns (x, t, U[time, space])."""
    dx, dt = 1.0 / nx, t_final / nt
    r = alpha * dt / dx**2
    if r > 0.5:
        raise ValueError(f"FTCS unstable: r = {r:.3f} > 0.5")
    x = np.linspace(0.0, 1.0, nx + 1)
    U = np.empty((nt + 1, nx + 1))
    u = initial(x, coeffs)
    u[0] = u[-1] = 0.0
    U[0] = u
    for n in range(1, nt + 1):
        u[1:-1] += r * (u[2:] - 2.0 * u[1:-1] + u[:-2])
        U[n] = u
    return x, np.linspace(0.0, t_final, nt + 1), U


def interpolate(x_grid, t_grid, U, xq, tq):
    """Bilinear (t, x) interpolation of a grid solution to scattered points.

    Linear interpolation is O(dx^2 + dt^2), matching FTCS accuracy, so it does not
    degrade the observed convergence order.
    """
    f = RegularGridInterpolator((t_grid, x_grid), U, method="linear")
    tq, xq = np.broadcast_arrays(np.asarray(tq, float), np.asarray(xq, float))
    return f(np.stack([tq.ravel(), xq.ravel()], axis=-1)).reshape(xq.shape)


def fd_field(alpha, problem, nx, cfl=0.4):
    """FTCS solution with a step size fixed by the upper prior bound.

    Using alpha_max (not alpha) keeps the time grid identical for every candidate alpha,
    so the inverse misfit is a smooth function of alpha.
    """
    nt = stable_steps(problem.alpha_bounds[1], problem.t_final, nx, cfl)
    return ftcs(alpha, problem.coeffs, problem.t_final, nx, nt)


def rel_l2(pred, true):
    return float(np.linalg.norm(pred - true) / np.linalg.norm(true))
