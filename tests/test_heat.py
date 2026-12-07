import numpy as np
import pytest

from physai.heat import Problem, analytic, fd_field, ftcs, initial, interpolate, rel_l2

P = Problem()


def test_analytic_satisfies_ic_bc_and_pde():
    x = np.linspace(0, 1, 11)
    assert np.allclose(analytic(x, 0.0, 0.7, P.coeffs), initial(x, P.coeffs))
    assert np.allclose(analytic([0.0, 1.0], 0.1, 0.7, P.coeffs), 0.0, atol=1e-14)
    xi, t, h, a = 0.37, 0.05, 1e-4, 0.7
    u_t = (analytic(xi, t + h, a, P.coeffs) - analytic(xi, t - h, a, P.coeffs)) / (2 * h)
    u_xx = (analytic(xi + h, t, a, P.coeffs) - 2 * analytic(xi, t, a, P.coeffs)
            + analytic(xi - h, t, a, P.coeffs)) / h**2
    assert u_t == pytest.approx(a * u_xx, rel=1e-5)


def test_ftcs_rejects_unstable_step():
    with pytest.raises(ValueError):
        ftcs(1.0, P.coeffs, 0.2, nx=32, nt=10)


def test_interpolation_exact_for_bilinear_function():
    xg, tg = np.linspace(0, 1, 5), np.linspace(0, 0.2, 4)
    U = 2 * tg[:, None] + 3 * xg[None, :]
    xq, tq = np.array([0.13, 0.91]), np.array([0.07, 0.19])
    assert np.allclose(interpolate(xg, tg, U, xq, tq), 2 * tq + 3 * xq)


def test_ftcs_second_order_convergence_with_interpolation():
    x, t = np.meshgrid(np.linspace(0, 1, 37), np.linspace(0.01, P.t_final, 9))
    true = analytic(x, t, 0.5, P.coeffs)
    errs = [rel_l2(interpolate(*fd_field(0.5, P, nx), x, t), true) for nx in (16, 32)]
    assert np.log2(errs[0] / errs[1]) == pytest.approx(2.0, abs=0.15)
