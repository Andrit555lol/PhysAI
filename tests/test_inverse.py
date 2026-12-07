import dataclasses

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from physai.experiments import PROTOCOLS, Protocol, inverse
from physai.heat import Problem, fd_field, interpolate
from physai.inverse import fd_inverse, make_observations
from physai.pinn import PinnConfig, train_pinn

P = Problem()


def test_problem_carries_no_truth():
    assert {f.name for f in dataclasses.fields(Problem)} == {"coeffs", "t_final", "alpha_bounds"}


@pytest.mark.parametrize("alpha_true", [0.3, 1.4])
def test_fd_inverse_recovers_different_truths_from_data_only(alpha_true):
    x, t, u, _ = make_observations(P, alpha_true, seed=3, n_max=20)
    alpha_hat, calls = fd_inverse(P, (x, t, u))
    assert alpha_hat == pytest.approx(alpha_true, rel=2e-3)
    assert calls < 40


def test_fd_inverse_respects_bounds():
    x, t, u, _ = make_observations(P, 1.9, seed=0, n_max=16)
    tight = dataclasses.replace(P, alpha_bounds=(0.2, 1.0))
    alpha_hat, _ = fd_inverse(tight, (x, t, u))
    assert 0.2 <= alpha_hat <= 1.0


def _fd_data(problem, alpha, n=16):
    """Observations from the FD model itself, so the misfit is exactly zero at `alpha`."""
    x, t, _, _ = make_observations(problem, 0.5, seed=0, n_max=n)
    return x, t, interpolate(*fd_field(alpha, problem, 64), x, t)


@pytest.mark.parametrize("bound", [0, 1])
def test_fd_inverse_returns_exact_bound_optimum(bound):
    tight = dataclasses.replace(P, alpha_bounds=(0.2, 1.0))
    edge = tight.alpha_bounds[bound]
    alpha_hat, _ = fd_inverse(tight, _fd_data(tight, edge))
    assert alpha_hat == edge  # bounded Brent alone stops strictly inside the bracket


def test_fd_inverse_falls_back_to_scan_when_refinement_fails(monkeypatch):
    failed = OptimizeResult(x=0.9, fun=np.inf, success=False)
    monkeypatch.setattr("physai.inverse.minimize_scalar", lambda *a, **k: failed)
    tight = dataclasses.replace(P, alpha_bounds=(0.2, 1.0))
    alpha_hat, _ = fd_inverse(tight, _fd_data(tight, 0.2), n_scan=5)
    assert alpha_hat == 0.2


def test_observations_are_paired_and_nested():
    a = make_observations(P, 0.5, seed=7, n_max=64)
    b = make_observations(P, 0.5, seed=7, n_max=64)
    for u, v in zip(a, b):
        assert np.array_equal(u, v)
    x, t, _, _ = a
    assert np.all((x > 0) & (x < 1) & (t > 0) & (t <= P.t_final))


def test_pinn_alpha_starts_at_prior_midpoint_and_stays_in_bounds():
    x, t, u, _ = make_observations(P, 0.5, seed=0, n_max=8)
    cfg = PinnConfig(n_collocation=64, alpha_warmup=5)
    seen = []
    train_pinn(P, cfg, 10, 0, data=(x, t, u), checkpoints=(1, 5, 10),
               on_checkpoint=lambda it, s, pred, a: seen.append(a))
    assert seen[0] == seen[1] == pytest.approx(sum(P.alpha_bounds) / 2)
    assert P.alpha_bounds[0] < seen[2] < P.alpha_bounds[1]


def test_protocol_is_immutable_and_hashed():
    p = PROTOCOLS["quick"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.alpha_true = 1.0
    assert p.sha256() == Protocol(**{f.name: getattr(p, f.name) for f in dataclasses.fields(p)}).sha256()
    assert (32, 0.0) in p.conditions() and (8, 0.01) in p.conditions()


def test_inverse_task_scores_against_truth():
    row, = inverse(PROTOCOLS["quick"], "FD", 0, 16, 0.0)
    assert row["alpha_rel_err"] < 1e-2 and row["field_rel_l2"] < 1e-2
    assert row["cost_unit"] == "forward_solves"
