import csv
import dataclasses
import json
import time

import numpy as np
import pytest

from physai.cli import main
from physai.experiments import PROTOCOLS
from physai.heat import Problem, initial
from physai.pinn import PinnConfig, train_pinn

P = Problem()


def test_pinn_hard_constraints_hold_exactly_before_training():
    predict, *_ = train_pinn(P, PinnConfig(n_collocation=16), 1, seed=0, alpha=0.5)
    x = np.linspace(0, 1, 9)
    assert np.allclose(predict(x, np.zeros_like(x)), initial(x, P.coeffs), atol=1e-12)
    assert np.allclose(predict(np.array([0.0, 1.0]), np.array([0.1, 0.2])), 0.0, atol=1e-12)


def test_pinn_training_is_seed_deterministic_and_reduces_loss():
    cfg = PinnConfig(n_collocation=128)
    r1 = train_pinn(P, cfg, 60, seed=1, alpha=0.5)
    r2 = train_pinn(P, cfg, 60, seed=1, alpha=0.5)
    r0 = train_pinn(P, cfg, 1, seed=1, alpha=0.5)
    assert r1[3] == r2[3] and r1[3] < r0[3]


def test_cli_end_to_end_tiny(tmp_path, monkeypatch):
    tiny = dataclasses.replace(
        PROTOCOLS["quick"], name="tiny", seeds=(0,), fd_nx=(8, 16), pinn_budgets=(5, 10),
        noise_levels=(0.0, 0.01), obs_counts=(8, 32), inverse_pinn_iters=10,
        pinn=PinnConfig(n_collocation=64, alpha_warmup=2))
    monkeypatch.setitem(PROTOCOLS, "quick", tiny)
    main(["run", "--quick", "--out", str(tmp_path), "--workers", "1"])
    for f in ("forward_runs.csv", "inverse_runs.csv", "summary_inverse.csv", "metadata.json",
              "protocol.json", "report.md", "forward.png", "inverse.png", "runtime.png"):
        assert (tmp_path / f).exists(), f
    rows = list(csv.DictReader(open(tmp_path / "inverse_runs.csv")))
    assert len(rows) == 2 * len(tiny.conditions())  # one paired run per method
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["protocol_sha256"] == tiny.sha256() and "torch" in meta["versions"]
    assert "sum_run_runtime_s" not in meta and meta["cpu_model"] and meta["logical_cpus"] >= 1
    assert set(meta["runtime_scope"]) == {"forward", "inverse", "contention"}
    report = (tmp_path / "report.md").read_text()
    assert "input to both forward solvers" in report and "measured comparison as exploratory" in report
    pinn = [r for r in csv.DictReader(open(tmp_path / "forward_runs.csv")) if r["method"] == "PINN"]
    assert float(pinn[0]["runtime_s"]) < float(pinn[1]["runtime_s"])  # cumulative per checkpoint


@pytest.mark.parametrize("bad", ["0", "-2", "x"])
def test_cli_rejects_non_positive_workers(bad, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--quick", "--workers", bad])
    assert exc.value.code == 2 and "must be a positive integer" in capsys.readouterr().err


def test_pinn_seconds_exclude_checkpoint_callbacks():
    def slow(*_):
        time.sleep(0.2)

    *_, seconds, _ = train_pinn(P, PinnConfig(n_collocation=16), 3, seed=0, alpha=0.5,
                                checkpoints=(1, 2), on_checkpoint=slow)
    assert 0 < seconds < 0.2
