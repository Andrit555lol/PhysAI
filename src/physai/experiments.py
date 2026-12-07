"""Immutable experiment protocol, parallel runner and CSV/metadata export."""

import csv
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .heat import Problem, analytic, fd_field, interpolate, rel_l2
from .inverse import fd_inverse, make_observations
from .pinn import PinnConfig, train_pinn

PINN = PinnConfig(lr=1e-2, data_weight=10.0, alpha_warmup=1000, lr_milestones=(3000,))


@dataclass(frozen=True)
class Protocol:
    name: str
    seeds: tuple[int, ...]
    fd_nx: tuple[int, ...]
    pinn_budgets: tuple[int, ...]
    noise_levels: tuple[float, ...]
    obs_counts: tuple[int, ...]
    inverse_pinn_iters: int
    base_noise: float = 0.01
    base_count: int = 32
    alpha_true: float = 0.5  # used only to make data and to score; never passed to solvers
    problem: Problem = field(default_factory=Problem)
    pinn: PinnConfig = PINN
    inverse_fd_nx: int = 64
    eval_nx: int = 101
    eval_nt: int = 40

    def conditions(self):
        """One-factor-at-a-time design: noise sweep at base count, count sweep at base noise."""
        conds = {(self.base_count, s) for s in self.noise_levels}
        conds |= {(n, self.base_noise) for n in self.obs_counts}
        return sorted(conds)

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    def sha256(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()


PROTOCOLS = {
    "quick": Protocol("quick", seeds=(0, 1), fd_nx=(8, 16, 32, 64), pinn_budgets=(250, 500, 1000),
                      noise_levels=(0.0, 0.01, 0.1), obs_counts=(8, 32), inverse_pinn_iters=1500),
    "full": Protocol("full", seeds=(0, 1, 2, 3, 4), fd_nx=(8, 16, 32, 64, 128, 256),
                     pinn_budgets=(250, 500, 1000, 2000, 4000), noise_levels=(0.0, 0.01, 0.03, 0.1),
                     obs_counts=(8, 16, 32, 64), inverse_pinn_iters=4000),
}


def eval_grid(p: Protocol):
    """Held-out evaluation grid (t > 0), independent of the random observation points."""
    t = np.linspace(0.0, p.problem.t_final, p.eval_nt + 1)[1:]
    x, t = np.meshgrid(np.linspace(0.0, 1.0, p.eval_nx), t)
    return x, t, analytic(x, t, p.alpha_true, p.problem.coeffs)


def fd_forward(p: Protocol, nx):
    xe, te, true = eval_grid(p)
    start = time.perf_counter()
    xg, tg, U = fd_field(p.alpha_true, p.problem, nx)
    seconds = time.perf_counter() - start
    err = rel_l2(interpolate(xg, tg, U, xe, te), true)
    return [dict(method="FD", seed="", nx=nx, nt=len(tg) - 1, iterations="",
                 field_rel_l2=err, runtime_s=seconds)]


def pinn_forward(p: Protocol, seed):
    xe, te, true = eval_grid(p)
    rows = []

    def record(it, seconds, predict, _alpha):
        rows.append(dict(method="PINN", seed=seed, nx="", nt="", iterations=it,
                         field_rel_l2=rel_l2(predict(xe, te), true), runtime_s=seconds))

    train_pinn(p.problem, p.pinn, max(p.pinn_budgets), seed, alpha=p.alpha_true,
               checkpoints=p.pinn_budgets, on_checkpoint=record)
    return rows


def inverse(p: Protocol, method, seed, n_obs, noise):
    # Truth is used here, to synthesise data, and again below for scoring only.
    x, t, u, z = make_observations(p.problem, p.alpha_true, seed, max(p.obs_counts))
    data = (x[:n_obs], t[:n_obs], u[:n_obs] + noise * z[:n_obs])
    xe, te, true = eval_grid(p)
    start = time.perf_counter()
    if method == "FD":
        alpha_hat, cost = fd_inverse(p.problem, data, p.inverse_fd_nx)
        seconds = time.perf_counter() - start
        xg, tg, U = fd_field(alpha_hat, p.problem, p.inverse_fd_nx)
        pred, unit = interpolate(xg, tg, U, xe, te), "forward_solves"
    else:
        predict, alpha_hat, seconds, _ = train_pinn(p.problem, p.pinn, p.inverse_pinn_iters, seed,
                                                    data=data)
        pred, cost, unit = predict(xe, te), p.inverse_pinn_iters, "adam_iterations"
    return [dict(method=method, seed=seed, n_obs=n_obs, noise=noise, alpha_hat=alpha_hat,
                 alpha_abs_err=abs(alpha_hat - p.alpha_true),
                 alpha_rel_err=abs(alpha_hat - p.alpha_true) / p.alpha_true,
                 field_rel_l2=rel_l2(pred, true), runtime_s=seconds, cost=cost, cost_unit=unit)]


TASKS = {"fd_forward": fd_forward, "pinn_forward": pinn_forward, "inverse": inverse}


def _init_worker():
    import torch

    torch.set_num_threads(1)  # one process per run; avoids thread oversubscription


def _run(job):
    p, kind, args = job
    return kind, TASKS[kind](p, *args)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(p: Protocol, out: Path, workers=None):
    out.mkdir(parents=True, exist_ok=True)
    workers = workers or min(8, os.cpu_count() or 1)
    jobs = [(p, "fd_forward", (nx,)) for nx in p.fd_nx]
    jobs += [(p, "pinn_forward", (s,)) for s in p.seeds]
    jobs += [(p, "inverse", (m, s, n, e)) for m in ("PINN", "FD") for s in p.seeds
             for n, e in p.conditions()]
    started, t0 = datetime.now(timezone.utc), time.perf_counter()
    results = {"fd_forward": [], "pinn_forward": [], "inverse": []}
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for kind, rows in pool.map(_run, jobs):  # map preserves job order -> stable CSVs
            results[kind] += rows
    forward = results["fd_forward"] + results["pinn_forward"]
    write_csv(out / "forward_runs.csv", forward)
    write_csv(out / "inverse_runs.csv", results["inverse"])
    (out / "protocol.json").write_text(p.to_json())
    meta = dict(
        protocol=p.name, protocol_sha256=p.sha256(), started_utc=started.isoformat(),
        wall_time_s=time.perf_counter() - t0, workers=workers, torch_threads_per_worker=1,
        sum_run_runtime_s=sum(r["runtime_s"] for r in forward + results["inverse"]),
        n_forward_rows=len(forward), n_inverse_rows=len(results["inverse"]),
        python=sys.version.split()[0], platform=platform.platform(), machine=platform.machine(),
        versions={k: version(k) for k in ("physai", "numpy", "scipy", "torch", "matplotlib")},
        note="runtime_s is solver time per run measured inside parallel workers (CPU only)",
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta
