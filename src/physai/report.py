"""Summaries, charts and a factual Markdown report built only from the exported CSVs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

STYLE = {"FD": dict(color="#257de0", marker="o"), "PINN": dict(color="#f47230", marker="s")}
METRICS = ("alpha_abs_err", "alpha_rel_err", "field_rel_l2", "runtime_s")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#888888", "text.color": "#191919",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def read_csv(path):
    def num(v):
        try:
            return float(v)
        except ValueError:
            return v
    with open(path) as f:
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def stats(values):
    v = np.asarray(values, float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=len(v), median=med, q25=q1, q75=q3, min=v.min(), max=v.max())


def summarize(rows, keys, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        for m in metrics:
            out.append(dict(zip(keys, g), metric=m, **stats([r[m] for r in rs])))
    return out


def fd_order(fd):
    """Least-squares slope of log(error) vs log(dx)."""
    dx = 1.0 / np.array([r["nx"] for r in fd])
    return float(np.polyfit(np.log(dx), np.log([r["field_rel_l2"] for r in fd]), 1)[0])


def _band(ax, xs, groups, method, label=True):
    s = [stats(g) for g in groups]
    med = [q["median"] for q in s]
    ax.fill_between(xs, [q["q25"] for q in s], [q["q75"] for q in s],
                    color=STYLE[method]["color"], alpha=0.18, linewidth=0)
    ax.plot(xs, med, lw=2, ms=8, label=f"{method} (median, IQR)" if label else None,
            **STYLE[method])
    for x, g in zip(xs, groups):
        ax.scatter([x] * len(g), g, s=14, color=STYLE[method]["color"], alpha=0.45, zorder=3)


def plot_forward(forward, out):
    fd = [r for r in forward if r["method"] == "FD"]
    pinn = [r for r in forward if r["method"] == "PINN"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    nx = np.array([r["nx"] for r in fd])
    err = np.array([r["field_rel_l2"] for r in fd])
    a.loglog(nx, err, lw=2, ms=8, label="FTCS (cfl 0.4 at alpha_max)", **STYLE["FD"])
    a.loglog(nx, err[0] * (nx[0] / nx) ** 2, "--", color="#666666", lw=1.2, label="slope -2 reference")
    a.set(xlabel="grid intervals nx", ylabel="relative L2 error (held-out grid)",
          title=f"FD convergence, observed order {fd_order(fd):.2f}")
    a.set_xticks(nx, [str(int(n)) for n in nx])
    a.xaxis.set_minor_locator(NullLocator())
    a.legend(frameon=False)
    budgets = sorted({r["iterations"] for r in pinn})
    _band(b, budgets, [[r["field_rel_l2"] for r in pinn if r["iterations"] == k] for k in budgets], "PINN")
    b.set(xscale="log", yscale="log", xlabel="Adam iterations", ylabel="relative L2 error (held-out grid)",
          title=f"PINN budget sensitivity ({len({r['seed'] for r in pinn})} seeds)")
    b.set_xticks(budgets, [str(int(k)) for k in budgets])
    b.xaxis.set_minor_locator(NullLocator())
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "forward.png")
    plt.close(fig)


def plot_inverse(inv, proto, out):
    sweeps = [("noise", proto["noise_levels"], "n_obs", proto["base_count"], "noise std (absolute)"),
              ("n_obs", proto["obs_counts"], "noise", proto["base_noise"], "observation count")]
    metrics = [("alpha_rel_err", "relative alpha error"), ("field_rel_l2", "relative field L2 (held-out)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    for row, (var, levels, fixed, fixed_val, xlabel) in zip(axes, sweeps):
        sel = [r for r in inv if r[fixed] == fixed_val]
        for ax, (m, ylabel) in zip(row, metrics):
            for method in STYLE:
                groups = [[max(r[m], 1e-8) for r in sel if r["method"] == method and r[var] == lv]
                          for lv in levels]
                _band(ax, range(len(levels)), groups, method)
            ax.set_xticks(range(len(levels)), [f"{lv:g}" for lv in levels])
            ax.set(yscale="log", xlabel=xlabel, ylabel=ylabel,
                   title=f"{ylabel} vs {var} ({fixed}={fixed_val:g})")
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"Inverse alpha recovery: paired FD vs PINN, {len(proto['seeds'])} seeds per point",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(out / "inverse.png")
    plt.close(fig)


def plot_runtime(inv, out):
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, method in enumerate(STYLE):
        v = [r["runtime_s"] for r in inv if r["method"] == method]
        jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(v))
        ax.scatter(i + jitter, v, s=16, alpha=0.5, color=STYLE[method]["color"])
        ax.hlines(np.median(v), i - 0.25, i + 0.25, color="#191919", lw=2)
        ax.annotate(f"median {np.median(v):.2f} s", (i + 0.28, np.median(v)), va="center")
    ax.set_xticks(range(len(STYLE)), list(STYLE))
    ax.set(yscale="log", xlim=(-0.5, 2.1), ylabel="estimator wall time per run (s)",
           title="Inverse runtime per run (all conditions)")
    fig.savefig(out / "runtime.png")
    plt.close(fig)


def _table(rows, keys):
    head = "| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n"
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)  # noqa: E731
    return head + "".join("| " + " | ".join(fmt(r[k]) for k in keys) + " |\n" for r in rows)


def make_report(out: Path):
    out = Path(out)
    forward, inv = read_csv(out / "forward_runs.csv"), read_csv(out / "inverse_runs.csv")
    proto, meta = json.loads((out / "protocol.json").read_text()), json.loads((out / "metadata.json").read_text())
    fsum = summarize(forward, ("method", "nx", "iterations"), ("field_rel_l2", "runtime_s"))
    isum = summarize(inv, ("method", "n_obs", "noise"), METRICS)
    for name, rows in (("summary_forward.csv", fsum), ("summary_inverse.csv", isum)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    plot_forward(forward, out)
    plot_inverse(inv, proto, out)
    plot_runtime(inv, out)
    fd = [r for r in forward if r["method"] == "FD"]
    pick = lambda rows, m: [r for r in rows if r["metric"] == m]  # noqa: E731
    text = f"""# PhysAI results ({meta['protocol']} protocol)

Generated from the CSVs in this folder. Protocol SHA-256 `{meta['protocol_sha256']}`;
wall time {meta['wall_time_s']:.1f} s with {meta['workers']} parallel worker processes
(1 torch thread each); host CPU {meta['cpu_model']} ({meta['logical_cpus']} logical CPUs, {meta['machine']});
torch {meta['versions']['torch']}, Python {meta['python']}.
True alpha = {proto['alpha_true']}: an input to both forward solvers (FD and PINN); in the inverse
problem it is used only to synthesise observations and to score, never passed to either estimator.
Prior bounds {proto['problem']['alpha_bounds']}, seeds {proto['seeds']}.
Statistics across seeds: median [q25, q75]. Interpretation is left to the reviewer.

**Timing scope (`runtime_s`).** Forward: {meta['runtime_scope']['forward']}.
Inverse: {meta['runtime_scope']['inverse']}. Contention: {meta['runtime_scope']['contention']},
so per-run times are indicative, not isolated benchmarks.

**Development tuning disclosure.** The PINN settings (learning rate, lr milestone, data weight,
alpha warm-up, network size, collocation count) and the FD inverse settings (grid nx, scan size)
were chosen during development from pilot runs on this same problem, the same true alpha, and
seeds and conditions that overlap the showcased protocol. There is no separate tuning split, so
this is not a held-out method comparison; treat the results as in-sample for both methods.

## Forward problem

FTCS observed order (least-squares slope over nx = {[int(r['nx']) for r in fd]}): **{fd_order(fd):.3f}**.

![forward](forward.png)

{_table(pick(fsum, 'field_rel_l2'), ('method', 'nx', 'iterations', 'n', 'median', 'q25', 'q75'))}
## Inverse problem (paired datasets: same points, noise draw and seed for both methods)

![inverse](inverse.png)

### Relative alpha error
{_table(pick(isum, 'alpha_rel_err'), ('method', 'n_obs', 'noise', 'n', 'median', 'q25', 'q75', 'max'))}
### Relative field L2 error (held-out grid)
{_table(pick(isum, 'field_rel_l2'), ('method', 'n_obs', 'noise', 'n', 'median', 'q25', 'q75', 'max'))}
### Inverse estimator runtime (s): setup + optimisation, see timing scope

![runtime](runtime.png)

{_table(pick(isum, 'runtime_s'), ('method', 'n_obs', 'noise', 'n', 'median', 'q25', 'q75'))}
Cost units: FD = forward FTCS solves (nx={proto['inverse_fd_nx']}); PINN = Adam iterations
({proto['inverse_pinn_iters']}). See `inverse_runs.csv` column `cost`.
"""
    (out / "report.md").write_text(text)
    return out / "report.md"
