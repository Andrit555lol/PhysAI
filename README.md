# PhysAI: FTCS vs PINN on the 1D heat equation

A small, reproducible CPU study comparing a classical explicit finite-difference solver
with a physics-informed neural network (PINN). It covers two tasks:

1. **Forward:** solve the heat equation with known diffusivity. Measure FD grid convergence and
   PINN training-budget sensitivity.
2. **Inverse:** recover a bounded diffusivity `alpha` from sparse interior observations, clean or
   noisy, using identical paired datasets for both methods.

The experiment runs locally on CPU. Setup downloads open-source packages. The analytic
solution generates all data. The repository has no configured remote.

## Quick start (Apple Silicon / any CPU, Python 3.12, [uv](https://docs.astral.sh/uv/))

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked physai run --quick --out results/quick --workers 4
uv run --locked physai run --out results/reproduction --workers 8
uv run --locked physai report results/reproduction
```

The archive includes the measured full run at `results/full/`. The reproduction command writes
to a fresh path so the bundled evidence stays available. Omitting `--quick` selects the full
protocol. Omitting `--out` selects `results/<protocol>/`. The default worker count is the smaller
of eight and the number of logical CPUs. Set `--workers 1` to reduce concurrent memory use.
Full runs take several minutes on the tested Apple Silicon CPU. The protocol and seeded scientific
metrics are reproducible in the same environment. Runtimes vary, and cross-platform floating-point
results may differ slightly.

## Mathematical problem

Dimensionless heat equation on x ∈ [0, 1], t ∈ [0, T], with T = 0.2:

```
u_t = alpha * u_xx
u(0, t) = u(1, t) = 0                                  (homogeneous Dirichlet)
u(x, 0) = sum_k b_k sin(k pi x),  b = (1, 0.5, 0.25)   (multimode, known)
```

Analytic truth (separation of variables):

```
u(x, t) = sum_k b_k exp(-alpha (k pi)^2 t) sin(k pi x)
```

True `alpha = 0.5`. Prior bounds `alpha ∈ [0.1, 2.0]`.

### FTCS (explicit finite differences)

```
u_i^{n+1} = u_i^n + r (u_{i+1}^n - 2 u_i^n + u_{i-1}^n),   r = alpha dt / dx^2
```

- Stability requires `r ≤ 1/2`. The step count is `nt = ceil(alpha_max T nx² / 0.4)`. It is
  set from the **upper prior bound**, so every candidate alpha is stable on the same time grid,
  which keeps the inverse misfit smooth in alpha. For the forward runs this gives r = 0.1.
- With `dt ∝ dx²`, the truncation error is O(dt + dx²) = O(dx²).
- Values off the grid (observation points, evaluation grid) come from **bilinear (t, x)
  interpolation**, which is also O(dx²), so the scheme's order is preserved. The test suite checks
  that the observed order is 2 *after* interpolation.

### PINN with hard constraints

```
u_theta(x, t) = u0(x) + tau x (1 - x) N_theta(x, tau),   tau = t / T
```

This form satisfies the initial and boundary conditions exactly, so the loss contains only the
T-scaled residual `u_tau - alpha T u_xx`, which is O(1) here, plus a data term for the inverse
problem:

```
L = mean_col (u_tau - alpha T u_xx)^2  +  w_data * mean_obs (u_theta - y)^2
```

Network: tanh MLP, 3×32, 1000 uniform collocation points that are fixed per seed. The
precision is float64.

Training schedule (fixed, in the protocol): Adam with lr 1e-2, dropping 10× at iteration 3000.
The milestones don't depend on the budget, so the error after k iterations of a long run equals
the error of a k-iteration run. The forward budget sweep is therefore read from checkpoints of
one run per seed.

For the inverse problem, `alpha = lo + (hi - lo) sigmoid(s)`. It starts at the prior midpoint
(1.05) and stays frozen for the first 1000 iterations (warm-up), with `w_data = 10`.

### Inverse FD baseline: bounded scalar least squares

```
alpha_hat = argmin_{alpha ∈ [lo, hi]}  mean_i (FTCS_alpha(x_i, t_i) - y_i)^2      (nx = 64)
```

The method runs a coarse geometric scan with 12 points over the prior bounds, then refines with
bounded Brent (`xatol 1e-6`) inside the bracket around the best scan point. It keeps the
better fit and retains the scan result if refinement fails. The raw data records the number of
FTCS solves per fit.

## Fairness and design decisions

- **Same information for both methods:** the same `Problem` (initial-condition coefficients, T,
  bounds), the same observations, and the same seed. `Problem` has no true-alpha field. In the inverse
  problem, the runner uses truth to synthesize observations and score results. The two forward
  methods receive the known diffusivity.
- **Paired, nested datasets:** for each seed, the points and one standard-normal noise vector `z`
  are drawn once. A condition `(n, sigma)` uses the first n points and `y = u + sigma z`. Noise
  and count sweeps therefore change only the factor under study (common random numbers).
- **Design:** one factor at a time. The noise sweep {0, 0.01, 0.03, 0.1} runs at n = 32; the
  count sweep {8, 16, 32, 64} runs at sigma = 0.01. Noise is absolute (max |u0| ≈ 1.2). Points
  are drawn from x ∈ [0.02, 0.98], t ∈ [0.02T, T].
- **Regularisation:** neither method adds an explicit regulariser. Both use the same hard prior
  bounds, implemented as a box for FD and a sigmoid map for the PINN. For one scalar with an
  informative forward model the problem is well posed, and the bounds act as the regulariser. The residual penalizes disagreement
  with the PDE in the PINN field. A shared Tikhonov penalty is a student extension.
- **Budget:** the two costs are not commensurable (about 23 FTCS solves vs 4000 Adam
  iterations), so the study reports both raw costs (`cost`, `cost_unit`) and measured wall time.
  FD gets a strong but standard budget; the PINN gets a fixed schedule large enough to converge
  on development cases. The benchmark compares these fixed settings and reports timings.
- **Held-out evaluation:** field errors are measured on a 101 × 40 regular grid over t ∈ (0, T].
  That grid is independent of the random observation points. The metrics are relative field L2,
  absolute and relative alpha error, and runtime.
- **Robust summaries:** median, IQR, min and max across seeds (`summary_*.csv`).
- **Immutable protocol:** frozen dataclasses (`Protocol`, `Problem`, `PinnConfig`), exported as
  `protocol.json` together with its SHA-256 hash in `metadata.json`.

### Hyperparameter development: honest disclosure

Claude explored PINN settings on the same heat-equation family, including pilot values at
alpha = 0.3, 1.2 and 1.8. Development also included quick and full protocol runs at the
showcase value. The deliverable uses the reviewed float64 configuration at alpha = 0.5.
The pilot runs did not use a formally isolated tuning split. Treat the showcase as exploratory
and use new true values and new seeds for a prospective extension.

## Outputs (`results/<protocol>/`)

| File | Contents |
|---|---|
| `forward_runs.csv` | one row per FD grid / PINN seed × budget: error, wall time |
| `inverse_runs.csv` | one row per method × seed × condition: alpha_hat, errors, wall time, cost |
| `summary_forward.csv`, `summary_inverse.csv` | median / IQR / min / max across seeds |
| `protocol.json`, `metadata.json` | full protocol, hash, versions, platform, start time, actual wall time |
| `forward.png`, `inverse.png`, `runtime.png` | charts built from the CSVs |
| `report.md` | factual tables and charts; interpretation is left to the reviewer |

## Limitations

- Forward runtime includes setup, solve or training, and grid prediction. Inverse runtime
  includes setup and fitting. Scoring and inverse field prediction follow the timer. Runs share
  a CPU with other workers, so report timing together with the worker count and CPU model.
- One true alpha, one initial state, and five seeds. The seeds vary the observation draws and the
  PINN initialisation together.
- The FD inverse uses nx = 64. Its O(dx²) model error sets a floor (about 4e-4 relative alpha
  error on clean data).
- The PINN forward error is not monotone in budget before the lr drop at iteration 3000
  (Adam noise at lr 1e-2).

## Layout

```
src/physai/heat.py         analytic solution, FTCS, interpolation, metrics
src/physai/pinn.py         hard-constraint PINN, forward and inverse training
src/physai/inverse.py      paired observations, FD bounded least squares
src/physai/experiments.py  frozen protocols, parallel runner, CSV/metadata export
src/physai/report.py       summaries, charts, report.md (reads CSVs only)
src/physai/cli.py          `physai run` / `physai report`
tests/                     focused tests
docs/                      research journal template, student replication tasks
```

Read the [research report](RESEARCH_REPORT.md) for the measured comparison,
the [review record](REVIEW.md) for provenance, and the [AI disclosure](AI_DISCLOSURE.md)
for authorship. The [journal](docs/research_journal_template.md) and
[student tasks](docs/student_tasks.md) support a separate student-authored replication.

For PINN background, see [Raissi, Perdikaris, and Karniadakis (2019)](https://doi.org/10.1016/j.jcp.2018.10.045).
