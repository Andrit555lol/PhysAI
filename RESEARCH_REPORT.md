# PhysAI research report

## Question

On a 1D heat equation, how do finite differences and a physics-informed neural network (PINN) compare in forward prediction and in estimating diffusivity from sparse, noisy observations? The working hypothesis was that finite differences would offer better forward accuracy and runtime, while the inverse advantage might depend on the observations.

## Design

For dimensionless x ∈ [0, 1] and t ∈ [0, 0.2], solve uₜ = αuₓₓ with zero Dirichlet boundaries and initial condition sin(πx) + 0.5 sin(2πx) + 0.25 sin(3πx). Each sine mode decays as exp(−α(kπ)²t), giving the analytic reference. The forward methods receive α = 0.5. Inverse methods receive α bounds [0.1, 2.0] and the same synthetic measurements at scattered interior points. Within each seed the observation-count sweep uses nested subsets and the noise sweep rescales a shared Gaussian draw. The analytic truth generates the data and scores the inverse fits on a separate space–time grid.

The finite difference solver uses explicit forward-time centered-space (FTCS) with time steps proportional to Δx². The inverse baseline uses the same scheme inside a bounded scalar least-squares fit. The PINN builds the initial and boundary conditions into its trial field, minimizes the heat-equation residual at collocation points, and adds measurement loss for inverse fitting. Both methods share the physical model and bounds. Their objectives and computational budgets differ.

## Results

**Forward.** Across 8–256 intervals, the fitted FTCS spatial order was **1.997**. At 64 intervals FTCS had **0.029%** relative field L₂ error and took **0.0105 s**. At 4,000 Adam steps the median PINN had **0.075%** error and took **28.6 s** across five seeds. The PINN median changed from 0.687% at 1,000 steps to 1.061% at 2,000, illustrating that lower error did not follow every budget increase.

**Inverse.** These are medians across the same five seeds in each condition. α error is |α̂ − α|/α. Field error is ‖û − u‖₂/‖u‖₂ on the evaluation grid. Wins compare α error within each paired dataset.

| Readings | Noise SD | FTCS α error | PINN α error | FTCS field L₂ | PINN field L₂ | PINN α wins / 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.01 | 0.990% | 0.835% | 0.448% | 0.535% | 3 |
| 16 | 0.01 | 0.869% | 1.182% | 0.392% | 0.516% | 1 |
| 32 | 0 | 0.036% | 0.056% | 0.025% | 0.066% | 0 |
| 32 | 0.01 | 0.515% | 0.331% | 0.226% | 0.327% | 2 |
| 32 | 0.03 | 1.455% | 1.132% | 0.667% | 0.873% | 2 |
| 32 | 0.1 | 4.641% | 4.402% | 2.187% | 2.980% | 2 |
| 64 | 0.01 | 0.074% | 0.535% | 0.056% | 0.181% | 1 |

FTCS had lower median field error in all seven conditions. At 32 readings and noise SD 0.01, PINN had the smaller marginal α-error median and won 2 of five paired α-error comparisons. Across all inverse runs, median fit times were **0.237 s** for FTCS and **30.6 s** for PINN. The five seeds are a descriptive sample. Inspect each run, median, interquartile range, and range in the bundled CSVs before interpreting small differences.

## Limits and replication

The analytic synthetic data assume known initial and boundary conditions, constant α, and independent Gaussian measurement noise within a dataset. The study uses one true α, five seeds, a one-factor-at-a-time design and one final PINN configuration. Protocol development explored settings on this benchmark family, so the results are exploratory. The seed spread combines differences in synthetic measurements and PINN optimization. Timings are worker wall times on one CPU and include contention. The baseline uses a conservative time step based on the prior upper bound, which also slows the forward baseline. PINN timing includes training from scratch for each run. Cross-device runtimes and exact floating-point agreement can vary.

A student replication can predefine new diffusivities and seeds, then compare both methods with fixed settings. A second extension can vary sensor locations while holding the noise and count fixed. Record the hypothesis and exact changes in the journal and report student work with its own attribution.

## Provenance

- Benchmark source commit `a1951e4673ba5041d0409d55f91a8075738e29ed`
- Protocol SHA-256 `159705147e3bafb8c830ad39c0566c79f103eb2a595f60c6986a459b8ac49d27`
- Apple M5 Max CPU, 8 workers, Python 3.12.16, PyTorch 2.15.0. Solver batch wall time 198.9 s includes worker setup and data export. Plot generation follows that timer.
- Full per-run data, summaries, charts and protocol are in `results/full/` in the project archive.
- Claude implemented the benchmark. Codex reviewed pinned code independently of implementation, reran the benchmark and wrote this interpretation. Student replication is prospective.

PINN background. Raissi, Perdikaris, and Karniadakis, *Journal of Computational Physics* 378 (2019). [Paper](https://doi.org/10.1016/j.jcp.2018.10.045).
