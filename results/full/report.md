# PhysAI results (full protocol)

Generated from the CSVs in this folder. Protocol SHA-256 `159705147e3bafb8c830ad39c0566c79f103eb2a595f60c6986a459b8ac49d27`;
wall time 198.9 s with 8 parallel worker processes
(1 torch thread each); host CPU Apple M5 Max (18 logical CPUs, arm64);
torch 2.15.0, Python 3.12.16.
True alpha = 0.5: an input to both forward solvers (FD and PINN); in the inverse
problem it is used only to synthesise observations and to score, never passed to either estimator.
Prior bounds [0.1, 2.0], seeds [0, 1, 2, 3, 4].
Statistics across seeds: median [q25, q75]. Interpretation is left to the reviewer.

**Timing scope (`runtime_s`).** Forward: solve/training (PINN cumulative incl. setup, excl. earlier checkpoint predictions) + evaluation-grid prediction; excludes scoring.
Inverse: estimator setup + optimisation; excludes final field prediction and scoring. Contention: wall time measured inside parallel worker processes (1 torch thread each); concurrent workers share CPU, memory bandwidth and caches,
so per-run times are indicative, not isolated benchmarks.

**Development tuning disclosure.** Development used pilot diffusivities in the same heat-equation
family and included runs at the showcase diffusivity. A separate tuning split was unavailable.
Treat the measured comparison as exploratory.

## Forward problem

FTCS observed order (least-squares slope over nx = [8, 16, 32, 64, 128, 256]): **1.997**.

![forward](forward.png)

| method | nx | iterations | n | median | q25 | q75 |
|---|---|---|---|---|---|---|
| FD | 128 |  | 1 | 7.33e-05 | 7.33e-05 | 7.33e-05 |
| FD | 16 |  | 1 | 0.00467 | 0.00467 | 0.00467 |
| FD | 256 |  | 1 | 1.83e-05 | 1.83e-05 | 1.83e-05 |
| FD | 32 |  | 1 | 0.00117 | 0.00117 | 0.00117 |
| FD | 64 |  | 1 | 0.000293 | 0.000293 | 0.000293 |
| FD | 8 |  | 1 | 0.0185 | 0.0185 | 0.0185 |
| PINN |  | 1e+03 | 5 | 0.00687 | 0.00565 | 0.00752 |
| PINN |  | 2e+03 | 5 | 0.0106 | 0.0053 | 0.019 |
| PINN |  | 250 | 5 | 0.0348 | 0.0307 | 0.0396 |
| PINN |  | 4e+03 | 5 | 0.000748 | 0.000479 | 0.00112 |
| PINN |  | 500 | 5 | 0.0149 | 0.0116 | 0.0267 |

## Inverse problem (paired datasets: same points, noise draw and seed for both methods)

![inverse](inverse.png)

### Relative alpha error
| method | n_obs | noise | n | median | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| FD | 16 | 0.01 | 5 | 0.00869 | 0.00667 | 0.0122 | 0.0238 |
| FD | 32 | 0 | 5 | 0.000361 | 0.000244 | 0.000381 | 0.000398 |
| FD | 32 | 0.01 | 5 | 0.00515 | 0.00205 | 0.00608 | 0.0142 |
| FD | 32 | 0.03 | 5 | 0.0146 | 0.00579 | 0.0191 | 0.0419 |
| FD | 32 | 0.1 | 5 | 0.0464 | 0.0191 | 0.0671 | 0.137 |
| FD | 64 | 0.01 | 5 | 0.000739 | 0.000485 | 0.00797 | 0.00977 |
| FD | 8 | 0.01 | 5 | 0.0099 | 0.0014 | 0.00992 | 0.04 |
| PINN | 16 | 0.01 | 5 | 0.0118 | 0.0091 | 0.0158 | 0.0213 |
| PINN | 32 | 0 | 5 | 0.000562 | 0.000447 | 0.0019 | 0.00538 |
| PINN | 32 | 0.01 | 5 | 0.00331 | 0.00282 | 0.00415 | 0.0144 |
| PINN | 32 | 0.03 | 5 | 0.0113 | 0.0097 | 0.0189 | 0.0442 |
| PINN | 32 | 0.1 | 5 | 0.044 | 0.0419 | 0.0541 | 0.157 |
| PINN | 64 | 0.01 | 5 | 0.00535 | 0.000792 | 0.00602 | 0.0103 |
| PINN | 8 | 0.01 | 5 | 0.00835 | 0.00216 | 0.0103 | 0.0331 |

### Relative field L2 error (held-out grid)
| method | n_obs | noise | n | median | q25 | q75 | max |
|---|---|---|---|---|---|---|---|
| FD | 16 | 0.01 | 5 | 0.00392 | 0.00297 | 0.00554 | 0.011 |
| FD | 32 | 0 | 5 | 0.000251 | 0.00025 | 0.000252 | 0.000256 |
| FD | 32 | 0.01 | 5 | 0.00226 | 0.00084 | 0.00299 | 0.00649 |
| FD | 32 | 0.03 | 5 | 0.00667 | 0.00256 | 0.00901 | 0.0197 |
| FD | 32 | 0.1 | 5 | 0.0219 | 0.0088 | 0.0306 | 0.0673 |
| FD | 64 | 0.01 | 5 | 0.000558 | 0.000275 | 0.00358 | 0.00442 |
| FD | 8 | 0.01 | 5 | 0.00448 | 0.000557 | 0.00449 | 0.0188 |
| PINN | 16 | 0.01 | 5 | 0.00516 | 0.00423 | 0.00651 | 0.0107 |
| PINN | 32 | 0 | 5 | 0.000656 | 0.00051 | 0.000806 | 0.0018 |
| PINN | 32 | 0.01 | 5 | 0.00327 | 0.00203 | 0.00376 | 0.00688 |
| PINN | 32 | 0.03 | 5 | 0.00873 | 0.00575 | 0.0115 | 0.0208 |
| PINN | 32 | 0.1 | 5 | 0.0298 | 0.02 | 0.0385 | 0.0733 |
| PINN | 64 | 0.01 | 5 | 0.00181 | 0.00128 | 0.00409 | 0.00464 |
| PINN | 8 | 0.01 | 5 | 0.00535 | 0.00267 | 0.0058 | 0.0189 |

### Inverse estimator runtime (s): setup + optimisation, see timing scope

![runtime](runtime.png)

| method | n_obs | noise | n | median | q25 | q75 |
|---|---|---|---|---|---|---|
| FD | 16 | 0.01 | 5 | 0.234 | 0.233 | 0.237 |
| FD | 32 | 0 | 5 | 0.241 | 0.24 | 0.241 |
| FD | 32 | 0.01 | 5 | 0.235 | 0.234 | 0.237 |
| FD | 32 | 0.03 | 5 | 0.241 | 0.237 | 0.244 |
| FD | 32 | 0.1 | 5 | 0.238 | 0.237 | 0.242 |
| FD | 64 | 0.01 | 5 | 0.234 | 0.232 | 0.241 |
| FD | 8 | 0.01 | 5 | 0.237 | 0.233 | 0.241 |
| PINN | 16 | 0.01 | 5 | 30.5 | 29.8 | 48.4 |
| PINN | 32 | 0 | 5 | 30.6 | 29.1 | 47.6 |
| PINN | 32 | 0.01 | 5 | 44.1 | 28.9 | 51.5 |
| PINN | 32 | 0.03 | 5 | 47 | 29.1 | 59 |
| PINN | 32 | 0.1 | 5 | 29.5 | 28.6 | 44.5 |
| PINN | 64 | 0.01 | 5 | 30.9 | 25 | 47.5 |
| PINN | 8 | 0.01 | 5 | 30.5 | 30.1 | 47.7 |

Cost units: FD = forward FTCS solves (nx=64); PINN = Adam iterations
(4000). See `inverse_runs.csv` column `cost`.
