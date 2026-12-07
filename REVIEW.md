# PhysAI review record

- Implementer: Claude Code. Reviewer and release preparer: Codex. Separate AI roles performed
  the implementation and review. This record covers technical review and local replication.
- Initial implementation reviewed: `dea7f6b72893859a9c5a088a76674c88a8b95e51`.
- Revised benchmark reviewed and used for the full run:
  `a1951e4673ba5041d0409d55f91a8075738e29ed`. This is the float64 branch of the implementation.
  Claude also explored float32 and other worker counts in a separate development folder. The
  delivered comparison uses the reviewed float64 branch.
- Codex checked the Fourier solution, the FTCS update and stability rule, interpolation axes,
  normalized-time chain rule in the PINN, hard constraints, inverse information inputs,
  exact-bound behavior, seed pairing, timing boundaries and aggregation.
- Claude corrected cumulative checkpoint accounting, aligned timing definitions, preserved a
  better endpoint solution or scan fallback, clarified truth use, and added worker validation.
- The test suite covers analytic and numerical properties, endpoint fitting, determinism,
  timing scope and a small end-to-end CLI run. The full experiment is a separate verification.
- For timings, compare only within the CPU, worker count and scope in `metadata.json`. The
  shared initial state, single true alpha, five seeds and exploratory tuning limit inference.
- The archive includes local Git history. It contains synthetic data and uses generic commit
  identities. Git hosting requires a separately specified destination and authorization.

## Execution checks

- Full command: `uv run --locked physai run --out results/full --workers 8`.
  It produced 31 forward rows and 70 inverse rows on an Apple M5 Max CPU.
- After editing the report prose, `uv run --locked pytest -q` passed all 22 tests and
  `uv run --locked physai report results/full` regenerated the figures and aggregate tables.
  The numerical solvers and the experiment protocol match the revised benchmark commit.
- Two executions of the quick protocol with four workers produced identical protocol files
  and matching scientific values across all run and summary rows. Wall times varied.
- The Claude remediation session reported reading adjacent task briefs and logs while looking
  for tuning history. The archive contains the project and synthetic benchmark outputs.
