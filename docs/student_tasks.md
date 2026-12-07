# Student replication tasks

Use the [research journal template](research_journal_template.md) for every task. Write down
your prediction before you run anything.

## A. Reproduce

1. `uv sync --locked && uv run --locked pytest -q && uv run --locked physai run --out results/reproduction --workers 8`. Compare your `summary_*.csv` with the
   shipped one. Which columns match exactly? Which differ, and why? (Hint: seeds vs timings.)
2. Check that `protocol_sha256` in your `metadata.json` matches. Change one setting and confirm
   that the hash changes.

## B. Verify the numerics

3. Derive the analytic solution by separation of variables. Show that it satisfies the PDE, the
   initial condition and both boundary conditions.
4. Derive the FTCS stability limit `r ≤ 1/2` with von Neumann analysis. Run `ftcs` with r = 0.55
   (bypass the guard in a scratch copy) and describe what happens.
5. Replace bilinear interpolation with nearest-neighbour interpolation in the convergence study.
   What observed order do you get, and why?
6. At r = 1/6, FTCS has a fourth-order error cancellation. Set the step count so that r = 1/6
   exactly and measure the observed order. Is interpolation now the bottleneck?

## C. Probe the inverse problem

7. Plot the FD misfit `J(alpha)` over the prior bounds for clean data and for sigma = 0.1. Is it
   unimodal? How does its curvature relate to the spread of alpha_hat across seeds?
8. Add a Tikhonov term `lambda (alpha - alpha_0)^2` to both methods, with alpha_0 = the prior
   midpoint. Sweep lambda. When does it help, and when does it bias the estimate?
9. Repeat the inverse study at alpha_true = 1.5 without retuning. Predict the outcome for both
   methods before running and compare it with the results.
10. Restrict observations to t ≤ 0.05 or t ≥ 0.15. Which time window identifies alpha better,
    and why? (Think about which modes are still alive.)

## D. Budget fairness

11. Give the PINN an L-BFGS phase after Adam, or give FD a coarser grid (nx = 16). How does
    the wall-time/accuracy trade-off change? Propose a fair budget definition and defend it.
12. Run `uv run --locked physai run --quick --out results/serial --workers 1` and the same quick protocol with multiple workers and compare the runtimes with the parallel run. What does this
    say about the runtime column?

## E. Report

13. Write a one-page interpretation of `results/full/report.md`. Keep facts (with citations to
    CSV rows) separate from claims, and state the threats to validity.
