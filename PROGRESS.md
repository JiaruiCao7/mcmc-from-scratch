# Project milestones

## v0.1 · Independent sampling and finite chains

Executed notebooks 01–04. At rate 2 the mean of 100,000 transformed draws was 0.500811 (exact 0.5). The log RMSE slope over 200 independent runs per size was −0.502 (theory −0.5).

## v1.0 · Sampler comparison

Executed notebooks 05–08 and 310 four-chain runs. All 11 tests passed.
Reproduce with `python -m experiments.study`. Each configuration uses ten blocks
of four independent chains from a single seeded stream, restarting the stream across
configurations for paired comparisons. This replaces ten manual seeds. Each chain
discards 2,000 iterations and keeps 10,000. There is no adaptation in these runs.
One block at dimension 50 with fixed scale had a frozen coordinate. Its mean
contributes to RMSE, with missing convergence diagnostics. The valid column
counts blocks with available diagnostics. See results/tables/runs.csv for details.

## v2.0 · Model validation

Executed notebooks 09–10. Cross-checked the study snapshot and fitted an unweighted
logistic model with 4,967 complete records. Three MH prior settings and a separate
PyMC NUTS reference are saved under results/tables. See the two PDF reports.
The notebooks were run cell by cell in Python, with outputs captured and validated
using nbformat. The Jupyter network kernel was unavailable in the build environment.
The downloader was checked with locally staged, hash-verified source files.

## Personal learning log

| Date | Notebook | Notes and questions |
|---|---|---|
| | [01 · Turn percentiles into waiting times](notebooks/01_inverse_transform.ipynb) | |
| | [02 · Sampling from an unnormalised density](notebooks/02_rejection_sampling.ipynb) | |
| | [03 · From samples to integrals](notebooks/03_monte_carlo_integration.ipynb) | |
| | [04 · Where does a chain spend time?](notebooks/04_markov_chains.ipynb) | |
| | [05 · Why count a rejected move?](notebooks/05_metropolis.ipynb) | |
| | [06 · Correct an asymmetric proposal](notebooks/06_metropolis_hastings.ipynb) | |
| | [07 · Update one coordinate at a time](notebooks/07_gibbs_sampling.ipynb) | |
| | [08 · Four chains can miss the same mode](notebooks/08_mcmc_diagnostics.ipynb) | |
| | [09 · Conditional associations in NHANES](notebooks/09_bayesian_logistic_regression.ipynb) | |
| | [10 · Cross-check the posterior](notebooks/10_validation.ipynb) | |
