# Study log

## v0.1 · Independent sampling and finite chains

Executed notebooks 01–04. At rate 2 the mean of 100,000 transformed draws was 0.500811 (exact 0.5). The log RMSE slope over 200 independent runs per size was −0.502 (theory −0.5).

Try predicting how doubling the rate changes each waiting time. Then vary the proposal width in 02 and explain why the acceptance fraction changes.

Next milestones: MH and Gibbs experiments, then Bayesian logistic regression.

## v1.0 · Sampler comparison

Executed notebooks 05–08 and 310 four-chain runs. All 11 tests passed.
Reproduce with `python -m experiments.study`. Each configuration uses ten blocks
of four independent chains from a single seeded stream, restarting the stream across
configurations for paired comparisons. This replaces ten manual seeds. Each chain
discards 2,000 iterations and keeps 10,000. There is no adaptation in these runs.
One block at dimension 50 with fixed scale had a frozen coordinate. Its mean
contributes to RMSE, with missing convergence diagnostics. The valid column
counts blocks with available diagnostics. See results/tables/runs.csv for details.
