# Project log

## v0.1 · Checking results against known values

In [Notebook 01](notebooks/01_inverse_transform.ipynb), the first 100 waiting times gave a sample variance of 0.2507. With 1,000 draws it moved further away from the theoretical value of 0.25, to 0.2343. Both samples came from the same sequence. A single sequence makes it hard to judge how much accuracy usually improves with sample size.

[Notebook 03](notebooks/03_monte_carlo_integration.ipynb) takes a different approach. For each sample size, I estimated the same integral 200 times and calculated the root mean square error (RMSE) against its exact value. The slope of log RMSE against log sample size was −0.502, close to the theoretical −0.5 for independent draws.

## v1.0 · Comparing samplers

[Notebook 08](notebooks/08_mcmc_diagnostics.ipynb) starts the chains exactly at the peaks. The [repeated experiment](experiments/study.py) adds independent standard normal offsets to the starting points. In six of the ten runs that started near the left peak, all 40,000 retained draws were at or below zero.

### How to read the experiment tables

- [runs.csv](results/tables/runs.csv) has one row per group of four chains. Each chain discards the first 2,000 iterations and keeps the next 10,000. The sampler settings stay fixed throughout. Each Gibbs iteration updates both coordinates.
- [study.csv](results/tables/study.csv) has one row per setting. Each of the 31 settings has ten runs. For each setting the generator restarts at seed 731 and produces 40 chains in one batch. The ten groups within a batch use different draws. Settings can share random numbers.
- The estimates refer to the first coordinate. Its true mean is zero in every experiment. `rmse` measures error in the estimated mean across ten runs. `right_mass` is the average fraction of retained draws above zero. The table reports mean acceptance for Metropolis and median diagnostics across runs.
- `valid` counts runs with a calculable R-hat. In one 50-dimensional run with a fixed proposal scale, at least one chain had a constant first coordinate. Its estimate contributes to RMSE. The diagnostic medians for this setting use the other nine runs.
- `seconds` is the batch sampling time divided by ten, including warm-up. `ess_per_s` uses bulk effective sample size and this average time.

## v2.0 · Comparing two implementations of the same model

The [NHANES analysis](reports/healthcare_application.pdf) uses 4,967 complete records. The [maximum likelihood fit](results/tables/mle.csv) supplies a starting point and a covariance matrix for the random walk. In [mh.csv](results/tables/mh.csv), `width` is the prior standard deviation for the slopes. The rows with `width = 1` use the same priors as [nuts.csv](results/tables/nuts.csv).

[Notebook 10](notebooks/10_validation.ipynb) compares the posterior means on the log odds scale. The largest absolute difference was 0.00431 for the sex coefficient, about one combined Monte Carlo standard error. The figure shows posterior medians and 95% credible intervals on the odds ratio scale.

### Reproducibility checks

All 11 tests passed. The ten saved notebooks were executed cell by cell in Python and checked with nbformat. Running the full set through a fresh Jupyter kernel remains unverified. The input download and checksum checks passed in a clean checkout.

## Personal learning log

| Date | Notebook | Notes and questions |
|---|---|---|
| | [01 · From a percentile to a waiting time](notebooks/01_inverse_transform.ipynb) | |
| | [02 · Rejection sampling with an unnormalised density](notebooks/02_rejection_sampling.ipynb) | |
| | [03 · How many more draws would halve the error?](notebooks/03_monte_carlo_integration.ipynb) | |
| | [04 · Where does a Markov chain spend its time?](notebooks/04_markov_chains.ipynb) | |
| | [05 · Why keep a rejected step?](notebooks/05_metropolis.ipynb) | |
| | [06 · What changes when the proposal is asymmetric?](notebooks/06_metropolis_hastings.ipynb) | |
| | [07 · Why can Gibbs sampling move so slowly?](notebooks/07_gibbs_sampling.ipynb) | |
| | [08 · Can four chains miss the same peak?](notebooks/08_mcmc_diagnostics.ipynb) | |
| | [09 · How uncertain is the BMI coefficient?](notebooks/09_bayesian_logistic_regression.ipynb) | |
| | [10 · Do the two samplers agree?](notebooks/10_validation.ipynb) | |
