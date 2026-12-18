# MCMC from Scratch

**How did four chains give me an R-hat of 1.0006 and still miss half the distribution?**

I used a mixture of two normal distributions, one centred at −5 and the other at 5. Both have the same weight and unit variance, so half the draws should fall above zero in the long run. I started all four chains at −5. Of the 40,000 draws I kept, **none** fell above zero.

Then I started two chains at each peak. This time, exactly half the draws were above zero. That sounds about right until you look at the traces. Each chain stayed on the side where it started.

![The top row shows four chains on the left. In the bottom row, two chains remain on each side.](results/figures/modes.png)

You can check both runs in [Notebook 08](notebooks/08_mcmc_diagnostics.ipynb). The first column shows every tenth draw. The proportion above zero uses all the retained draws. In the first run, the chains agreed on the part of the distribution they had seen. In the second, the starting points alone accounted for the 50–50 split.

| Report | Read on GitHub | PDF |
| --- | --- | --- |
| What went wrong when the chains agreed? | [Experiments with known answers](reports/experimental_study.md) | [9 pages](reports/experimental_study.pdf) |
| How much BMI does an odds ratio of 1.77 cover? | [Bayesian logistic regression](reports/healthcare_application.md) | [7 pages](reports/healthcare_application.pdf) |

## How I got to this question

When I first looked at inverse transform sampling, I could follow the algebra. What I couldn’t quite see was why putting a uniform draw through a function would give me an exponential waiting time. One way to see it is to think of the draw as a percentile. If I pick the 90th percentile, what waiting time does that correspond to?

That’s where the [first notebook](notebooks/01_inverse_transform.ipynb) starts. With Markov chain Monte Carlo (MCMC), the next draw depends on where the chain is now. That makes a second question worth asking. How much can I learn from another 10,000 draws if the chain barely moves?

| Question | Where to check |
|---|---|
| How do I turn uniform draws into waiting times? What if I only know a density up to a constant? | [Inverse transforms](notebooks/01_inverse_transform.ipynb) and [rejection sampling](notebooks/02_rejection_sampling.ipynb) |
| How does the error in a sample average change with sample size? What happens when the draws depend on one another? | [Monte Carlo integration](notebooks/03_monte_carlo_integration.ipynb) and [Markov chains](notebooks/04_markov_chains.ipynb) |
| Why keep a rejected step? What changes if the proposal is asymmetric? | [Metropolis](notebooks/05_metropolis.ipynb) and [Metropolis–Hastings](notebooks/06_metropolis_hastings.ipynb) |
| How can a chain update every time and still move slowly? | [Gibbs sampling](notebooks/07_gibbs_sampling.ipynb) and [diagnostics](notebooks/08_mcmc_diagnostics.ipynb) |
| How closely does the sampler agree with PyMC on the same regression model? | [Bayesian logistic regression](notebooks/09_bayesian_logistic_regression.ipynb) and [posterior comparison](notebooks/10_validation.ipynb) |

## Two ways to check the sampler

**When the answer is known.** I varied the proposal scale, correlation, starting points and number of dimensions across 31 settings. For a standard normal target, a proposal standard deviation of 0.01 gave a 99.69% acceptance rate. Across ten runs, the median bulk effective sample size was about **5 out of 40,000**. Increasing the proposal standard deviation to 2.5 brought that figure to about **8,981**. [Experiment report](reports/experimental_study.pdf) · [Results by setting](results/tables/study.csv)

**When the answer has to be estimated.** I used the cohort from our [NHANES group project](data/README.md) to fit an unweighted logistic regression for a single HbA1c reading of at least 6.5%. I kept the data, likelihood and priors the same and compared the random-walk Metropolis–Hastings implementation with PyMC’s No-U-Turn Sampler (NUTS). All four posterior means agreed to within one combined Monte Carlo standard error in this run. That comparison checks the computation. The model describes associations among the 4,967 participants with complete records. [NHANES report](reports/healthcare_application.pdf)

## Running the project

The notebooks include the saved outputs. To run them locally, use Python 3.12 and run these commands from the repository root in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyterlab
```

Notebooks 01–08 and 10 work with the files in this repository. Before running 09, run `python -m data.download` from the repository root. See the [data notes](data/README.md) for the two input files and the inclusion criteria.

| To reproduce | Command or notebook |
|---|---|
| The 310 four-chain runs and their summaries | `python -m experiments.study` |
| The maximum likelihood fit, three prior settings and PyMC comparison | `python -m src.bayesian_logistic` after downloading the inputs |
| The saved figures | Run notebooks 01, 05, 08 and 10 after generating the tables |

These steps overwrite the corresponding local results. Timings depend on the machine, and NUTS estimates can vary across environments. The [project log](PROGRESS.md) explains how to read the tables and records the checks on the saved run.

## References

- Hastings, W. K. (1970). [Monte Carlo sampling methods using Markov chains and their applications](https://doi.org/10.1093/biomet/57.1.97). *Biometrika*, 57(1), 97–109.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). [Rank-normalization, folding, and localization: An improved R̂ for assessing convergence of MCMC](https://doi.org/10.1214/20-BA1221). *Bayesian Analysis*, 16(2), 667–718.
