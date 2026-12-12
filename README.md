# MCMC from Scratch

How much information do 10,000 draws contain? Start with independent samples, then examine what changes when the next draw depends on the current state.

[Project milestones](PROGRESS.md) · [Notebooks](notebooks) · [Experiment results](results/tables)

Use Python 3.12. Run these commands in the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyterlab
```

Notebooks 01–08 run with the included experiment tables. Before running 09, fetch the [NHANES inputs](data/README.md) with `python -m data.download`. Notebook 10 reads the saved model summaries.

![Empirical exponential densities against the exact curve](results/figures/waiting.png)

## What can go wrong?

In one two-peak example, all four chains stayed near the left peak. Rank R-hat was 1.0006. The estimate of the probability above zero was zero, against a known value of 0.5. Starting two chains on each peak revealed the disagreement. Look for crossings in the traces before interpreting the pooled estimates.

![Two starting strategies with trace, autocorrelation and pooled ranks](results/figures/modes.png)

[Sampler study](reports/experimental_study.pdf) · [NHANES model](reports/healthcare_application.pdf) · [Full experiment table](results/tables/study.csv)

| Notebooks | Question | Code |
|---|---|---|
| 01–02 | How can uniform draws produce other distributions? | [Transform and reject](src/sampling.py) |
| 03–04 | How do error and state frequencies behave over time? | [Integration](src/monte_carlo.py), [finite chains](src/markov_chain.py) |
| 05–07 | What makes each transition valid? | [MH](src/metropolis_hastings.py), [Gibbs](src/gibbs.py) |
| 08 | When do starting points, scale, dimension and correlation matter? | [Experiment runner](experiments/study.py) |
| 09–10 | Do two implementations agree on a logistic posterior? | [Regression](src/bayesian_logistic.py) |

## Reproduce the tables

From the root in the same environment, run the following commands. The sampler study works offline. The last two commands require the [public input files](data/README.md). A C++ compiler can speed up PyMC.

```sh
python -m experiments.study
python -m data.download
python -m src.bayesian_logistic
```

Rerun the notebooks to refresh their figures and embedded outputs. The reports summarize the saved run. Wall times and NUTS estimates can vary across systems. The application uses an unweighted complete-case model. Its coefficients describe the selected sample.

![Posterior odds ratios for three covariates](results/figures/odds.png)

## Reading

- Hastings (1970). Monte Carlo sampling methods using Markov chains and their applications. https://doi.org/10.1093/biomet/57.1.97
- Vehtari et al. (2021). Rank-normalization, folding, and localization. https://doi.org/10.1214/20-BA1221
