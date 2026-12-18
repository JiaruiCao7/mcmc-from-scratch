<!-- MCMC FROM SCRATCH    ·    NHANES / JiaruiCao7/mcmc-from-scratch / 1bdc463c6bafe3b6b378367b582cfad658404103 -->

<!-- BAYESIAN LOGISTIC REGRESSION    /    TWO SAMPLERS -->

# What does an odds ratio of 1.77 cover?

*Jiarui Cao · 18 December 2026 · [Analysis version 1bdc463](https://github.com/JiaruiCao7/mcmc-from-scratch/tree/1bdc463c6bafe3b6b378367b582cfad658404103)*

> My sampler gave me 1.77 for BMI. So did PyMC. The detail I’d be most reluctant to leave out of that sentence is how far apart the two BMI values were.

I’d standardised body mass index (BMI) before fitting the regression. One unit in the model covers 7.03 kg/m² in the data. For a difference of just 1 kg/m², the same estimate comes to about 1.085.

I used 4,967 complete records from our NHANES group project to check my implementation of Metropolis–Hastings (MH). I fitted the same model with PyMC’s No-U-Turn Sampler (NUTS). The outcome is whether one HbA1c reading reached 6.5% among adults who met the study criteria.

![The two samplers give similar posterior medians and intervals for all three odds ratios.](figures/sampler_intervals.png)

*The points show posterior medians and the lines cover the central 95% of the draws. Each comparison holds the other two predictors fixed. One standard deviation (SD) of age is 18.25 years.*

### How close is close enough?

Rounding to two decimal places hides the difference I wanted to measure. On the log odds scale, the two posterior means for BMI differed by 0.00091. Repeating the sampling alone could easily account for a difference that size.

This gave me a way to check the calculation on a model whose exact answer I didn’t know. I still had to decide who was in the sample, what the coefficients meant and how much the prior mattered. Agreement between two samplers can’t answer those questions for me.

[Model](../src/bayesian_logistic.py) · [MH estimates](../results/tables/mh.csv) · [NUTS estimates](../results/tables/nuts.csv) · [Comparison](../notebooks/10_validation.ipynb)

---

<!-- NHANES    /    THE ANALYSIS SAMPLE -->

## Why did 5,026 become 4,967?

> I could account for 59 people missing from the regression by looking at one column. One of those 59 had an HbA1c reading at or above the threshold.

Our group used the August 2021–August 2023 US National Health and Nutrition Examination Survey (NHANES). I brought across two files from a fixed version of that project. One has the measurements. The other tells me who met the group’s criteria, including the checks on reported diabetes, medication responses and pregnancy.

| Step | Adults | HbA1c ≥ 6.5% | Unweighted share |
| --- | ---: | ---: | ---: |
| Group study | 5,026 | 126 | 2.51% |
| Missing BMI | 59 | 1 | 1.69% |
| **Complete records** | 4,967 | 125 | 2.52% |

I joined the files by participant ID and required one match per ID. Among eligible adults, dropping rows with any missing predictor or outcome removed exactly the 59 with missing BMI. A single positive reading among those 59 tells me very little about how they might differ from everyone else.

### Why the group’s 2.2% is different

The group used survey weights to estimate a proportion in the eligible population. Here every row contributes once to the likelihood. Even before the BMI exclusions, dividing 126 by 5,026 gives 2.51%. Dropping 59 records explains only a small part of the numerical difference.

| Design column | Value at zero | What one unit adds |
| --- | ---: | ---: |
| Age | 50.98 years | 18.25 years |
| BMI | 29.05 kg/m² | 7.03 kg/m² |
| Male indicator | Female | Male compared with female |

I calculated both means and sample standard deviations after selecting the complete records. I left HbA1c out of the predictors because it defines the outcome. The intercept therefore describes the log odds for a female participant at the sample means of age and BMI.

### What I can carry over

I can reuse the group’s definition of a positive reading without inheriting its population estimate. I’ve left survey weights, strata and clusters out of this comparison. The intervals depend on the model for these records.

[Data notes](../data/README.md) · [Download](../data/download.py) · [Group study](https://github.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/tree/705279d8cf47c42a861b1ab28ee2943d63a9ad26) · [Design matrix](../src/bayesian_logistic.py)

---

<!-- COMPUTATION    /    FOUR COEFFICIENTS -->

## Why fit the regression before sampling?

> The maximum likelihood fit already gave me a number for each coefficient. What I needed from it for the random walk was the way those estimates varied together.

I used a Bernoulli outcome for each row. The log odds are the intercept plus the contributions of standardised age, standardised BMI and the male indicator. I put independent normal priors on the four coefficients.

| Term | Maximum likelihood | Standard error | Prior mean | Prior SD |
| --- | ---: | ---: | ---: | ---: |
| Intercept | −4.2594 | 0.1604 | −3 | 2 |
| Age | 0.7171 | 0.1124 | 0 | 1 |
| BMI | 0.5796 | 0.0726 | 0 | 1 |
| Male indicator | 0.4468 | 0.1858 | 0 | 1 |

### The part I could calculate once

With X fixed and y observed, I can calculate X.T @ y before the first step. The expression below gives the log posterior for one coefficient vector b, up to a constant. The code evaluates four rows at a time.

```python
score = X.T @ y
logits = X @ b
log_likelihood = b @ score - np.logaddexp(0, logits).sum()
log_prior = -0.5 * np.sum(((b - centre) / scale)**2)
```

Using logaddexp lets me evaluate log(1 + exp(x)) without first forming a potentially very large exponential. The prior term uses the last two columns of the table. Its centre stays fixed when I change the starting points.

### Which way should a step go?

I took a Cholesky factor L of the estimated covariance matrix. Multiplying four independent standard normal numbers by L gives a step with that covariance. I added three times a fresh step to the maximum likelihood estimate to start each chain. I scaled subsequent proposal steps by 1.19.

The proposal is symmetric. A move and its reverse have the same proposal density, so that part cancels in the acceptance ratio. After 2,000 warm-up steps I kept 10,000 draws per chain, including repeats when a proposal failed. Acceptance ranged from 28.88% to 30.38%.

[Maximum likelihood](../results/tables/mle.csv) · [Proposal](../src/bayesian_logistic.py) · [Acceptance step](../src/metropolis_hastings.py) · [Notebook 09](../notebooks/09_bayesian_logistic_regression.ipynb)

---

<!-- VALIDATION    /    MONTE CARLO ERROR -->

## How large a gap would I expect by chance?

> The biggest difference was 0.00431 for the sex coefficient. I needed a sense of how much the two estimates might move if I just changed the random numbers.

I used four PyMC chains, each with 1,000 tuning steps and 2,000 retained draws. Both samplers used the same design matrix, responses and priors. I compared the means on the log odds scale before exponentiating anything.

| Term | MH mean | NUTS mean | Absolute gap | Gap / combined MCSE |
| --- | ---: | ---: | ---: | ---: |
| Intercept | −4.24969 | −4.25233 | 0.00264 | 0.71 |
| Age | 0.70928 | 0.70973 | 0.00045 | 0.18 |
| BMI | 0.57273 | 0.57182 | 0.00091 | 0.57 |
| **Male indicator** | 0.42316 | 0.42747 | 0.00431 | 1.00 |

*I calculated the gaps and ratios before rounding. The last ratio is 0.998. MCSE is the Monte Carlo standard error of a posterior mean.*

### One row worked through

For BMI, the two MCSEs were 0.001321 and 0.000901. With independent sampling runs I add the squared MCSEs and take the square root. That gives 0.001599. Dividing the gap of 0.000912 by 0.001599 gives 0.57.

| Diagnostic for BMI | MH | NUTS |
| --- | ---: | ---: |
| Retained draws | 40,000 | 8,000 |
| Lag-one correlation | 0.863 | 0.069 |
| Bulk effective sample size | 3,016 | 6,464 |
| R-hat | 1.00047 | 1.00095 |

The shorter run gave me more information about the centre of the BMI posterior. Adjacent MH draws were much more alike. I’d need comparable timings to turn this into a claim about speed.

Across all four terms R-hat stayed below 1.003 for both fits. PyMC reported zero divergences. Together with the small differences, those checks support the computation for this model. Both implementations could still share the same error in how I coded the outcome.

[MH diagnostics](../results/tables/mh.csv) · [PyMC diagnostics](../results/tables/nuts.csv) · [Metrics](../src/diagnostics.py) · [Notebook 10](../notebooks/10_validation.ipynb)

---

<!-- INTERPRETATION    /    A PAIR OF PROFILES -->

## What does 1.77 mean in percentage points?

> I can change the BMI comparison from seven units to one with a single coefficient. To get a difference in probabilities, I also need to say where I’m starting.

The posterior median BMI coefficient was 0.57334. Dividing by the sample SD of 7.03136 kg/m² puts it back on the original scale. For a difference of d kg/m², I exponentiated d times that rescaled coefficient for each MH draw.

| BMI difference | Median odds ratio | Central 95% credible interval |
| --- | ---: | ---: |
| 1 kg/m² | 1.085 | 1.063 to 1.107 |
| 5 kg/m² | 1.503 | 1.358 to 1.659 |
| One sample SD | 1.774 | 1.537 to 2.038 |

### Two profiles at the same age

I used the female reference category and held age at its mean of 50.98 years. The first profile has the mean BMI, about 29.05 kg/m². I added one sample SD to get the second, about 36.08 kg/m². Only the intercept contributes to the first log odds. The second adds the BMI coefficient.

```python
from scipy.special import expit
p0 = expit(draws[:, :, 0])
p1 = expit(draws[:, :, 0] + draws[:, :, 2])
np.quantile(100 * (p1 - p0), [0.025, 0.5, 0.975])
```

| Model quantity | Posterior median | Central 95% credible interval |
| --- | ---: | ---: |
| First profile | 1.42% | 1.02% to 1.87% |
| Second profile | 2.47% | 1.86% to 3.19% |
| **Difference in percentage points** | 1.06 | 0.74 to 1.44 |

### Why 2.47 minus 1.42 gives a slightly different answer

I subtracted the two probabilities within each draw, then took the median of those differences. That keeps the same intercept in both calculations. Subtracting the displayed medians loses that pairing.

These are fitted probabilities for two hypothetical profiles. The comparison can’t tell me what would happen to an individual if their BMI changed.

[Regression](../src/bayesian_logistic.py) · [Coefficient quantiles](../results/tables/mh.csv) · [Units](../data/README.md)

---

<!-- SENSITIVITY    /    REPLICATED COUNTS -->

## Would the model have expected 125?

> Before fitting the model, I simulated 1,000 versions of the outcome for the same 4,967 rows. The middle two simulated totals averaged 496.5. The observed total was 125.

I held age, BMI and sex fixed and drew a fresh coefficient vector from the prior for each version. Given that vector, I simulated one binary response per row and added them up. I repeated the calculation using every fortieth retained draw from each of the four MH chains.

| Source of coefficients | 2.5th percentile | Median count | 97.5th percentile |
| --- | ---: | ---: | ---: |
| Prior | 12 | 496.5 | 3,158.7 |
| **Posterior** | 97.0 | 124 | 156 |

*Each total is an integer. Interpolation between the ordered totals gives the fractional quantiles.*

The prior left room for very high counts. After fitting, the observed count sat close to the middle of the simulated totals. That’s a fairly easy check for a model with an intercept fitted to these same outcomes. I could get the total right and still overestimate the count for younger adults.

### What if I narrow the prior?

I kept the intercept prior fixed and changed the standard deviation of all three slope priors together. The table shows posterior median odds ratios. The reference comparison with NUTS uses only the middle row.

| Prior SD | Age per SD | BMI per SD | Male vs female |
| --- | ---: | ---: | ---: |
| 0.5 | 1.978 | 1.747 | 1.466 |
| **1.0** | 2.030 | 1.774 | 1.524 |
| 2.5 | 2.043 | 1.782 | 1.548 |

The sex estimate moved the most on the log odds scale. With the default prior its 95% credible interval on the odds ratio scale ran from 1.071 to 2.171. The spread within that fit was larger than the shifts in the median across these three choices.

### The check I’d add next

I’d save replicated counts for age groups defined before fitting. I’d compare the group totals alongside the overall total, since a surplus in one group can cancel a shortfall in another. Those checks would still use the fitting sample.

[Predictive check](../src/bayesian_logistic.py) · [All three priors](../results/tables/mh.csv) · [Saved run](../notebooks/09_bayesian_logistic_regression.ipynb)

---

<!-- REPRODUCTION    /    INPUTS AND DRAWS -->

## How can I check the answer myself?

> I’d start with the table of coefficients. Checking the odds ratios takes a few seconds. Checking the difference between the two profiles takes the paired draws.

From the repository root, use a fresh Python 3.12 environment. The download step retrieves two files pinned to revision 705279d of our group project. The loader checks both file hashes after normalising line endings and verifies the three counts 5,026, 4,967 and 125.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m data.download
python -m src.bayesian_logistic
```

The last command rewrites mle.csv, mh.csv and nuts.csv under results/tables. It prints the acceptance rates, count quantiles and divergence count. Keep a copy of the original tables for comparison. In mh.csv, select width equal to one before comparing with NUTS.

### Recover the two profiles

The tables contain marginal summaries. To keep the intercept and BMI coefficient from each iteration together, I regenerate the draws. Run this in Python from the same directory after the download.

```python
import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from src.bayesian_logistic import design, fit_mh
X, y = design()
fit = sm.Logit(y, X).fit(disp=False)
draws, rates = fit_mh(X, y, fit, 1)
a, b = draws[:, :, 0], draws[:, :, 2]
change = 100 * (expit(a + b) - expit(a))
print(np.quantile(change, [0.025, 0.5, 0.975]))
```

The result should be close to 0.736, 1.058 and 1.442 percentage points. The seeds are 124 for MH, 832 for PyMC and 91 for the simulated counts. Software versions can affect draws. I’d check the sample, the priors and the Monte Carlo errors before comparing the last decimal place.

[Inputs](../data/README.md) · [Environment](../requirements.txt) · [Model](../src/bayesian_logistic.py) · [Validation](../notebooks/10_validation.ipynb) · [Project log](../PROGRESS.md)
