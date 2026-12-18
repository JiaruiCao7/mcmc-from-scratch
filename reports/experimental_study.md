<!-- MCMC FROM SCRATCH    ·    EXPERIMENTS / JiaruiCao7/mcmc-from-scratch / 1bdc463c6bafe3b6b378367b582cfad658404103 -->

<!-- SAMPLER DIAGNOSTICS    /    31 SETTINGS -->

# How did four chains miss half the distribution?

*Jiarui Cao · 18 December 2026 · [Analysis version 1bdc463](https://github.com/JiaruiCao7/mcmc-from-scratch/tree/1bdc463c6bafe3b6b378367b582cfad658404103)*

> The first run gave me an R-hat of 1.0006. I knew exactly how much probability belonged on the right of zero. Half of it. I couldn’t find a single positive draw.

I used an equal mixture of two normal distributions with means −5 and 5 and standard deviations of one. I started four random walks at −5. Then I moved two starting points to 5. In the second run, exactly half of the 40,000 retained draws were positive.

![Four chains start at the left peak, then two at each peak. Each line stays on its starting side.](figures/two_peaks.png)

*The horizontal axis counts retained steps per chain. I plotted every tenth step and counted all draws. Each colour tracks one chain. These two examples come from Notebook 08.*

| Starting points | Draws above zero | R-hat | Bulk ESS |
| --- | ---: | ---: | ---: |
| Four at −5 | 0 / 40,000 | 1.0006 | 4,660 |
| Two at each peak | 20,000 / 40,000 | 1.7330 | 6.1 |

### Which result would I trust?

The second answer looks right until I ask how it got there. Each chain stayed on the side where it started. I had supplied the 50–50 split myself. In the first run the chains agreed because all four explored the same peak.

I wanted to see how often that happened if I started near each peak, how much the step size mattered and whether updating every time would solve the problem. I ran ten groups of four chains for each of 31 settings and compared their estimates with known answers.

### What I check first now

I’d look at where the chains started and which parts of the target each visited, alongside R-hat and effective sample size (ESS). The calculations below start with a case where I can generate independent draws and work up to the two peaks.

[Notebook 08](../notebooks/08_mcmc_diagnostics.ipynb) · [Experiment design](../experiments/study.py) · [All runs](../results/tables/runs.csv) · [Diagnostics](../src/diagnostics.py)

---

<!-- INDEPENDENT DRAWS    /    A KNOWN ANSWER -->

## Why does a percentile become a waiting time?

> I could follow the algebra for the inverse transform. What I wanted to see was why a uniform number should tell me anything about a waiting time.

Take an exponential waiting time with rate two. Its mean is half a time unit. If I draw 0.90, I’m asking for a time that 90% of the distribution falls below. Solving 1 − exp(−2t) = 0.90 gives t = 1.1513.

```text
U is uniform on [0, 1)       T = -log(1 - U) / 2
For t >= 0, P(T <= t) = P(U <= 1 - exp(-2t)) = 1 - exp(-2t)
```

That last equality is what makes it work. For a uniform draw, the probability of landing below a number from zero to one equals that number. The transformation gives every cut-off the right probability. In Python I use log1p to keep precision for small inputs.

| Draws from one sequence | Mean | Variance | Distance from variance 0.25 |
| --- | ---: | ---: | ---: |
| 100 | 0.48340 | 0.25073 | 0.00073 |
| 1,000 | 0.48560 | 0.23426 | 0.01574 |
| 10,000 | 0.49970 | 0.24766 | 0.00234 |
| 100,000 | 0.50081 | 0.24836 | 0.00164 |

### Why did the first 100 look better than the first 1,000?

The variance happened to land close to 0.25 early on. To see what extra draws usually bought me, I switched to an integral with a known answer and repeated the estimate 200 times at each size.

I averaged exp(−U²) to estimate the integral of exp(−x²) from zero to one, about 0.746824. For each sample size I took the square root of the mean squared error (RMSE) across the 200 estimates.

| Independent draws | 100 | 400 | 1,600 | 6,400 | 25,600 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMSE | 0.01986 | 0.00989 | 0.00516 | 0.00251 | 0.00122 |

Multiplying the sample size by four roughly halved the error. The fitted log–log slope was −0.502. I wanted to know how that comparison would change when each new draw depends on the last.

[Waiting times](../results/tables/waiting.csv) · [Inverse transform](../notebooks/01_inverse_transform.ipynb) · [Integration](../notebooks/03_monte_carlo_integration.ipynb) · [Code](../src/monte_carlo.py)

---

<!-- ALGORITHMS    /    TWO KINDS OF REJECTION -->

## Why would I keep a rejected step?

> In one sampler I throw a rejected proposal away. In the other I write the old value down again. Both decisions affect which distribution I end up describing.

### Independent rejection sampling

In Notebook 02 the target is proportional to exp(−x^4). I propose x from a centred normal distribution with standard deviation s. Completing the square gives an acceptance probability bounded by one. Multiplying it by the proposal density leaves a constant times the target.

```text
log acceptance = -(x² - 1/(4s²))²
log proposal   = -x²/(2s²) + constant
sum            = -x⁴ + constant
```

| Proposal SD | Accepted per 100,000 | Estimated second moment |
| --- | ---: | ---: |
| 0.5 | 53,190 | 0.33972 |
| 1.0 | 67,775 | 0.33812 |
| 2.0 | 36,148 | 0.34136 |

*The exact second moment is about 0.33799. Every trial starts afresh, so I collect only the accepted proposals.*

### A random walk remembers where it is

In Metropolis, a rejected move leaves the chain in its current state for another step. Suppose I start at 0, move to 1, reject twice and move back to 0. The four recorded states are 1, 1, 1, 0. Deleting the repeats changes their average from 0.75 to 0.50. How long the chain remains somewhere is part of the sample.

```python
ratio = proposed - logp + correction
move = log_u < np.minimum(0, ratio)
state[move] = candidate[move]
logp[move] = proposed[move]
```

The code saves the whole state after that decision, including the rows that stayed put. A test forces every proposal to fail. The returned chains must still have the requested length, with every entry equal to the starting value.

Constants in the target density cancel in the log ratio. If the move is equally likely in reverse, the proposal correction cancels too. I checked the less convenient case next.

[Rejection notebook](../notebooks/02_rejection_sampling.ipynb) · [Sampling code](../src/sampling.py) · [Metropolis loop](../src/metropolis_hastings.py) · [Tests](../tests/test_chains.py)

---

<!-- TRANSITIONS    /    THE REVERSE MOVE -->

## Would the chain come back the same way?

> Moving from 1 to 2 doubles the value. Returning from 2 to 1 halves it. The two changes look symmetric on a log scale. The densities on the original scale differ.

For a positive state x, Notebook 06 proposes y = x exp(z), with z standard normal. The log increments z and −z have the same normal density. Changing variables introduces a factor 1/y going forward and 1/x going back.

```text
log q(x given y) - log q(y given x) = log(y/x) = z
log acceptance ratio = log target(y) - log target(x) + z
```

For an exponential target of rate one, moving from 1 to 2 gives a ratio of 2/e, about 0.736. Leaving out the proposal correction would give 1/e. In the recorded run the sample mean was 0.9995 and the median was 0.6968. The two targets are 1 and log(2), about 0.6931.

### Where does a Markov chain spend its time?

The finite chain in Notebook 04 makes the long-run question easier to check. Each row is the current state. The columns give the probabilities of the next one.

| Current state | Next 0 | Next 1 | Next 2 | Stationary share of current state |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.70 | 0.20 | 0.10 | 45.65% |
| 1 | 0.30 | 0.40 | 0.30 | 28.26% |
| 2 | 0.20 | 0.30 | 0.50 | 26.09% |

Solving πP = π with entries summing to one gives the last column. Starting at 0, I spent 45.80% of 50,000 recorded steps there. The 70% in the first cell only tells me how often I stay for one more step. I also need the chance of coming back.

### Two useful counterexamples

An alternating chain visits each state half the time, yet the state on step 100 is fixed by the start. With an identity transition matrix, the chain stays at its starting state forever. These are small enough to see by hand. With two distant peaks I need to look at the individual paths.

[Finite chain](../notebooks/04_markov_chains.ipynb) · [Asymmetric proposal](../notebooks/06_metropolis_hastings.ipynb) · [Transition code](../src/markov_chain.py) · [MH code](../src/metropolis_hastings.py)

---

<!-- PROPOSAL SCALE    /    STANDARD NORMAL -->

## What did a 99.69% acceptance rate buy me?

> About five effective draws in the middle of the distribution, out of 40,000 retained states. The walk accepted nearly every step because I’d made each step so small.

I held the target at a standard normal and changed only the standard deviation of the normal proposal. Each row represents ten runs of four chains. I discarded 2,000 steps and retained 10,000 per chain. The proposal scale stayed fixed.

![Acceptance falls as proposal scale increases. Bulk effective sample size peaks at 2.5 in this grid.](figures/acceptance_ess.png)

*Both horizontal axes show proposal standard deviation. Orange marks 0.01, green marks 2.5. The left panel averages acceptance over runs. The right shows median bulk ESS.*

| Scale | Accepted | Lag 1 | R-hat | Bulk ESS | Mean RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.01 | 99.69% | 0.9995 | 2.1499 | 5.2 | 0.4827 |
| 0.10 | 96.75% | 0.9954 | 1.0331 | 107 | 0.0940 |
| 0.50 | 84.33% | 0.9143 | 1.0020 | 1,748 | 0.0242 |
| 1.00 | 70.44% | 0.7754 | 1.0006 | 4,678 | 0.0136 |
| **2.50** | 42.97% | 0.6288 | 1.0004 | 8,981 | 0.0126 |
| 5.00 | 24.16% | 0.7205 | 1.0008 | 6,135 | 0.0193 |
| 10.00 | 12.60% | 0.8381 | 1.0021 | 3,427 | 0.0128 |

*Lag 1 is the within-chain correlation estimate for adjacent values. Diagnostics are medians. RMSE compares the ten estimated means with zero.*

### What happens at the other end?

At scale 10 most proposals land too far out and the chain often repeats a value. Its RMSE in these ten runs happened to come close to the result at 2.5, even though its bulk ESS was much smaller. I’d keep the distinction between an error observed over ten runs and a diagnostic estimated from the chains.

I’d use 2.5 as a useful comparison on this one-dimensional target. The next two experiments change the shape and the number of dimensions.

[Scale settings](../experiments/study.py) · [Ten-run summary](../results/tables/study.csv) · [Individual runs](../results/tables/runs.csv) · [Traces](../notebooks/05_metropolis.ipynb)

---

<!-- GIBBS SAMPLING    /    CORRELATED PAIRS -->

## Can a chain move every time and still be slow?

> With correlation 0.99 I can draw exactly from each conditional distribution. Even so, two consecutive values of the first coordinate have a correlation of about 0.98.

I used a bivariate normal target with unit marginal variances and correlation r. A Gibbs sweep draws X given the latest Y, then Y given the new X. Each conditional has standard deviation √(1 − r²). It shrinks as the two coordinates become more alike.

```text
X[t+1] = r * Y[t]   + noise_x
Y[t+1] = r * X[t+1] + noise_y
X[t+2] = r² * X[t+1] + r * noise_y + fresh noise_x
```

The independent noise terms leave a coefficient of r² on the earlier X. At stationarity that’s the lag-one correlation for X, measured once per complete sweep.

| Target r | Expected lag 1 | Gibbs lag 1 | Gibbs ESS | MH ESS | Gibbs RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0000 | −0.0038 | 40,062 | 3,983 | 0.0055 |
| 0.30 | 0.0900 | 0.0881 | 33,469 | 3,553 | 0.0057 |
| 0.60 | 0.3600 | 0.3580 | 18,842 | 2,679 | 0.0074 |
| 0.90 | 0.8100 | 0.8093 | 4,154 | 1,384 | 0.0158 |
| **0.99** | 0.9801 | 0.9799 | 398 | 427 | 0.0511 |

*Median diagnostics of the first coordinate across ten runs. MH uses a joint normal random walk with proposal SD one per coordinate. At zero correlation, the estimated ESS is slightly above the nominal count.*

### A check I can do without running the code

At r = 0.99 the correlations at successive lags decay like powers of 0.9801. For the sample mean, the long-run approximation to the effective draw count is 40,000 × (1 − 0.9801) / (1 + 0.9801), about 402. The measured bulk ESS of 398 uses ranks, so the two calculations needn’t agree exactly.

I’d be careful comparing methods by sweeps alone. Gibbs draws both coordinates conditionally. MH proposes the pair together. The amount of work and the geometry each method sees can differ even when the retained arrays have the same shape.

[Gibbs update](../src/gibbs.py) · [Conditional example](../notebooks/07_gibbs_sampling.ipynb) · [Diagnostic code](../src/diagnostics.py) · [Results](../results/tables/study.csv)

---

<!-- DIMENSION    /    A CONSTANT CHAIN -->

## What changes in 50 dimensions?

> In one run a chain’s first coordinate never varied. I kept its estimate in the error calculation and left the unavailable diagnostics blank.

I used independent standard normals in d dimensions. A proposal with standard deviation one in every direction has expected squared length d. The typical jump gets longer even though the code still says one. Scaling each direction by 2.38 / √d keeps the expected squared length at 2.38².

| Dimensions | Scaled SD | Fixed acceptance | Scaled acceptance | Fixed RMSE | Scaled RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.380 | 70.44% | 44.58% | 0.0136 | 0.0125 |
| 2 | 1.683 | 55.21% | 35.57% | 0.0145 | 0.0164 |
| 5 | 1.064 | 31.60% | 28.81% | 0.0158 | 0.0219 |
| 10 | 0.753 | 14.49% | 26.09% | 0.0243 | 0.0285 |
| 20 | 0.532 | 3.75% | 24.80% | 0.0701 | 0.0256 |
| **50** | 0.337 | 0.10% | 23.96% | 0.3180 | 0.0695 |

*Fixed SD is one. Acceptance rates average all retained proposals. RMSE is for the first coordinate’s mean across ten runs, including the run with a constant chain.*

### Which numbers depend on excluding a run?

At 50 dimensions the fixed proposal accepted about one move per thousand steps. Block 0 had at least one constant first coordinate. The diagnostics function returns missing values for that group. The median R-hat of 1.591 and bulk ESS of 7 therefore describe nine runs. I’d read the valid count before comparing those values with another row.

All ten scaled runs had calculable diagnostics. Their median bulk ESS rose to 285. The median R-hat was still 1.018, and the draws were strongly correlated. Reducing the scale helped here, with plenty of room left to improve the estimate.

### How far would I take that rule?

For two, five and ten dimensions, the scaled proposal had a larger observed RMSE over these ten repeats. The targets also have identical marginal scales. A regression with predictors on very different scales would give me a reason to think about the proposal covariance as well as its overall size.

[Dimension grid](../experiments/study.py) · [Block-level evidence](../results/tables/runs.csv) · [Valid counts](../results/tables/study.csv) · [Diagnostic rules](../src/diagnostics.py)

---

<!-- TWO PEAKS    /    STARTING POINTS -->

## What if I start near the peaks instead?

> In one group of four chains I found a single positive draw out of 40,000. Counting that as a visit to the right peak would be generous.

The opening example starts exactly at the peaks. In the repeated study I add an independent standard normal offset to each start. I keep the proposal SD at one and compare ten groups starting near −5 with ten groups split between the peaks.

| Starts | Mean share above 0 | Median R-hat | Bulk ESS | Mean RMSE |
| --- | ---: | ---: | ---: | ---: |
| All near −5 | 3.01% | 1.0008 | 4,616 | 4.738 |
| Split between peaks | 48.66% | 1.7331 | 6.1 | 1.017 |

*The true mean is zero and the true share above zero is 50%. The share is a mean over repeats. The diagnostic columns are medians. The last column measures error in the estimated mean.*

### Look at the counts before averaging

| Block | All left, above zero | Split starts, above zero |
| --- | ---: | ---: |
| 0 | 0 | 20,000 |
| 1 | 7,639 | 27,639 |
| 2 | 1 | 20,001 |
| 6 | 0 | 10,000 |
| 8 | 0 | 17,004 |

*Selected rows out of ten. Each entry counts positive states in four chains combined. A run of positive states can follow a single crossing.*

Six of the ten left-start groups had no positive draw. In block 2, a proportion of 0.000025 means one positive state. I can’t tell from the sign whether it got anywhere near 5. With split starts, an average close to half hides blocks as different as 1 and 6.

### What were the diagnostics measuring?

Rank-normalised R-hat compares variation across and within split chains. If all the chains stay on the left, none supplies evidence of the right peak. The estimated Monte Carlo error can also look tiny while the estimate of the mean sits near −5.

I’d try dispersed starts and check occupancy by chain and transitions between regions. For this example I know the missing mass. For a new posterior, I’d have to think about which regions all my starting points might miss.

[Mixture density](../experiments/study.py) · [Occupancy by block](../results/tables/runs.csv) · [Exact-start example](../notebooks/08_mcmc_diagnostics.ipynb) · [R-hat reference](https://doi.org/10.1214/20-BA1221)

---

<!-- REPRODUCTION    /    A RUN AND A SETTING -->

## How would I check a reported number?

> I’d start with one row of runs.csv. It represents four chains. One row of study.csv combines ten of those rows.

There are seven scale settings, ten correlation and sampler combinations, two starting designs and twelve dimension and scale combinations. That’s 31 settings, 310 groups and 1,240 chains. At 10,000 retained steps per chain, the first-coordinate summaries cover 12.4 million states.

### Rebuild the tables

Use Python 3.12 and a fresh checkout. The third command overwrites the two experiment tables. It starts a new generator at seed 731 for each setting and samples 40 chains together. Settings can share random numbers. Timings are specific to the machine.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.study
```

### Check the hardest case without rerunning the study

```python
import numpy as np
import pandas as pd
r = pd.read_csv("results/tables/runs.csv")
left = r[(r.group == "mixture") & (r.setting == "left")]
print(len(left), (left.right_mass == 0).sum())
print(left.right_mass.mean(), left.rhat.median())
print(np.sqrt(np.mean(left.estimate ** 2)))
```

I get ten groups, six with no positive draws, a mean right-hand share of 0.030125 and a median R-hat of 1.00084. The final line gives 4.738. It works because the target mean is zero.

### Which notebooks should I open?

For the waiting-time and integration examples see 01 and 03. The asymmetric proposal is in 06. Run 08 to see the two exact starts, with seed 20261212 and a shared generator across its two panels. The experiment table uses different starts and a different seed.

For a target whose exact mean I don’t know, I fitted the same logistic model with two samplers. The companion NHANES report follows that comparison from the cohort to the uncertainty in each posterior mean.

[Study script](../experiments/study.py) · [Table definitions](../PROGRESS.md) · [Sampling tests](../tests/test_sampling.py) · [Chain tests](../tests/test_chains.py) · [NHANES model](../src/bayesian_logistic.py)
