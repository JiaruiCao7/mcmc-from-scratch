"""Unweighted logistic regression for NHANES participants with complete records."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy.special import expit
import statsmodels.api as sm

from src.diagnostics import metrics
from src.metropolis_hastings import metropolis

ROOT = Path(__file__).resolve().parents[1]
TERMS = ['Intercept', 'Age (1 SD)', 'BMI (1 SD)', 'Male vs female']
FILES = {
    'nhanes_diabetes_2021_2023_verified.csv': 'e867816b31c52b97a461f035e29aefeecb17c0944589eb5477df211041a56616',
    'cohort_membership.csv': '384519a60d6ab010ede1848adc54534d6910499d57a9ee81927bccc552025c69'
}


def design():
    tables = []
    for name, digest in FILES.items():
        path = ROOT / 'data' / name
        if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
            raise ValueError(f'Unexpected file version for {name}. See data/README.md')
        tables.append(pd.read_csv(path))
    frame = tables[0].merge(tables[1], on='participant_id', validate='one_to_one')
    cohort = frame.loc[frame.included == 1]
    cols = ['age_years', 'bmi_kg_m2']
    complete = cohort.dropna(subset=cols+['sex','diabetes_undiagnosed'])
    y = complete.diabetes_undiagnosed.to_numpy()
    if (len(cohort),len(y),y.sum()) != (5026,4967,125):
        raise ValueError('Unexpected study population')
    z = (complete[cols]-complete[cols].mean())/complete[cols].std()
    return np.column_stack([np.ones(len(y)),z,complete.sex == 'male']), y


def fit_mh(X, y, fit, width):
    """Use width as the prior SD for each slope. The MLE covariance sets the proposal shape."""
    rng = np.random.default_rng(124)
    factor = np.linalg.cholesky(fit.cov_params())
    center = np.array([-3.,0.,0.,0.])
    scale = np.array([2.,width,width,width])
    # Precompute the linear term of the log likelihood.
    score = X.T @ y

    def density(beta):
        logits = beta @ X.T
        penalty = .5*np.sum(((beta-center)/scale)**2, axis=1)
        return beta @ score - np.logaddexp(0, logits).sum(axis=1) - penalty

    def propose(generator, current):
        return current + 1.19 * generator.normal(size=current.shape) @ factor.T, 0.

    initial = fit.params + 3*rng.normal(size=(4,4)) @ factor.T
    return metropolis(rng, density, propose, initial)


def nuts(X,y):
    import pymc as pm

    with pm.Model():
        beta = pm.Normal('beta', mu=[-3.,0.,0.,0.], sigma=[2.,1.,1.,1.], shape=4)
        pm.Bernoulli('outcome', logit_p=pm.math.dot(X,beta), observed=y)
        trace = pm.sample(draws=2000, tune=1000, chains=4, cores=1, random_seed=832,
                          progressbar=False, nuts_sampler='pymc')
    print('Divergences', int(trace.sample_stats.diverging.sum()))
    return trace.posterior.beta.values


def summarize(draws, method, width):
    for term, values in zip(TERMS, draws.transpose(2,0,1)):
        lower, median, upper = np.quantile(values,[.025,.5,.975])
        yield dict(method=method, width=width, term=term, mean=values.mean(),
                   median=median, lower=lower, upper=upper, positive=(values>0).mean(),
                   **metrics(values))


def predictive(X, draws):
    """Compare simulated case counts at the observed covariates before and after fitting."""
    rng = np.random.default_rng(91)
    prior = rng.normal([-3,0,0,0],[2,1,1,1],size=(1000,4))
    for name, sample in [('prior',prior), ('posterior',draws[:,::40].reshape(-1,4))]:
        counts = [rng.binomial(1,expit(X @ beta)).sum() for beta in sample]
        print(name, np.quantile(counts,[.025,.5,.975]))


if __name__ == '__main__':
    X, y = design()
    fit = sm.Logit(y,X).fit(disp=False)
    out = ROOT / 'results/tables'
    pd.DataFrame({'term':TERMS,'coefficient':fit.params,'se':fit.bse}).to_csv(out/'mle.csv',index=False)
    rows = []
    for width in [1,.5,2.5]:
        draws, rates = fit_mh(X,y,fit,width)
        print(width, rates, flush=True)
        rows.extend(summarize(draws,'MH',width))
        if width == 1:
            predictive(X,draws)
    pd.DataFrame(rows).to_csv(out/'mh.csv',index=False)
    reference = nuts(X,y)
    pd.DataFrame(summarize(reference,'NUTS',1)).to_csv(out/'nuts.csv',index=False)
