"""Run from the project root with python -m experiments.study."""
from time import perf_counter
import platform

import numpy as np
import pandas as pd

from src.metropolis_hastings import metropolis, walk
from src.gibbs import gibbs
from src.diagnostics import metrics


def normal(z):
    return -0.5 * np.sum(z*z, axis=1)


def mixture(z):
    x = z[:, 0]
    return np.logaddexp(-.5*(x-5)**2, -.5*(x+5)**2)


def correlated(rho):
    def density(z):
        x, y = z.T
        return -.5 * (x*x + (y-rho*x)**2/(1-rho**2))
    return density


def designs():
    for width in [.01,.1,.5,1,2.5,5,10]:
        yield 'scale', width, 'MH', 1, width, normal
    for rho in [0,.3,.6,.9,.99]:
        for method in ['MH','Gibbs']:
            yield 'correlation', rho, method, 2, 1, correlated(rho)
    for start in ['left','split']:
        yield 'mixture', start, 'MH', 1, 1, mixture
    for dim in [1,2,5,10,20,50]:
        for method, width in [('fixed',1), ('scaled',2.38/np.sqrt(dim))]:
            yield 'dimension', dim, method, dim, width, normal


def study():
    # Run 40 chains together, then calculate diagnostics for each group of four.
    for group, setting, method, dim, width, density in designs():
        rng = np.random.default_rng(731)
        initial = rng.normal(size=(40,dim))
        if group == 'mixture':
            initial += -5
            if setting == 'split':
                initial.reshape(10,4,dim)[:,2:] += 10
        start = perf_counter()
        if method == 'Gibbs':
            samples = gibbs(rng, setting, initial)
            acceptance = np.full(40, np.nan)
        else:
            samples, acceptance = metropolis(rng, density, walk(width), initial)
        seconds = (perf_counter()-start)/10
        for block, values in enumerate(samples[:,:,0].reshape(10,4,-1)):
            yield dict(group=group, setting=setting, method=method, block=block,
                       estimate=values.mean(), right_mass=(values>0).mean(),
                       acceptance=acceptance[4*block:4*block+4].mean(),
                       seconds=seconds, **metrics(values))


if __name__ == '__main__':
    print(platform.platform(), platform.machine())
    results = pd.DataFrame(study())
    results['ess_per_s'] = results.bulk/results.seconds
    results.to_csv('results/tables/runs.csv', index=False)
    summary = results.groupby(['group','setting','method'], sort=False).agg(
        rmse=('estimate', lambda x: np.sqrt(np.mean(x*x))),
        right_mass=('right_mass','mean'), acceptance=('acceptance','mean'),
        rhat=('rhat','median'), bulk=('bulk','median'), tail=('tail','median'),
        mcse=('mcse','median'), lag1=('lag1','median'), ess_per_s=('ess_per_s','median'),
        valid=('rhat','count'))
    summary.to_csv('results/tables/study.csv')
    print(summary.round(3))
