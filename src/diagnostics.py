import arviz as az
import numpy as np


def metrics(x):
    """Summarise one scalar across chains. Each row is a chain, each column a draw."""
    if np.any(np.ptp(x, axis=1) == 0):
        return dict(rhat=np.nan, bulk=np.nan, tail=np.nan, mcse=np.nan, lag1=np.nan)
    centered = x - x.mean(axis=1, keepdims=True)
    return dict(rhat=float(az.rhat(x, method="rank")),
                bulk=float(az.ess(x, method="bulk")),
                tail=float(az.ess(x, method="tail", prob=[.05, .95])),
                mcse=float(az.mcse(x, method="mean")),
                lag1=np.mean(centered[:,1:]*centered[:,:-1])/np.mean(centered**2))
