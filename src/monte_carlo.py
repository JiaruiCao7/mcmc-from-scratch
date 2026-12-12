import numpy as np


def estimate(values):
    """Mean and standard error for independent finite-variance observations."""
    return np.mean(values), np.std(values, ddof=1) / np.sqrt(len(values))


def integral_errors(rng, sizes, repeats=200):
    """Yield the sample size and RMSE for repeated estimates of the integral of exp(-x²) on [0, 1]."""
    from math import erf, sqrt, pi

    truth = sqrt(pi) * erf(1) / 2
    for size in sizes:
        draws = rng.random((repeats, size))
        estimates = np.exp(-draws**2).mean(axis=1)
        yield size, np.sqrt(np.mean((estimates - truth)**2))
