import numpy as np


def gibbs(rng, rho, initial, draws=10000, warmup=2000):
    """Update X given Y, then Y given the new X. Both marginal distributions are standard normal."""
    if not abs(rho) < 1:
        raise ValueError("Need a nonsingular covariance")
    x, y = np.asarray(initial).T
    noise = rng.normal(0, np.sqrt(1-rho**2), (draws+warmup, 2, len(x)))
    samples = np.empty((draws, 2, len(x)))
    for i, (dx, dy) in enumerate(noise, -warmup):
        x = rho*y + dx
        y = rho*x + dy
        if i >= 0:
            samples[i] = x, y
    return samples.transpose(2, 0, 1)
