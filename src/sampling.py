import numpy as np


def exponential(u, rate):
    """Transform uniform draws on [0, 1) into exponential waiting times."""
    u = np.asarray(u)
    if not np.isfinite(rate) or rate <= 0 or not np.all((u >= 0) & (u < 1)):
        raise ValueError("Use a positive finite rate and 0 <= u < 1")
    return -np.log1p(-u) / rate


def cauchy(u):
    u = np.asarray(u)
    if not np.all((u > 0) & (u < 1)):
        raise ValueError("Cauchy quantiles require 0 < u < 1")
    return np.tan(np.pi * (u - 0.5))


def quartic(rng, proposals, scale=1.0):
    """Accept a subset of N(0, scale²) proposals with density proportional to exp(-x⁴)."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive and finite")
    x = rng.normal(0, scale, proposals)
    # Completing the square bounds -x^4 + x²/(2 scale²) by 1/(16 scale⁴).
    log_acceptance = -(x**2 - 1 / (4 * scale**2))**2
    return x[np.log1p(-rng.random(proposals)) < log_acceptance]
