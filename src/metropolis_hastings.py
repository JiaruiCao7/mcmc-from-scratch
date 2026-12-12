"""One row per chain. A proposal returns candidates and log q(old|new) - log q(new|old)."""
import numpy as np


def walk(scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Use positive finite proposal scale")

    def propose(rng, current):
        return current + rng.normal(0, scale, current.shape), 0.0

    return propose


def metropolis(rng, log_density, propose, initial, draws=10000, warmup=2000):
    state = np.array(initial, dtype=float, copy=True)
    if state.ndim != 2 or draws < 1 or warmup < 0:
        raise ValueError("Expected chains by parameters, positive draws and nonnegative warmup")
    chains, dimensions = state.shape
    logp = np.asarray(log_density(state), dtype=float).copy()
    if logp.shape != (chains,) or not np.isfinite(logp).all():
        raise ValueError("Provide a finite starting log density for each chain")
    samples = np.empty((draws, chains, dimensions))
    accepted = np.zeros(chains, dtype=int)
    uniforms = np.log1p(-rng.random((draws + warmup, chains)))
    for i, log_u in enumerate(uniforms, -warmup):
        candidate, correction = propose(rng, state)
        proposed = log_density(candidate)
        ratio = proposed - logp + correction
        if ratio.shape != (chains,) or np.isnan(ratio).any():
            raise ValueError("Invalid log acceptance ratio")
        move = log_u < np.minimum(0, ratio)
        state[move] = candidate[move]
        logp[move] = proposed[move]
        if i >= 0:
            samples[i] = state  # Record the current state even when the proposal is rejected.
            accepted += move
    return samples.swapaxes(0, 1), accepted / draws
