import numpy as np


def stationary(matrix):
    """Solve the balance equations for a chain with a unique stationary law."""
    system = matrix.T - np.eye(len(matrix))
    system[-1] = 1
    rhs = np.zeros(len(matrix))
    rhs[-1] = 1
    return np.linalg.solve(system, rhs)


def simulate(rng, matrix, start, steps):
    cdf = np.cumsum(matrix, axis=1)
    if np.any(matrix < 0) or not np.allclose(cdf[:, -1], 1):
        raise ValueError("Each row must be a probability vector")
    cdf[:, -1] = 1
    path = np.empty(steps, dtype=int)
    state = start
    for i, u in enumerate(rng.random(steps)):
        state = np.searchsorted(cdf[state], u, side="right")
        path[i] = state
    return path
