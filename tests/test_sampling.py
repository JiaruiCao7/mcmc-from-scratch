import numpy as np
import pytest
from src.sampling import exponential, cauchy, quartic
from src.markov_chain import stationary


def test_inverse():
    u = np.array([0., 1e-16, .5, .99])
    np.testing.assert_allclose(-np.expm1(-2 * exponential(u, 2)), u)
    np.testing.assert_allclose(cauchy([.25,.5,.75]), [-1,0,1])


@pytest.mark.parametrize("u,rate", [(1,1), (-1,2), (.5,0), (.5,np.nan)])
def test_invalid_input(u, rate):
    with pytest.raises(ValueError):
        exponential(u, rate)


def test_quartic():
    x = quartic(np.random.default_rng(10), 30000)
    assert abs(np.mean(x**2) - .338) < .015


def test_balance():
    matrix = np.array([[.7,.3],[.2,.8]])
    np.testing.assert_allclose(stationary(matrix), [.4,.6])
