import numpy as np
from src.metropolis_hastings import metropolis, walk
from src.gibbs import gibbs
from experiments.study import normal


def test_residence_time():
    initial = np.zeros((2,1))
    chain, rates = metropolis(np.random.default_rng(8), normal,
                              lambda rng, x: (x+100, 0), initial, 20, 5)
    assert chain.shape == (2,20,1)
    assert not chain.any() and not rates.any()


def test_normal_moments():
    chain, _ = metropolis(np.random.default_rng(8), normal, walk(2), np.zeros((4,1)))
    assert abs(chain.mean()) < .05
    assert abs(chain.var()-1) < .06


def test_gibbs_covariance():
    chain = gibbs(np.random.default_rng(5), .7, np.zeros((4,2)))
    np.testing.assert_allclose(np.cov(chain.reshape(-1,2).T), [[1,.7],[.7,1]], atol=.05)


def test_hastings_correction():
    def propose(rng, x):
        noise = rng.normal(size=x.shape)
        return x*np.exp(noise), noise[:,0]

    chain, _ = metropolis(np.random.default_rng(4),lambda z:-z[:,0],propose,np.ones((4,1)))
    assert abs(chain.mean()-1) < .05
