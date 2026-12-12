# MCMC from Scratch

How much information do 10,000 draws contain? Start with independent samples, then examine what changes when the next draw depends on the current state.

[Study log](PROGRESS.md) · [Start with inverse sampling](notebooks/01_inverse_transform.ipynb)

Use Python 3.12. Run these commands in the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyterlab
```

Open the numbered notebooks in order. Each resets its own random seed.

![Empirical exponential densities against the exact curve](results/figures/waiting.png)
