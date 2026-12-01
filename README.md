# Can We Understand Chaos Without Predicting It?

**Parameter Inference and Predictive Uncertainty in the Lorenz System**  

A chaotic system can have precisely estimated parameters and still be difficult to forecast. This project studies that distinction in the **Lorenz-63 system**. We infer its parameter $\rho$ from synthetic noisy observations using **Bayesian inference**, compare posterior uncertainty with a **local Fisher-information approximation**, and propagate posterior samples to investigate long-term prediction uncertainty.

## Research questions

1. How accurately can we estimate an unknown parameter from noisy observations, and how certain are we of that estimate?
2. Can Fisher information approximate the uncertainty measured by the Bayesian posterior?
3. How much does a longer observation window improve parameter precision?
4. How does the remaining parameter uncertainty affect future predictions?

## Main findings

- With observations through $T=2$, the posterior mean is **$\rho=28.0023$**, close to the generating value of 28, and its standard deviation is **0.00568**.
- The Fisher-information-based approximation, evaluated at the posterior mean, gives a standard deviation of **0.00556** at $T=2$.
- Extending the observation window from $T=0.5$ to $T=2$ reduces posterior standard deviation by approximately **21.3×**.
- Even the remaining small parameter uncertainty produces substantial variation among long-horizon trajectories.

## Reproduce the experiment

**Requirements:** Python 3.10 or later, with dependencies listed in [`requirements.txt`](requirements.txt). No dataset required. The notebook generates its own synthetic observations.

1. Clone or download this repository and open a terminal in its root directory
2. Create and activate a virtual environment (I recommend uv)
3. Install the dependencies and the Jupyter extension in VS Code
4. Run the notebook cells in [`full_walkthrough.ipynb`](full_walkthrough.ipynb) from top to bottom.

The experiments use fixed NumPy random seeds, so the same data and posterior-sampling procedure can be reproduced. Figures are embedded in the notebook by default. Additional, the notebook saves poster quality figures into [`figures/`](figures/). These lines can be commented out if desired.

## Repository contents

```text
full_walkthrough.ipynb       # Explanations, experiment, and results
utils.py                     # ODE solvers, inference, and plot utilities
requirements.txt             # Python dependencies
figures/                     # Saved poster quality PNGs
poster.pdf                   # My prepared research poster
```

[`full_walkthrough.ipynb`](full_walkthrough.ipynb) deliberately leaves experiment settings, high level code interaction, and straightforward figure construction visible as a walkthrough. [`utils.py`](utils.py) contains the reusable numerical methods and shared styling/figure helpers.

## Academic context and reference

This is my BYU CS 580 (Theory of Predictive Modeling) Final Poster Project. The completed poster can be viewed [here](poster.pdf).

Lorenz, E. N. (1963). *Deterministic Nonperiodic Flow*. **Journal of the Atmospheric Sciences, 20**, 130–141.
