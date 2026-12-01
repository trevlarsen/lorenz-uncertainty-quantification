
"""Numerical routines and shared figure styling for the Lorenz project.

The notebook contains the experiment and its plotting walkthrough. 
Reusable ODE/inference algorithms and print quality figure settings live here.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp


SIGMA = 10.0
BETA = 8.0 / 3.0
INITIAL_STATE = np.array([-8.0, 8.0, 27.0])


def lorenz(t, state, rho):
    """Return the Lorenz vector field for a specified rho.

    Parameters
    ----------
    t : float
        Current time.
    state : array_like, shape (3,)
        Current state (x, y, z).
    rho : float
        Lorenz parameter.

    Returns
    -------
    list
        Time derivatives (dx/dt, dy/dt, dz/dt).
    """
    x, y, z = state
    return [SIGMA * (y - x), x * (rho - z) - y, x * y - BETA * z]


def simulate(rho, times):
    """Solve the Lorenz equations from the fixed initial condition.

    Parameters
    ----------
    rho : float
        Lorenz parameter.
    times : ndarray, shape (N,)
        Times at which to evaluate the solution.

    Returns
    -------
    ndarray, shape (N, 3)
        Simulated trajectory (x, y, z) at each time.
    """
    solution = solve_ivp(
        lambda t, state: lorenz(t, state, rho),
        (times[0], times[-1]), INITIAL_STATE, t_eval=times,
        rtol=1e-9, atol=1e-11,
    )
    return solution.y.T


def simulate_many(rhos, times, substeps=2):
    """Integrate the Lorenz system for multiple rho values using vectorized RK4.

    Parameters
    ----------
    rhos : array_like, shape (M,)
        Parameter values to simulate.
    times : ndarray, shape (N,)
        Times at which to record the trajectories.
    substeps : int
        RK4 steps between consecutive recorded times.

    Returns
    -------
    ndarray, shape (M, N, 3)
        Simulated trajectory for each parameter value.
    """
    rhos = np.asarray(rhos, dtype=float)
    states = np.tile(INITIAL_STATE, (len(rhos), 1))
    trajectories = np.empty((len(rhos), len(times), 3))
    trajectories[:, 0] = states

    def rhs(states):
        x, y, z = states.T
        return np.column_stack((SIGMA * (y - x), x * (rhos - z) - y, x * y - BETA * z))

    for i in range(len(times) - 1):
        h = (times[i + 1] - times[i]) / substeps
        for _ in range(substeps):
            k1 = rhs(states)
            k2 = rhs(states + h * k1 / 2)
            k3 = rhs(states + h * k2 / 2)
            k4 = rhs(states + h * k3)
            states = states + h * (k1 + 2*k2 + 2*k3 + k4) / 6
        trajectories[:, i + 1] = states
    return trajectories


def simulate_with_sensitivity(times, rho):
    """Integrate the Lorenz system and its sensitivity equations with respect to rho.

    Parameters
    ----------
    times : ndarray, shape (N,)
        Times at which to evaluate the solution.
    rho : float
        Lorenz parameter at which sensitivities are evaluated.

    Returns
    -------
    trajectory : ndarray, shape (N, 3)
        Simulated Lorenz states.
    sensitivity : ndarray, shape (N, 3)
        Derivatives of the states with respect to rho.
    """
    def rhs(t, values):
        x, y, z, sx, sy, sz = values
        dx, dy, dz = lorenz(t, (x, y, z), rho)
        dsx = SIGMA * (sy - sx)
        dsy = (rho - z) * sx - sy - x * sz + x
        dsz = y * sx + x * sy - BETA * sz
        return [dx, dy, dz, dsx, dsy, dsz]

    initial = np.r_[INITIAL_STATE, np.zeros(3)]
    solution = solve_ivp(rhs, (times[0], times[-1]), initial, t_eval=times, rtol=1e-10, atol=1e-12)
    return solution.y[:3].T, solution.y[3:].T


def posterior_from_grid(grid, log_probability):
    """Normalize the log-posterior and compute its PDF, CDF, and summary statistics.

    Parameters
    ----------
    grid : ndarray, shape (M,)
        Candidate values of rho.
    log_probability : ndarray, shape (M,)
        Unnormalized log-posterior at each grid point.

    Returns
    -------
    dict
        grid : Candidate parameter values.
        pdf : Normalized posterior density.
        cdf : Cumulative posterior probabilities.
        mean : Posterior mean.
        sd : Posterior standard deviation.
        interval : Bounds of the 95% credible interval.
    """
    weights = np.exp(log_probability - np.max(log_probability))
    pdf = weights / np.trapezoid(weights, grid)
    mean = np.trapezoid(grid * pdf, grid)
    sd = np.sqrt(np.trapezoid((grid - mean)**2 * pdf, grid))
    cdf = np.r_[0.0, cumulative_trapezoid(pdf, grid)]
    cdf /= cdf[-1]
    interval = np.interp([0.025, 0.975], cdf, grid)
    return dict(grid=grid, pdf=pdf, cdf=cdf, mean=mean, sd=sd, interval=interval)


def log_posterior(grid, models, observations, noise_sd, prior_mean, prior_sd):
    """Evaluate the Gaussian log-likelihood plus log-prior.

    Parameters
    ----------
    grid : ndarray, shape (M,)
        Candidate values of rho.
    models : ndarray, shape (M, N, 3)
        Predicted trajectories for each candidate parameter.
    observations : ndarray, shape (N, 3)
        Noisy observations of the Lorenz system.
    noise_sd : float
        Observation noise standard deviation.
    prior_mean : float
        Mean of the Gaussian prior.
    prior_sd : float
        Standard deviation of the Gaussian prior.

    Returns
    -------
    ndarray, shape (M,)
        Unnormalized log-posterior at each grid point.
    """
    residuals = observations - models
    return (-np.sum(residuals**2, axis=(1, 2)) / (2 * noise_sd**2) - (grid - prior_mean)**2 / (2 * prior_sd**2))


def infer_posteriors(times, observations, windows, noise_sd=1.0, prior_mean=25.0, prior_sd=4.0):
    """Compute Bayesian posteriors and FIM uncertainty estimates.

    Parameters
    ----------
    times : ndarray, shape (N,)
        Observation times.
    observations : ndarray, shape (N, 3)
        Noisy Lorenz observations.
    windows : array_like
        Observation window lengths to analyze.
    noise_sd : float
        Observation noise standard deviation.
    prior_mean : float
        Mean of the Gaussian prior.
    prior_sd : float
        Standard deviation of the Gaussian prior.

    Returns
    -------
    dict
        Dictionary indexed by observation window length. Each value
        is a posterior dictionary containing:
        grid, pdf, cdf, mean, sd, interval, mode,
        fim_reference, fim, and fim_sd.
    """

    # Coarse grid to locate the posterior
    broad_grid = np.linspace(20, 36, 321)
    broad_models = simulate_many(broad_grid, times)
    results = {}

    for T in windows:
        n = np.searchsorted(times, T + 1e-10, side='right')

        # Evaluate the posterior on the coarse grid
        logp = log_posterior(broad_grid, broad_models[:, :n], observations[:n], noise_sd, prior_mean, prior_sd)
        
        # Center a finer grid around the posterior peak
        center = broad_grid[np.argmax(logp)]
        support = np.flatnonzero(logp > logp.max() - 20)

        halfwidth = max(0.20, 1.15 * max(center - broad_grid[support[0] - 1], broad_grid[support[-1] + 1] - center))
        grid = np.linspace(center - halfwidth, center + halfwidth, 501)

        # Evaluate and normalize the refined posterior
        models = simulate_many(grid, times)
        logp = log_posterior(grid, models[:, :n], observations[:n], noise_sd, prior_mean, prior_sd)

        posterior = posterior_from_grid(grid, logp)
        posterior['mode'] = float(grid[np.argmax(logp)])
        posterior['fim_reference'] = posterior['mean']

        # Compute the FIM at the posterior mean and approximate the posterior SD
        _, sensitivity = simulate_with_sensitivity(times[:n], posterior['fim_reference'])
        fim = np.sum(sensitivity**2) / noise_sd**2

        posterior['fim'] = float(fim)
        posterior['fim_sd'] = float(1 / np.sqrt(fim + 1 / prior_sd**2))

        results[T] = posterior

    return results


def draw_posterior(posterior, count, rng):
    """Sample rho values by inverting the numerical posterior CDF.

    Parameters
    ----------
    posterior : dict
        Posterior dictionary containing 'grid' and 'cdf'.
    count : int
        Number of samples to draw.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    ndarray, shape (count,)
        Samples of rho from the numerical posterior.
    """
    return np.interp(rng.random(count), posterior['cdf'], posterior['grid'])


# Consistent colors for the notebook figures and the research poster
BLUE = '#28618B'
ORANGE = '#C57930'
DARK = '#252D37'
GRAY = '#777F8A'

# The notebook uses 120 dpi for a responsive inline display, while exported PNGs use 600 dpi
POSTER_EXPORT_DPI = 600


def configure_poster_plots():
    """Apply the common figure typography and display style.

    Prefer Times New Roman if installed.
    The individual plot cells still control each figure's data and layout.

    Returns
    -------
    None
        Updates Matplotlib's global plotting settings.
    """
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Tinos', 'Liberation Serif', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 13.5,
        'axes.titlesize': 19,
        'axes.titleweight': 'bold',
        'axes.labelsize': 16,
        'xtick.labelsize': 13.5,
        'ytick.labelsize': 13.5,
        'legend.fontsize': 13.5,
        'figure.dpi': 120,
        'lines.linewidth': 2.25,
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'svg.fonttype': 'path',
    })


def save_poster_figure(stem, folder='figures', dpi=POSTER_EXPORT_DPI):
    """Save the current Matplotlib figure as a print quality PNG.

    Parameters
    ----------
    stem : str
        Output filename without the extension.
    folder : str or Path
        Directory in which to save the figure.
    dpi : int
        Resolution of the saved PNG.

    Returns
    -------
    None
        Saves the figure to folder/{stem}.png.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    kwargs = {'bbox_inches': 'tight', 'pad_inches': 0.12}
    kwargs['dpi'] = dpi
    plt.savefig(folder / f'{stem}.png', **kwargs)
