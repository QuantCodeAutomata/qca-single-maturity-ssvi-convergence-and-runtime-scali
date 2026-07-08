"""SSVI Power-Law call price generation.

Implements the Gatheral SVI parameterization with Power-Law phi function,
used as the ground-truth benchmark for synthetic experiments.
"""
import numpy as np
from scipy.stats import norm


def ssvi_call(
    K: np.ndarray,
    T: float,
    eta: float = 2.0,
    gamma: float = 0.2,
    rho: float = 0.5,
    r: float = 0.03,
    q: float = 0.01,
    S0: float = 1.0,
) -> np.ndarray:
    """Compute SSVI Power-Law call prices via Black-Scholes with SSVI implied vol.

    Parameters
    ----------
    K : array-like
        Absolute strike prices.
    T : float
        Maturity in years.
    eta, gamma, rho : float
        SSVI Power-Law parameters (phi = eta / theta^gamma, rho is correlation).
    r, q : float
        Risk-free rate and dividend yield (continuous).
    S0 : float
        Spot price.

    Returns
    -------
    np.ndarray
        Call prices (same shape as K).
    """
    K = np.asarray(K, dtype=np.float64)
    F = S0 * np.exp((r - q) * T)
    x = np.log(K / F)  # log-forward moneyness
    theta = 0.4 * T
    phi = eta / (theta ** gamma)
    # SSVI total variance
    w = (theta / 2) * (
        1 + rho * phi * x + np.sqrt((phi * x + rho) ** 2 + (1 - rho ** 2))
    )
    w = np.maximum(w, 1e-12)
    d1 = (-x + w / 2) / np.sqrt(w)
    d2 = d1 - np.sqrt(w)
    C = np.exp(-q * T) * S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return C
