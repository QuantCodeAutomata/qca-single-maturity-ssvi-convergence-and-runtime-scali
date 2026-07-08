"""Data generation utilities for SSVI synthetic experiments.

Downloads / generates synthetic SSVI call prices used as input to
the piecewise construction experiments.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.ssvi import ssvi_call


def generate_ssvi_data(
    n: int,
    T: float,
    k_min: float = 0.5,
    k_max: float = 1.5,
    eta: float = 2.0,
    gamma: float = 0.2,
    rho: float = 0.5,
    r: float = 0.03,
    q: float = 0.01,
    S0: float = 1.0,
):
    """Generate n uniformly-spaced SSVI call prices.

    Parameters
    ----------
    n : int
        Number of input strikes.
    T : float
        Maturity in years.
    k_min, k_max : float
        Strike range (normalized k = K/S0).
    eta, gamma, rho : float
        SSVI parameters.
    r, q, S0 : float
        Rate, dividend, spot.

    Returns
    -------
    tuple (k, C, C0, dC0)
        Normalized strikes, call prices, and boundary values.
    """
    k = np.linspace(k_min, k_max, n)
    C = ssvi_call(k * S0, T, eta=eta, gamma=gamma, rho=rho, r=r, q=q, S0=S0) / S0
    C0 = np.exp(-q * T)
    dC0 = -np.exp(-r * T)
    return k, C, C0, dC0


if __name__ == '__main__':
    k, C, C0, dC0 = generate_ssvi_data(n=100, T=1.0)
    print(f'Generated {len(k)} strikes, C[0]={C[0]:.6f}, C[-1]={C[-1]:.6f}')
    print(f'Boundary: C(0)={C0:.6f}, C\'(0)={dC0:.6f}')
