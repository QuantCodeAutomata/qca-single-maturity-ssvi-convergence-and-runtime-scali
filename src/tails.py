"""Left and right tail constructions for the risk-neutral density.

Implements:
- Left tail: power-law call price C(k) = exp(-qT) - exp(-rT)*k + gamma_L*(k/k1)^(beta_L+2)
- Right tail PL2: two-anchor power-law C(K) = C_kn*(kn/K)^(alpha-2), alpha > 2
- Right tail PL3: three-anchor density-continuous power-law, requires D0*Pi > lambda^2
"""
import numpy as np
from typing import Dict, Optional


def left_tail_params(
    k1: float,
    C_k1: float,
    s_k1: float,
    r: float,
    q: float,
    T: float,
) -> Dict:
    """Compute left-tail power-law parameters (Proposition 2).

    Parameters
    ----------
    k1 : float
        Leftmost observed strike.
    C_k1 : float
        Normalized call price at k1.
    s_k1 : float
        Slope at k1.
    r, q, T : float
        Risk-free rate, dividend yield, maturity.

    Returns
    -------
    dict
        valid, gamma_L, beta_L, a_L, k1 (and r, q, T for linear fallback).
    """
    expqT = np.exp(-q * T)
    exprT = np.exp(-r * T)
    gamma_L = C_k1 - expqT + k1 * exprT
    delta_L = s_k1 + exprT  # = C'(k1) + exp(-rT) >= 0 for arbitrage-free

    if delta_L > 1e-15 and gamma_L > 1e-15:
        beta_L = k1 * delta_L / gamma_L - 2
        beta_L = max(beta_L, -1.0 + 1e-10)  # must be > -1 for valid density
        a_L = (beta_L + 1) * delta_L / (k1 ** (beta_L + 1))
        return {
            'valid': True,
            'gamma_L': gamma_L,
            'beta_L': beta_L,
            'a_L': a_L,
            'k1': k1,
            'r': r,
            'q': q,
            'T': T,
        }
    # Fallback: linear call for left tail
    return {'valid': False, 'k1': k1, 'r': r, 'q': q, 'T': T}


def pl2_tail_params(
    kn: float,
    C_kn: float,
    s_kn: float,
    r: float,
    T: float,
) -> Dict:
    """Compute PL2 (two-anchor) right-tail parameters (Proposition 1).

    Parameters
    ----------
    kn : float
        Rightmost observed strike.
    C_kn : float
        Normalized call price at kn.
    s_kn : float
        Slope at kn (must be negative).
    r, T : float
        Risk-free rate and maturity.

    Returns
    -------
    dict
        lambda_r, alpha, kn, C_kn.
    """
    lambda_r = -s_kn * np.exp(r * T)  # in (0, 1]
    alpha = 2.0 + lambda_r * kn * np.exp(-r * T) / C_kn
    return {'lambda_r': lambda_r, 'alpha': alpha, 'kn': kn, 'C_kn': C_kn}


def pl3_tail_params(
    kn: float,
    C_kn: float,
    s_kn: float,
    D0: float,
    r: float,
    T: float,
) -> Optional[Dict]:
    """Compute PL3 (three-anchor, density-continuous) right-tail parameters.

    Parameters
    ----------
    kn : float
        Rightmost observed strike.
    C_kn : float
        Normalized call price at kn.
    s_kn : float
        Slope at kn.
    D0 : float
        Density value at kn from interior (= exp(r*T) * c_last_second_piece).
    r, T : float
        Risk-free rate and maturity.

    Returns
    -------
    dict or None
        PL3 parameters if condition D0*Pi > lambda^2 holds, else None.
    """
    lambda_r = -s_kn * np.exp(r * T)
    Pi = np.exp(r * T) * C_kn

    if D0 <= 0 or D0 * Pi <= lambda_r ** 2:
        return None

    alpha = (2 * D0 * Pi - lambda_r ** 2) / (D0 * Pi - lambda_r ** 2)
    if alpha <= 2.0:
        return None

    mu = (alpha - 1) * lambda_r / D0
    if mu <= 0:
        return None

    a = D0 * mu ** alpha
    return {
        'alpha': alpha,
        'mu': mu,
        'a': a,
        'kn': kn,
        'C_kn': C_kn,
        'lambda_r': lambda_r,
        'D0': D0,
    }
