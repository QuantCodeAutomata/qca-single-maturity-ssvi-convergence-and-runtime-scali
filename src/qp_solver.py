"""Quadratic programming solvers for multi-maturity tail slope constraints.

Implements QP problems for enforcing cross-maturity monotonicity of:
- Right-tail power-law exponent alpha (non-increasing in T)
- Left-tail exponent beta_L (non-increasing in T)
"""
import numpy as np
from scipy.optimize import minimize
from typing import Optional


def solve_right_tail_qp(
    hat_s_n: np.ndarray,
    k_n_arr: np.ndarray,
    C_kn_arr: np.ndarray,
    LB_n_arr: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """QP: find slopes at k_n that minimize deviation from Lagrange estimates
    subject to alpha non-increasing across maturities.

    The alpha monotonicity constraint translates to:
        w[j] * s[j] <= w[j+1] * s[j+1]   for j = 0, ..., m-2
    where w[j] = k_n[j] / C_kn[j].

    Parameters
    ----------
    hat_s_n : 1-D array
        Initial Lagrange slope estimates at k_n per maturity.
    k_n_arr, C_kn_arr : 1-D arrays
        Last-strike and last-price per maturity.
    LB_n_arr : 1-D array
        Lower bounds (left chord at k_n) per maturity.
    eps : float
        Small negative cap: s[j] <= -eps to ensure lambda_r > 0.

    Returns
    -------
    np.ndarray
        Solved slopes.
    """
    m = len(hat_s_n)
    hat_s_n = np.asarray(hat_s_n, dtype=float)
    w = k_n_arr / C_kn_arr  # weight vector

    def objective(s: np.ndarray) -> float:
        return float(np.sum((s - hat_s_n) ** 2))

    def gradient(s: np.ndarray) -> np.ndarray:
        return 2 * (s - hat_s_n)

    # Monotonicity: w[j+1]*s[j+1] - w[j]*s[j] >= 0
    constraints = [
        {
            'type': 'ineq',
            'fun': lambda s, j=j: w[j + 1] * s[j + 1] - w[j] * s[j],
        }
        for j in range(m - 1)
    ]

    # Bounds: LB_n[j] <= s[j] <= -eps
    bounds = []
    for j in range(m):
        lb = float(LB_n_arr[j])
        ub = -eps
        if lb > ub:
            lb = ub - 1e-10  # make feasible
        bounds.append((lb, ub))

    x0 = np.clip(hat_s_n, [b[0] for b in bounds], [b[1] for b in bounds])
    result = minimize(
        objective,
        x0,
        jac=gradient,
        method='SLSQP',
        constraints=constraints,
        bounds=bounds,
        options={'ftol': 1e-14, 'maxiter': 2000},
    )
    return result.x


def solve_left_tail_qp(
    hat_s_1: np.ndarray,
    k1_arr: np.ndarray,
    gamma_L_arr: np.ndarray,
    r: float,
    T_arr: np.ndarray,
    UB_1_arr: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """QP: find slopes at k1 that minimize deviation from estimates
    subject to beta_L non-increasing across maturities.

    beta_L + 2 = k1 * (s + exp(-rT)) / gamma_L must be non-increasing in j.

    Parameters
    ----------
    hat_s_1 : 1-D array
        Initial slope estimates at k1 per maturity.
    k1_arr : 1-D array
        First strike per maturity.
    gamma_L_arr : 1-D array
        gamma_L values per maturity.
    r : float
        Risk-free rate (assumed flat).
    T_arr : 1-D array
        Maturities.
    UB_1_arr : 1-D array
        Upper bounds (right chord at k1) per maturity.
    eps : float
        Buffer to ensure delta_L > 0.

    Returns
    -------
    np.ndarray
        Solved slopes.
    """
    m = len(hat_s_1)
    hat_s_1 = np.asarray(hat_s_1, dtype=float)
    rT = r * np.asarray(T_arr, dtype=float)

    def objective(s: np.ndarray) -> float:
        return float(np.sum((s - hat_s_1) ** 2))

    def gradient(s: np.ndarray) -> np.ndarray:
        return 2 * (s - hat_s_1)

    # beta_L non-increasing: a[j]*s[j] + b[j] >= a[j+1]*s[j+1] + b[j+1]
    # where a[j] = k1[j]/gamma_L[j], b[j] = k1[j]*exp(-rT[j])/gamma_L[j]
    a = k1_arr / gamma_L_arr
    b = k1_arr * np.exp(-rT) / gamma_L_arr

    constraints = [
        {
            'type': 'ineq',
            'fun': lambda s, j=j: (a[j] * s[j] + b[j]) - (a[j + 1] * s[j + 1] + b[j + 1]),
        }
        for j in range(m - 1)
    ]

    # Bounds: -exp(-rT[j]) + eps <= s[j] <= UB_1[j]
    bounds = []
    for j in range(m):
        lb = float(-np.exp(-rT[j]) + eps)
        ub = float(UB_1_arr[j])
        if lb > ub:
            ub = lb + 1e-10
        bounds.append((lb, ub))

    x0 = np.clip(hat_s_1, [b_[0] for b_ in bounds], [b_[1] for b_ in bounds])
    result = minimize(
        objective,
        x0,
        jac=gradient,
        method='SLSQP',
        constraints=constraints,
        bounds=bounds,
        options={'ftol': 1e-14, 'maxiter': 2000},
    )
    return result.x
