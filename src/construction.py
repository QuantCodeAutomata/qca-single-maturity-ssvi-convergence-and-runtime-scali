"""Two-piece and three-piece piecewise call-price construction.

Implements the closed-form two-piece piecewise-constant curvature construction
and the three-piece calendar-floor construction from the paper.
"""
import numpy as np
from typing import Dict, List, Optional


def two_piece_params(
    k_i: float,
    k_ip1: float,
    C_i: float,
    C_ip1: float,
    s_i: float,
    s_ip1: float,
) -> Dict:
    """Compute two-piece piecewise-constant curvature parameters for one interval.

    Parameters
    ----------
    k_i, k_ip1 : float
        Left and right endpoints of the interval.
    C_i, C_ip1 : float
        Call prices at endpoints.
    s_i, s_ip1 : float
        Slopes at endpoints.

    Returns
    -------
    dict
        Keys: type ('affine'|'two_piece'), beta, h, c.
        beta: breakpoint fraction in [0,1]; h: left curvature; c: right curvature.
    """
    Dk = k_ip1 - k_i
    A = s_ip1 - s_i          # slope increment (>= 0 for butterfly-free data)
    DC = C_ip1 - C_i - s_i * Dk  # excess area

    if A < 1e-15:
        # Degenerate: affine interval
        return {'type': 'affine', 'beta': 1.0, 'h': 0.0, 'c': 0.0}

    r_ratio = DC / (A * Dk)
    r_ratio = float(np.clip(r_ratio, 1e-14, 1.0))

    if 0.25 <= r_ratio <= 0.75:
        # Case 1: balanced split, beta = 1/2
        beta = 0.5
        h = (2 * DC - A * (1 - beta) * Dk) / (beta * Dk ** 2)
        c = (A - h * beta * Dk) / ((1 - beta) * Dk)
    elif r_ratio < 0.25:
        # Case 2: left-skewed, h=0
        beta = 1 - 2 * r_ratio
        h = 0.0
        c = A / (2 * r_ratio * Dk)
    elif r_ratio < 1.0:
        # Case 3: right-skewed, c=0
        beta = 2 - 2 * r_ratio
        c = 0.0
        h = (2 * DC - A * (1 - beta) * Dk) / (beta * Dk ** 2)
    else:
        # Case 4: r_ratio = 1, single curvature piece
        beta = 1.0
        h = 2 * A / Dk
        c = 0.0

    # Clip tiny negatives from floating-point arithmetic
    h = max(h, 0.0)
    c = max(c, 0.0)
    return {'type': 'two_piece', 'beta': beta, 'h': h, 'c': c}


def three_piece_params(
    k_l: float,
    k_r: float,
    C_kl: float,
    C_kr: float,
    s_kl: float,
    s_kr: float,
    h1_cal: float,
) -> Optional[Dict]:
    """Three-piece construction to enforce a calendar-floor curvature h1 >= h1_cal.

    Parameters
    ----------
    k_l, k_r : float
        Interval endpoints.
    C_kl, C_kr : float
        Call prices at endpoints.
    s_kl, s_kr : float
        Slopes at endpoints.
    h1_cal : float
        Required minimum first-piece curvature (calendar floor).

    Returns
    -------
    dict or None
        Three-piece parameters, or None if geometry is infeasible.
    """
    Dk = k_r - k_l
    A = s_kr - s_kl
    DC = C_kr - C_kl - s_kl * Dk

    if A <= 1e-15 or h1_cal <= 0.0:
        return None

    rho = DC / (A * Dk)
    rho = float(np.clip(rho, 1e-14, 1.0 - 1e-14))

    beta1 = rho * A / (h1_cal * Dk)
    if (1 - rho) < 1e-15:
        return None
    beta2 = rho ** 2 * A / ((1 - rho) * h1_cal * Dk)

    a1 = beta1 * Dk
    a2 = (1 - beta2) * Dk
    h3 = ((1 - rho) / rho) ** 2 * h1_cal

    # Feasibility check
    if a1 <= 0 or a2 >= Dk or a1 > a2 - 1e-15:
        return None

    return {
        'type': 'three_piece',
        'h1': h1_cal,
        'h_mid': 0.0,
        'h3': h3,
        'a1': a1,
        'a2': a2,
        'k_l': k_l,
        'k_r': k_r,
    }


def build_intervals(
    k_nodes: np.ndarray,
    c_nodes: np.ndarray,
    s_nodes: np.ndarray,
) -> List[Dict]:
    """Build two-piece interval parameters for all intervals (no calendar constraint).

    Parameters
    ----------
    k_nodes, c_nodes, s_nodes : 1-D arrays
        Strikes, call prices, and slopes at observed nodes.

    Returns
    -------
    list of dict
        One dict per interval [k_i, k_{i+1}], i = 0 ... n-2.
    """
    n = len(k_nodes)
    intervals = []
    for i in range(n - 1):
        intervals.append(
            two_piece_params(
                k_nodes[i], k_nodes[i + 1],
                c_nodes[i], c_nodes[i + 1],
                s_nodes[i], s_nodes[i + 1],
            )
        )
    return intervals
