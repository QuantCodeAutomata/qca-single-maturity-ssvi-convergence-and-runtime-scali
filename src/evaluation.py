"""Piecewise call price and density evaluation.

Evaluates the fully constructed call-price curve C(k) and risk-neutral
density f(k) = exp(r*T) * C''(k) at arbitrary query points.
"""
import numpy as np
from typing import Dict, List, Optional


def _eval_call_left_tail(k: float, left_tail: Dict) -> float:
    """Evaluate left-tail call price at k <= k1."""
    expqT = np.exp(-left_tail['q'] * left_tail['T'])
    exprT = np.exp(-left_tail['r'] * left_tail['T'])
    if left_tail['valid']:
        k1 = left_tail['k1']
        gamma_L = left_tail['gamma_L']
        beta_L = left_tail['beta_L']
        return expqT - exprT * k + gamma_L * (k / k1) ** (beta_L + 2)
    # Linear fallback
    return expqT - exprT * k


def _eval_call_right_pl2(k: float, right_tail: Dict) -> float:
    """Evaluate PL2 right-tail call price at k >= kn."""
    kn = right_tail['kn']
    C_kn = right_tail['C_kn']
    alpha = right_tail['alpha']
    return C_kn * (kn / k) ** (alpha - 2)


def _eval_call_right_pl3(k: float, right_tail: Dict) -> float:
    """Evaluate PL3 right-tail call price at k >= kn."""
    kn = right_tail['kn']
    alpha = right_tail['alpha']
    mu = right_tail['mu']
    a = right_tail['a']
    exprT = np.exp(-right_tail.get('r', 0.0) * right_tail.get('T', 1.0))
    return exprT * a * (k - kn + mu) ** (2 - alpha) / ((alpha - 1) * (alpha - 2))


def _eval_interval_call(
    k: float,
    k_l: float,
    C_l: float,
    s_l: float,
    interval: Dict,
) -> float:
    """Evaluate call price at interior query point k in [k_l, k_r]."""
    u = k - k_l
    iv_type = interval.get('type', 'two_piece')

    if iv_type == 'affine':
        return C_l + s_l * u

    if iv_type == 'three_piece':
        a1 = interval['a1']
        a2 = interval['a2']
        h1 = interval['h1']
        h3 = interval['h3']
        if u <= a1:
            g = 0.5 * h1 * u ** 2
        elif u <= a2:
            g = 0.5 * h1 * a1 ** 2 + h1 * a1 * (u - a1)
        else:
            g = (
                0.5 * h1 * a1 ** 2
                + h1 * a1 * (a2 - a1)
                + h1 * a1 * (u - a2)
                + 0.5 * h3 * (u - a2) ** 2
            )
        return C_l + s_l * u + g

    # Default: two_piece
    beta = interval['beta']
    h = interval['h']
    c = interval['c']
    Dk = interval.get('Dk', None)
    if Dk is None:
        # Reconstruct Dk from beta, h, c if not stored; we infer from context.
        # This field is set in MaturityConstruction; use h/c directly.
        pass
    # bp = beta * Dk is the breakpoint offset from k_l
    # We store Dk in the interval dict when building; if not present, caller must provide.
    # Fall back: if Dk not stored, use _Dk key
    Dk = interval.get('_Dk', None)
    if Dk is None:
        # Cannot determine; return linear approximation
        return C_l + s_l * u

    bp = beta * Dk
    if u <= bp:
        g = 0.5 * h * u ** 2
    else:
        u2 = u - bp
        g = 0.5 * h * bp ** 2 + h * bp * u2 + 0.5 * c * u2 ** 2
    return C_l + s_l * u + g


def eval_call_single(
    k_query: float,
    k_nodes: np.ndarray,
    c_nodes: np.ndarray,
    s_nodes: np.ndarray,
    intervals: List[Dict],
    left_tail: Dict,
    right_tail: Dict,
) -> float:
    """Evaluate piecewise call price at a single query point.

    Parameters
    ----------
    k_query : float
        Query moneyness.
    k_nodes : 1-D array
        Observed strikes (sorted ascending).
    c_nodes : 1-D array
        Call prices at observed strikes.
    s_nodes : 1-D array
        Slopes at observed strikes.
    intervals : list of dict
        Two-piece or three-piece parameters per interval (len = n-1).
    left_tail, right_tail : dict
        Tail construction parameters.

    Returns
    -------
    float
        Reconstructed call price C(k_query).
    """
    k1 = k_nodes[0]
    kn = k_nodes[-1]

    if k_query <= k1:
        return _eval_call_left_tail(k_query, left_tail)

    if k_query >= kn:
        if 'mu' in right_tail:  # PL3
            return _eval_call_right_pl3(k_query, right_tail)
        return _eval_call_right_pl2(k_query, right_tail)

    # Binary search for the interval
    i = int(np.searchsorted(k_nodes, k_query, side='right')) - 1
    i = int(np.clip(i, 0, len(k_nodes) - 2))

    iv = intervals[i]
    # Ensure _Dk is available
    if '_Dk' not in iv:
        iv = dict(iv)
        iv['_Dk'] = k_nodes[i + 1] - k_nodes[i]

    return _eval_interval_call(k_query, k_nodes[i], c_nodes[i], s_nodes[i], iv)


def eval_call(
    k_queries: np.ndarray,
    k_nodes: np.ndarray,
    c_nodes: np.ndarray,
    s_nodes: np.ndarray,
    intervals: List[Dict],
    left_tail: Dict,
    right_tail: Dict,
) -> np.ndarray:
    """Vectorized call price evaluation.

    Parameters
    ----------
    k_queries : 1-D array
        Query points.
    (other params as in eval_call_single)

    Returns
    -------
    np.ndarray
        Call prices at each query point.
    """
    k_queries = np.asarray(k_queries, dtype=np.float64)
    k_nodes = np.asarray(k_nodes, dtype=np.float64)
    c_nodes = np.asarray(c_nodes, dtype=np.float64)
    s_nodes = np.asarray(s_nodes, dtype=np.float64)

    # Pre-cache _Dk in each interval
    cached_intervals = []
    for i, iv in enumerate(intervals):
        iv2 = dict(iv)
        iv2['_Dk'] = k_nodes[i + 1] - k_nodes[i]
        cached_intervals.append(iv2)

    k1 = k_nodes[0]
    kn = k_nodes[-1]
    result = np.empty_like(k_queries)

    for idx, kq in enumerate(k_queries):
        if kq <= k1:
            result[idx] = _eval_call_left_tail(kq, left_tail)
        elif kq >= kn:
            if 'mu' in right_tail:
                result[idx] = _eval_call_right_pl3(kq, right_tail)
            else:
                result[idx] = _eval_call_right_pl2(kq, right_tail)
        else:
            i = int(np.searchsorted(k_nodes, kq, side='right')) - 1
            i = int(np.clip(i, 0, len(k_nodes) - 2))
            result[idx] = _eval_interval_call(
                kq, k_nodes[i], c_nodes[i], s_nodes[i], cached_intervals[i]
            )
    return result


def eval_density_single(
    k_query: float,
    k_nodes: np.ndarray,
    s_nodes: np.ndarray,
    intervals: List[Dict],
    left_tail: Dict,
    right_tail: Dict,
    r: float,
    T: float,
) -> float:
    """Evaluate risk-neutral density f(k) = exp(r*T) * C''(k) at a single point.

    Returns
    -------
    float
    """
    k1 = k_nodes[0]
    kn = k_nodes[-1]
    erT = np.exp(r * T)

    if k_query <= k1:
        if not left_tail.get('valid', False):
            return 0.0
        beta_L = left_tail['beta_L']
        gamma_L = left_tail['gamma_L']
        k1_ = left_tail['k1']
        # C''(k) = (beta_L+2)*(beta_L+1)*gamma_L / k1^2 * (k/k1)^beta_L
        d2C = (
            (beta_L + 2) * (beta_L + 1) * gamma_L / k1_ ** 2
            * (k_query / k1_) ** beta_L
        )
        return erT * d2C

    if k_query >= kn:
        if 'mu' in right_tail:  # PL3
            alpha = right_tail['alpha']
            mu = right_tail['mu']
            a = right_tail['a']
            return a * (k_query - kn + mu) ** (-alpha)
        # PL2
        lambda_r = right_tail['lambda_r']
        alpha = right_tail['alpha']
        kn_ = right_tail['kn']
        return lambda_r * (alpha - 1) / kn_ * (kn_ / k_query) ** alpha

    # Interior: find interval and sub-piece
    i = int(np.searchsorted(k_nodes, k_query, side='right')) - 1
    i = int(np.clip(i, 0, len(k_nodes) - 2))
    iv = intervals[i]
    Dk = k_nodes[i + 1] - k_nodes[i]
    u = k_query - k_nodes[i]

    iv_type = iv.get('type', 'two_piece')
    if iv_type == 'affine':
        return 0.0
    if iv_type == 'three_piece':
        a1 = iv['a1']
        a2 = iv['a2']
        if u <= a1:
            return erT * iv['h1']
        elif u <= a2:
            return 0.0  # h_mid = 0
        else:
            return erT * iv['h3']
    # two_piece
    beta = iv['beta']
    h = iv['h']
    c = iv['c']
    bp = beta * Dk
    if u <= bp:
        return erT * h
    else:
        return erT * c


def eval_density(
    k_queries: np.ndarray,
    k_nodes: np.ndarray,
    s_nodes: np.ndarray,
    intervals: List[Dict],
    left_tail: Dict,
    right_tail: Dict,
    r: float,
    T: float,
) -> np.ndarray:
    """Vectorized density evaluation."""
    k_queries = np.asarray(k_queries, dtype=np.float64)
    result = np.empty_like(k_queries)
    for idx, kq in enumerate(k_queries):
        result[idx] = eval_density_single(
            kq, k_nodes, s_nodes, intervals, left_tail, right_tail, r, T
        )
    return result


def eval_implied_vol(
    C_price: float,
    K: float,
    T: float,
    r: float,
    q: float,
    S0: float,
) -> float:
    """Invert Black-Scholes to get implied volatility.

    Parameters
    ----------
    C_price : float
        Observed call price (unnormalized, i.e. C = c * S0).
    K : float
        Strike.
    T, r, q, S0 : float
        Maturity, rates, spot.

    Returns
    -------
    float
        Implied volatility or np.nan if inversion fails.
    """
    from scipy.optimize import brentq
    from scipy.stats import norm

    F = S0 * np.exp((r - q) * T)

    def bs_call(sigma: float) -> float:
        if sigma <= 1e-10:
            return max(0.0, np.exp(-q * T) * S0 - K * np.exp(-r * T))
        d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return np.exp(-q * T) * S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    intrinsic = max(0.0, np.exp(-q * T) * S0 - K * np.exp(-r * T))
    if C_price <= intrinsic + 1e-12:
        return 0.0
    try:
        return brentq(lambda s: bs_call(s) - C_price, 1e-6, 10.0, xtol=1e-10)
    except Exception:
        return float('nan')
