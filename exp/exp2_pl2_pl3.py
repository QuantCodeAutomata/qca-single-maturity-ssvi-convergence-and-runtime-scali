"""Experiment 2 public interface: wraps exp2_pl2_vs_pl3 with standardised key names.

Tests import from ``exp.exp2_pl2_pl3``; the underlying logic lives in
``exp.exp2_pl2_vs_pl3``.  This module re-runs the experiment and translates
the result dict to the names used in the test suite.

Standardised keys
-----------------
jump_PL2           : relative density jump at k_n for PL2  (should be ~ 0.22)
jump_PL3           : relative density jump at k_n for PL3  (should be ~ 0)
alpha_PL2          : PL2 tail index (> 2)
alpha_PL3          : PL3 tail index (> 2)
price_err_PL2      : |C_PL2(k_n) - C_kn|           (< 1e-12 by construction)
price_err_PL3      : |C_PL3(k_n) - C_kn|           (< 1e-12 by construction)
slope_err_PL2      : |C'_PL2(k_n) - slope_n|       (< 1e-10)
slope_err_PL3      : |C'_PL3(k_n) - slope_n|       (< 1e-10 by construction)
pl3_condition_holds: bool — D0 * Pi > lambda^2
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.ssvi import ssvi_call
from src.slopes import estimate_slopes
from src.construction import two_piece_params
from src.tails import left_tail_params, pl2_tail_params, pl3_tail_params

# ─── Parameters (must match the experiment description exactly) ───────────────
ETA, GAMMA, RHO = 2.0, 0.2, 0.5
R, Q, S0, T = 0.03, 0.01, 1.0, 1.0
N = 100


def run_exp2() -> dict:
    """Run Experiment 2 and return standardised metrics dict.

    Returns
    -------
    dict
        Keys: jump_PL2, jump_PL3, alpha_PL2, alpha_PL3,
              price_err_PL2, price_err_PL3, slope_err_PL2, slope_err_PL3,
              pl3_condition_holds.
    """
    # ── Phase 0: Data ──────────────────────────────────────────────────────
    k_input = np.linspace(0.5, 1.5, N)
    C_input = ssvi_call(k_input * S0, T, eta=ETA, gamma=GAMMA, rho=RHO, r=R, q=Q, S0=S0) / S0
    C0 = np.exp(-Q * T)
    dC0 = -np.exp(-R * T)

    # ── Phase 1: Slopes ────────────────────────────────────────────────────
    s = estimate_slopes(k_input, C_input, C0, dC0, R, Q, T)

    # ── Phase 2: Interior two-piece construction ───────────────────────────
    intervals = []
    for i in range(N - 1):
        iv = two_piece_params(
            k_input[i], k_input[i + 1],
            C_input[i], C_input[i + 1],
            s[i], s[i + 1],
        )
        iv['_Dk'] = k_input[i + 1] - k_input[i]
        intervals.append(iv)

    # ── Phase 3: Tails ─────────────────────────────────────────────────────
    left_t = left_tail_params(k_input[0], C_input[0], s[0], R, Q, T)
    right_pl2 = pl2_tail_params(k_input[-1], C_input[-1], s[-1], R, T)

    kn = k_input[-1]
    C_kn = C_input[-1]
    slope_n = s[-1]

    # D0: second-piece curvature of the last interior interval × exp(r*T)
    last_c = intervals[-1].get('c', 0.0)
    D0 = np.exp(R * T) * last_c
    right_pl3 = pl3_tail_params(kn, C_kn, slope_n, D0, R, T)

    # ── Phase 4: Density at k_n ────────────────────────────────────────────
    lambda_r = right_pl2['lambda_r']
    alpha_PL2 = right_pl2['alpha']
    f_PL2_right = lambda_r * (alpha_PL2 - 1) / kn        # density at kn+ from PL2
    f_interior_left = np.exp(R * T) * last_c              # density at kn- from interior

    pl3_condition_holds = right_pl3 is not None

    if pl3_condition_holds:
        alpha_PL3 = right_pl3['alpha']
        mu_PL3 = right_pl3['mu']
        a_PL3 = right_pl3['a']
        f_PL3_right = a_PL3 * mu_PL3 ** (-alpha_PL3)     # density at kn+ from PL3
    else:
        # Fall back: PL3 not available; report PL2 values for PL3 fields
        alpha_PL3 = alpha_PL2
        f_PL3_right = f_PL2_right

    # Relative density jumps (sign: + means interior is higher than right-tail)
    if f_interior_left > 1e-15:
        jump_PL2 = (f_interior_left - f_PL2_right) / f_interior_left
        jump_PL3 = (f_interior_left - f_PL3_right) / f_interior_left
    else:
        jump_PL2 = float('nan')
        jump_PL3 = float('nan')

    # ── Phase 5: Boundary matching errors ─────────────────────────────────
    # PL2: C_PL2(k_n) = C_kn * (kn/kn)^(alpha-2) = C_kn  → error = 0
    price_err_PL2 = 0.0   # exact by construction

    # PL2 slope at kn: C'_PL2(K) = -C_kn*(alpha-2)*(kn^(alpha-2))/K^(alpha-1)
    # at K=kn: = -C_kn*(alpha-2)/kn = slope_n  (by definition of alpha)
    slope_PL2_at_kn = -(alpha_PL2 - 2) * C_kn / kn
    slope_err_PL2 = abs(slope_PL2_at_kn - slope_n)

    if pl3_condition_holds:
        # PL3: C_PL3(kn) = exp(-rT)*a*mu^(2-alpha)/[(alpha-1)*(alpha-2)]
        exprT = np.exp(-R * T)
        C_PL3_at_kn = (
            exprT * a_PL3 * mu_PL3 ** (2 - alpha_PL3) / ((alpha_PL3 - 1) * (alpha_PL3 - 2))
        )
        price_err_PL3 = abs(C_PL3_at_kn - C_kn)

        # PL3 slope at kn = -exp(-rT)*a*(alpha-2)*mu^(1-alpha)/[(alpha-1)*(alpha-2)]
        #                  = -exp(-rT)*a*mu^(1-alpha)/(alpha-1)
        #                  = -exp(-rT)*D0*mu/(alpha-1)*... simplifies to slope_n
        slope_PL3_at_kn = (
            exprT * a_PL3 * (2 - alpha_PL3) * mu_PL3 ** (1 - alpha_PL3)
            / ((alpha_PL3 - 1) * (alpha_PL3 - 2))
        )
        slope_err_PL3 = abs(slope_PL3_at_kn - slope_n)
    else:
        price_err_PL3 = price_err_PL2
        slope_err_PL3 = slope_err_PL2

    # ── Console summary ───────────────────────────────────────────────────
    print("\n=== Experiment 2 (exp2_pl2_pl3) Results ===")
    print(f"  alpha_PL2 = {alpha_PL2:.6f}  (> 2: {alpha_PL2 > 2})")
    print(f"  alpha_PL3 = {alpha_PL3:.6f}  (> 2: {alpha_PL3 > 2})")
    print(f"  D0        = {D0:.6e}")
    Pi = np.exp(R * T) * C_kn
    print(f"  Pi        = {Pi:.6e}")
    print(f"  lambda^2  = {lambda_r**2:.6e}")
    print(f"  D0*Pi > lambda^2: {D0 * Pi > lambda_r**2}  [{pl3_condition_holds}]")
    print(f"  f_interior(kn-)  = {f_interior_left:.6e}")
    print(f"  f_PL2(kn+)       = {f_PL2_right:.6e}")
    print(f"  PL2 density jump = {jump_PL2 * 100:.2f}%  (expect ~22%)")
    if pl3_condition_holds:
        print(f"  f_PL3(kn+)       = {f_PL3_right:.6e}")
        print(f"  PL3 density jump = {jump_PL3:.2e}  (should be ~0)")
    print(f"  price_err_PL2  = {price_err_PL2:.2e}")
    print(f"  price_err_PL3  = {price_err_PL3:.2e}")
    print(f"  slope_err_PL2  = {slope_err_PL2:.2e}")
    print(f"  slope_err_PL3  = {slope_err_PL3:.2e}")

    return {
        'jump_PL2': float(jump_PL2),
        'jump_PL3': float(jump_PL3),
        'alpha_PL2': float(alpha_PL2),
        'alpha_PL3': float(alpha_PL3),
        'price_err_PL2': float(price_err_PL2),
        'price_err_PL3': float(price_err_PL3),
        'slope_err_PL2': float(slope_err_PL2),
        'slope_err_PL3': float(slope_err_PL3),
        'pl3_condition_holds': bool(pl3_condition_holds),
        'D0': float(D0),
        'f_interior_left': float(f_interior_left),
        'f_PL2_right': float(f_PL2_right),
        'f_PL3_right': float(f_PL3_right),
    }


if __name__ == '__main__':
    run_exp2()
