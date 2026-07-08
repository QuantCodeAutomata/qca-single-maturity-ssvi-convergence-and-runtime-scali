"""Experiment 2: PL2 vs PL3 Right-Tail Density Continuity Comparison.

Compares two-anchor (PL2) and three-anchor (PL3) right-tail constructions
for a single-maturity SSVI case with n=100 strikes at T=1.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.ssvi import ssvi_call
from src.slopes import estimate_slopes
from src.construction import two_piece_params
from src.tails import left_tail_params, pl2_tail_params, pl3_tail_params
from src.evaluation import eval_call, eval_density

# ─── Parameters ─────────────────────────────────────────────────────────────
ETA, GAMMA, RHO = 2.0, 0.2, 0.5
R, Q, S0, T = 0.03, 0.01, 1.0, 1.0
N = 100


def run_exp2() -> dict:
    """Run Experiment 2 and return comparison metrics."""
    os.makedirs('results', exist_ok=True)

    # ── Phase 0: Data generation ───────────────────────────────────────────
    k_input = np.linspace(0.5, 1.5, N)
    C_input = ssvi_call(k_input * S0, T, eta=ETA, gamma=GAMMA, rho=RHO, r=R, q=Q, S0=S0) / S0
    C0 = np.exp(-Q * T)
    dC0 = -np.exp(-R * T)

    # ── Phase 1: Slope estimation ──────────────────────────────────────────
    s = estimate_slopes(k_input, C_input, C0, dC0, R, Q, T)

    # ── Phase 2: Interior two-piece construction ───────────────────────────
    intervals = [
        two_piece_params(
            k_input[i], k_input[i + 1],
            C_input[i], C_input[i + 1],
            s[i], s[i + 1],
        )
        for i in range(N - 1)
    ]
    # Cache Dk in each interval
    for i, iv in enumerate(intervals):
        iv['_Dk'] = k_input[i + 1] - k_input[i]

    # ── Phase 3: Left tail ─────────────────────────────────────────────────
    left_t = left_tail_params(k_input[0], C_input[0], s[0], R, Q, T)

    # ── Phase 3b: Right-tail PL2 ──────────────────────────────────────────
    right_pl2 = pl2_tail_params(k_input[-1], C_input[-1], s[-1], R, T)
    right_pl2['r'] = R
    right_pl2['T'] = T

    # ── Phase 4: Compute D0 and PL3 ───────────────────────────────────────
    last_c = intervals[-1].get('c', 0.0)
    D0 = np.exp(R * T) * last_c

    right_pl3 = pl3_tail_params(k_input[-1], C_input[-1], s[-1], D0, R, T)

    # ── Phase 5: Density values at k_n ────────────────────────────────────
    kn = k_input[-1]
    C_kn = C_input[-1]
    slope_n = s[-1]

    lambda_r = right_pl2['lambda_r']
    alpha_PL2 = right_pl2['alpha']
    f_PL2_right = lambda_r * (alpha_PL2 - 1) / kn  # density at kn+ from PL2

    f_interior_left = np.exp(R * T) * last_c  # density at kn- from interior

    if right_pl3 is not None:
        alpha_PL3 = right_pl3['alpha']
        mu_PL3 = right_pl3['mu']
        a_PL3 = right_pl3['a']
        f_PL3_right = a_PL3 * mu_PL3 ** (-alpha_PL3)
        jump_PL3 = (
            (f_interior_left - f_PL3_right) / f_interior_left
            if f_interior_left > 1e-15 else float('nan')
        )
        pl3_available = True
    else:
        f_PL3_right = float('nan')
        alpha_PL3 = float('nan')
        jump_PL3 = float('nan')
        pl3_available = False

    jump_PL2 = (
        (f_interior_left - f_PL2_right) / f_interior_left
        if f_interior_left > 1e-15 else float('nan')
    )

    print("\n=== Experiment 2 Results ===")
    print(f"  alpha_PL2         = {alpha_PL2:.6f}  (must be > 2: {alpha_PL2 > 2})")
    if pl3_available:
        print(f"  alpha_PL3         = {alpha_PL3:.6f}  (must be > 2: {alpha_PL3 > 2})")
        print(f"  D0                = {D0:.6e}")
        print(f"  Pi                = {np.exp(R*T)*C_kn:.6e}")
        print(f"  lambda^2          = {lambda_r**2:.6e}")
        print(f"  D0*Pi > lambda^2  : {D0 * np.exp(R*T)*C_kn > lambda_r**2}")
    print(f"  f_interior(kn-)   = {f_interior_left:.6e}")
    print(f"  f_PL2(kn+)        = {f_PL2_right:.6e}")
    print(f"  PL2 density jump  = {jump_PL2*100:.2f}%")
    if pl3_available:
        print(f"  f_PL3(kn+)        = {f_PL3_right:.6e}")
        print(f"  PL3 density jump  = {jump_PL3:.2e}  (should be ~0)")

    # ── Phase 5: Boundary matching verification ────────────────────────────
    eps_price_PL2 = abs(C_kn * (kn / kn) ** (alpha_PL2 - 2) - C_kn)  # =0 by construction
    eps_slope_PL2 = abs(-(alpha_PL2 - 2) * C_kn / kn - slope_n)
    print(f"\n  PL2 price continuity err  = {eps_price_PL2:.2e}")
    print(f"  PL2 slope continuity err  = {eps_slope_PL2:.2e}")

    # ── Phase 6: Density on evaluation grids ──────────────────────────────
    k_full = np.linspace(0.4, 2.5, 5000)
    k_zoom = np.linspace(1.35, 1.65, 1000)

    def eval_density_pl2(k_arr: np.ndarray) -> np.ndarray:
        return eval_density(k_arr, k_input, s, intervals, left_t, right_pl2, R, T)

    def eval_density_pl3(k_arr: np.ndarray) -> np.ndarray:
        if not pl3_available:
            return eval_density_pl2(k_arr)
        # Build PL3 right tail with r,T for eval
        rt3 = dict(right_pl3)
        rt3['r'] = R
        rt3['T'] = T
        return eval_density(k_arr, k_input, s, intervals, left_t, rt3, R, T)

    f_PL2_full = eval_density_pl2(k_full)
    f_PL3_full = eval_density_pl3(k_full)
    f_PL2_zoom = eval_density_pl2(k_zoom)
    f_PL3_zoom = eval_density_pl3(k_zoom)

    # ── Plots ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full density
    axes[0].plot(k_full, f_PL2_full, 'b-', linewidth=1.5, label='PL2 tail')
    if pl3_available:
        axes[0].plot(k_full, f_PL3_full, 'r--', linewidth=1.5, label='PL3 tail')
    axes[0].axvline(kn, color='k', linestyle=':', linewidth=1.0, label=f'k_n={kn}')
    axes[0].set_xlabel('Normalized strike k = K/S₀', fontsize=11)
    axes[0].set_ylabel('Risk-neutral density f(k)', fontsize=11)
    axes[0].set_title('Full Density: PL2 vs PL3', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].set_xlim([0.4, 2.5])
    axes[0].set_ylim(bottom=0)
    axes[0].grid(alpha=0.3)

    # Zoom around kn
    axes[1].plot(k_zoom, f_PL2_zoom, 'b-', linewidth=2, label='PL2 tail')
    if pl3_available:
        axes[1].plot(k_zoom, f_PL3_zoom, 'r--', linewidth=2, label='PL3 tail')
    axes[1].axvline(kn, color='k', linestyle=':', linewidth=1.5, label=f'k_n={kn}')
    axes[1].set_xlabel('Normalized strike k = K/S₀', fontsize=11)
    axes[1].set_ylabel('Risk-neutral density f(k)', fontsize=11)
    axes[1].set_title(f'Zoom around k_n={kn}: Density Discontinuity', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig('results/exp2_pl2_vs_pl3.png', dpi=150)
    plt.close(fig)
    print("\nPlot saved: results/exp2_pl2_vs_pl3.png")

    results = {
        'alpha_PL2': float(alpha_PL2),
        'alpha_PL3': float(alpha_PL3) if pl3_available else None,
        'D0': float(D0),
        'f_interior_left': float(f_interior_left),
        'f_PL2_right': float(f_PL2_right),
        'f_PL3_right': float(f_PL3_right) if pl3_available else None,
        'jump_PL2_pct': float(jump_PL2 * 100),
        'jump_PL3': float(jump_PL3) if pl3_available else None,
        'pl3_available': pl3_available,
        'price_cont_err_PL2': float(eps_price_PL2),
        'slope_cont_err_PL2': float(eps_slope_PL2),
    }
    # Save metrics
    pd.DataFrame([results]).to_csv('results/exp2_metrics.csv', index=False)
    print("Metrics saved: results/exp2_metrics.csv")
    return results


if __name__ == '__main__':
    run_exp2()
