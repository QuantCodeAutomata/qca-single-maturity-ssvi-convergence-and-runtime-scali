"""Experiment 3: Multi-Maturity SSVI Surface Construction.

Builds risk-neutral marginals for 11 SSVI maturities simultaneously with
calendar-floor enforcement, global QP slope adjustments, and full validation.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from src.ssvi import ssvi_call
from src.slopes import estimate_slopes
from src.tails import left_tail_params, pl2_tail_params
from src.maturity_construction import MaturityConstruction
from src.qp_solver import solve_right_tail_qp, solve_left_tail_qp
from src.evaluation import eval_call, eval_density

# ─── Parameters ─────────────────────────────────────────────────────────────
ETA, GAMMA, RHO = 2.0, 0.2, 0.5
R, Q, S0 = 0.03, 0.01, 1.0
MATURITIES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
M = len(MATURITIES)
N = 100


def run_exp3() -> dict:
    """Run Experiment 3 multi-maturity construction and validation."""
    os.makedirs('results', exist_ok=True)

    # ── Phase 0: Data generation ───────────────────────────────────────────
    k_input = np.linspace(0.5, 1.5, N)  # same grid for all maturities
    C_inputs = {}
    for T in MATURITIES:
        C_inputs[T] = ssvi_call(
            k_input * S0, T, eta=ETA, gamma=GAMMA, rho=RHO, r=R, q=Q, S0=S0
        ) / S0

    print(f"Generated {M} maturities × {N} strikes = {M*N} total input strikes")

    # ── Phase 1: Initial slope estimates (all maturities) ─────────────────
    s_init = {}
    for T in MATURITIES:
        C0 = np.exp(-Q * T)
        dC0 = -np.exp(-R * T)
        s_init[T] = estimate_slopes(k_input, C_inputs[T], C0, dC0, R, Q, T)

    # ── Phase 2: Right-tail QP (alpha non-increasing) ─────────────────────
    hat_s_n = np.array([s_init[T][-1] for T in MATURITIES])
    C_kn_arr = np.array([C_inputs[T][-1] for T in MATURITIES])
    k_n_arr = np.full(M, k_input[-1])
    LB_n_arr = np.array([
        (C_inputs[T][-1] - C_inputs[T][-2]) / (k_input[-1] - k_input[-2])
        for T in MATURITIES
    ])
    s_n_qp = solve_right_tail_qp(hat_s_n, k_n_arr, C_kn_arr, LB_n_arr)
    print("Right-tail QP solved.")

    # ── Phase 3: Left-tail QP (beta_L non-increasing) ─────────────────────
    hat_s_1 = np.array([s_init[T][0] for T in MATURITIES])
    k1_arr = np.full(M, k_input[0])
    C_k1_arr = np.array([C_inputs[T][0] for T in MATURITIES])
    gamma_L_arr = np.array([
        C_inputs[T][0] - np.exp(-Q * T) + k_input[0] * np.exp(-R * T)
        for T in MATURITIES
    ])
    UB_1_arr = np.array([
        (C_inputs[T][1] - C_inputs[T][0]) / (k_input[1] - k_input[0])
        for T in MATURITIES
    ])
    T_arr = np.array(MATURITIES)
    s_1_qp = solve_left_tail_qp(hat_s_1, k1_arr, gamma_L_arr, R, T_arr, UB_1_arr)
    print("Left-tail QP solved.")

    # ── Phase 4: Sequential multi-maturity construction ───────────────────
    t0 = time.perf_counter()
    constructions = {}

    for j, T in enumerate(MATURITIES):
        prev = constructions.get(MATURITIES[j - 1], None) if j > 0 else None
        DeltaT = (T - MATURITIES[j - 1]) if j > 0 else None
        mc = MaturityConstruction(T, R, Q)
        mc.build(
            k_input, C_inputs[T],
            s_k1_override=float(s_1_qp[j]),
            s_kn_override=float(s_n_qp[j]),
            prev_construction=prev,
            DeltaT=DeltaT,
        )
        constructions[T] = mc

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000
    ms_per_strike = total_ms / (M * N)
    print(f"Construction time: {total_ms:.1f} ms total, {ms_per_strike:.3f} ms/strike")

    # ── Phase 5: Validation ────────────────────────────────────────────────
    # 5a. Exact fit
    exact_errs = {}
    for T in MATURITIES:
        mc = constructions[T]
        C_rec = eval_call(k_input, k_input, C_inputs[T], mc.s_nodes,
                          mc.intervals, mc.left_tail, mc.right_tail)
        rel_err = np.max(np.abs(C_rec - C_inputs[T]) /
                         np.maximum(C_inputs[T], 1e-12))
        exact_errs[T] = float(rel_err)

    max_exact_err = max(exact_errs.values())
    print(f"\nExact fit — max rel error: {max_exact_err:.3e}  (target < 1e-10)")

    # 5b. Butterfly check on fine grid
    k_fine = np.linspace(0.1, 3.0, 10000)
    butterfly_min = {}
    for T in MATURITIES:
        mc = constructions[T]
        f = eval_density(k_fine, k_input, mc.s_nodes, mc.intervals,
                         mc.left_tail, mc.right_tail, R, T)
        butterfly_min[T] = float(np.min(f))
    min_density = min(butterfly_min.values())
    print(f"Butterfly — min density on fine grid: {min_density:.3e}  (target >= 0)")

    # 5c. Calendar check
    k_cal = np.linspace(0.1, 3.0, 10000)
    cal_min_all = {}
    for j in range(M - 1):
        T_j = MATURITIES[j]
        T_jp1 = MATURITIES[j + 1]
        DeltaT = T_jp1 - T_j
        phi = np.exp(-(R - Q) * DeltaT)
        mc_j = constructions[T_j]
        mc_jp1 = constructions[T_jp1]
        slack = np.zeros(len(k_cal))
        for idx, kq in enumerate(k_cal):
            C_jp1 = mc_jp1.eval_call(kq)
            C_j_phi = mc_j.eval_call(phi * kq)
            slack[idx] = C_jp1 - np.exp(-Q * DeltaT) * C_j_phi
        cal_min_all[(T_j, T_jp1)] = float(np.min(slack))

    min_calendar_slack = min(cal_min_all.values())
    print(f"Calendar — min slack on fine grid: {min_calendar_slack:.3e}  (target >= -1e-10)")

    # 5d. Tail indices
    alphas = {T: constructions[T].right_tail['alpha'] for T in MATURITIES}
    alpha_monotone = all(
        alphas[MATURITIES[j]] >= alphas[MATURITIES[j + 1]] - 1e-8
        for j in range(M - 1)
    )
    print(f"\nAlpha right-tail values: {[f'{alphas[T]:.4f}' for T in MATURITIES]}")
    print(f"Alpha monotone (non-increasing): {alpha_monotone}")

    # 5e. Three-piece counts
    total_3p = sum(mc.n_three_piece for mc in constructions.values())
    pct_3p = total_3p / ((N - 1) * M) * 100
    print(f"Three-piece intervals: {total_3p} / {(N-1)*M} ({pct_3p:.1f}%)")

    # ── Phase 7: IV surface reconstruction ────────────────────────────────
    k_grid = np.linspace(0.6, 1.4, 40)
    T_grid = np.array(MATURITIES)

    iv_surface = np.full((len(T_grid), len(k_grid)), float('nan'))
    from scipy.optimize import brentq
    from scipy.stats import norm

    for ti, T in enumerate(T_grid):
        mc = constructions[T]
        F = np.exp((R - Q) * T)
        for ki, k in enumerate(k_grid):
            C_rec = mc.eval_call(k)
            C_abs = C_rec * S0
            K_abs = k * S0
            intrinsic = max(0, np.exp(-Q * T) * S0 - K_abs * np.exp(-R * T))
            if C_abs <= intrinsic + 1e-12:
                iv_surface[ti, ki] = 0.0
                continue
            try:
                def bs(sigma):
                    d1 = (np.log(F / k) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
                    d2 = d1 - sigma * np.sqrt(T)
                    return np.exp(-Q * T) * norm.cdf(d1) - k * np.exp(-R * T) * norm.cdf(d2) - C_rec
                iv_surface[ti, ki] = brentq(bs, 1e-6, 5.0, xtol=1e-10)
            except Exception:
                pass

    # ── Plots ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(121, projection='3d')
    KK, TT = np.meshgrid(k_grid, T_grid)
    ax1.plot_surface(KK, TT, iv_surface, cmap='viridis', alpha=0.85)
    ax1.set_xlabel('Strike k', fontsize=9)
    ax1.set_ylabel('Maturity T', fontsize=9)
    ax1.set_zlabel('Implied Vol', fontsize=9)
    ax1.set_title('Implied Volatility Surface', fontsize=11)

    ax2 = fig.add_subplot(122)
    k_dens = np.linspace(0.3, 2.5, 2000)
    colors = plt.cm.coolwarm(np.linspace(0, 1, M))
    for j, T in enumerate(MATURITIES):
        mc = constructions[T]
        f = eval_density(k_dens, k_input, mc.s_nodes, mc.intervals,
                         mc.left_tail, mc.right_tail, R, T)
        ax2.plot(k_dens, f, color=colors[j], linewidth=1.2, label=f'T={T}')
    ax2.set_xlabel('Normalized strike k = K/S₀', fontsize=10)
    ax2.set_ylabel('Risk-neutral density f(k)', fontsize=10)
    ax2.set_title('Marginal Densities — All 11 Maturities', fontsize=11)
    ax2.legend(fontsize=6, loc='upper right', ncol=2)
    ax2.set_xlim([0.3, 2.5])
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig('results/exp3_surface.png', dpi=150)
    plt.close(fig)
    print("\nPlot saved: results/exp3_surface.png")

    butterfly_pass = bool(min_density >= -1e-10)
    calendar_pass = bool(min_calendar_slack >= -1e-10)

    results = {
        'total_ms': total_ms,
        'ms_per_strike': ms_per_strike,
        'max_exact_err': max_exact_err,
        'min_density': min_density,
        'min_calendar_slack': min_calendar_slack,
        'butterfly_pass': butterfly_pass,
        'calendar_pass': calendar_pass,
        'alpha_monotone': alpha_monotone,
        'total_3p_intervals': total_3p,
        'pct_3p': pct_3p,
        'alphas': {str(T): float(v) for T, v in alphas.items()},
        # Convenience list in maturity order, used by test_exp3_tail_monotonicity
        'alpha_values': [float(alphas[T]) for T in MATURITIES],
    }

    pd.DataFrame([{
        'total_ms': total_ms,
        'ms_per_strike': ms_per_strike,
        'max_exact_err': max_exact_err,
        'min_density': min_density,
        'min_calendar_slack': min_calendar_slack,
        'alpha_monotone': alpha_monotone,
        'total_3p_intervals': total_3p,
        'pct_3p': pct_3p,
    }]).to_csv('results/exp3_metrics.csv', index=False)
    print("Metrics saved: results/exp3_metrics.csv")
    return results


if __name__ == '__main__':
    run_exp3()
