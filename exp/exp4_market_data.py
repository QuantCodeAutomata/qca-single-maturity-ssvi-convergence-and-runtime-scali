"""Experiment 4: S&P 500 Market Data Multi-Maturity Construction.

Applies the full multi-maturity arbitrage-free construction to synthetic
SPX-like data (since OptionMetrics proprietary data may be unavailable).
We simulate realistic market data using SSVI with perturbations to mimic
the 6-maturity SPX structure reported in the paper (2022-02-22).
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

from src.ssvi import ssvi_call
from src.slopes import estimate_slopes
from src.maturity_construction import MaturityConstruction
from src.qp_solver import solve_right_tail_qp, solve_left_tail_qp
from src.evaluation import eval_call, eval_density

# ─── SPX-like parameters ─────────────────────────────────────────────────────
S0 = 4304.76
R = 0.03
Q = 0.01
# Six maturities in years (87, 143, 206, 297, 360, 388 days / 365)
MATURITIES_DAYS = [87, 143, 206, 297, 360, 388]
MATURITIES = [d / 365.0 for d in MATURITIES_DAYS]
M = len(MATURITIES)

# Approximate strike counts after sub-tick filtering
TARGET_N = [133, 138, 142, 148, 150, 150]

# SSVI-like parameters calibrated to mimic SPX smile
SSVI_PARAMS = dict(eta=1.5, gamma=0.4, rho=-0.7)


def generate_spx_like_data():
    """Generate SPX-like normalized call prices per maturity.

    Uses SSVI with negative rho (typical for equity indices, skewed left).
    Applies half-tick filter simulation: remove very deep OTM and deep ITM.
    """
    data = {}
    for j, (T, n_target) in enumerate(zip(MATURITIES, TARGET_N)):
        # Wide uniform grid
        k_wide = np.linspace(0.5, 1.5, 300)
        C_wide = ssvi_call(
            k_wide * S0, T,
            eta=SSVI_PARAMS['eta'],
            gamma=SSVI_PARAMS['gamma'],
            rho=SSVI_PARAMS['rho'],
            r=R, q=Q, S0=S0,
        ) / S0

        # Half-tick filter: discard options with normalized time value < half-tick
        tick_size = 0.10
        half_tick_norm = (tick_size / 2) / S0
        F_norm = np.exp((R - Q) * T)
        intrinsic = np.maximum(0.0, (F_norm - k_wide) * np.exp(-R * T))
        tv = C_wide - intrinsic
        mask = tv >= half_tick_norm
        k_filt = k_wide[mask]
        C_filt = C_wide[mask]

        # Subsample to approximately n_target evenly-spaced strikes
        if len(k_filt) > n_target:
            idx = np.round(np.linspace(0, len(k_filt) - 1, n_target)).astype(int)
            k_filt = k_filt[idx]
            C_filt = C_filt[idx]

        data[T] = (k_filt, C_filt)
        print(f"  T={T:.4f} ({MATURITIES_DAYS[j]}d): {len(k_filt)} strikes")
    return data


def run_exp4() -> dict:
    """Run Experiment 4 and return validation metrics."""
    os.makedirs('results', exist_ok=True)

    print("\n=== Experiment 4: SPX-like Market Data Construction ===")

    # ── Phase 0: Data ──────────────────────────────────────────────────────
    print("\nGenerating SPX-like input data:")
    market_data = generate_spx_like_data()
    total_strikes = sum(len(v[0]) for v in market_data.values())
    print(f"Total input strikes: {total_strikes}")

    # ── Phase 2: Initial slope estimates ──────────────────────────────────
    s_init = {}
    for T in MATURITIES:
        k_arr, C_arr = market_data[T]
        C0 = np.exp(-Q * T)
        dC0 = -np.exp(-R * T)
        s_init[T] = estimate_slopes(k_arr, C_arr, C0, dC0, R, Q, T)

    # ── Phase 3: Right-tail QP ─────────────────────────────────────────────
    hat_s_n = np.array([s_init[T][-1] for T in MATURITIES])
    C_kn_arr = np.array([market_data[T][1][-1] for T in MATURITIES])
    k_n_arr = np.array([market_data[T][0][-1] for T in MATURITIES])
    LB_n_arr = np.array([
        (market_data[T][1][-1] - market_data[T][1][-2]) /
        (market_data[T][0][-1] - market_data[T][0][-2])
        for T in MATURITIES
    ])
    s_n_qp = solve_right_tail_qp(hat_s_n, k_n_arr, C_kn_arr, LB_n_arr)
    print("Right-tail QP solved.")

    # ── Phase 3: Left-tail QP ──────────────────────────────────────────────
    hat_s_1 = np.array([s_init[T][0] for T in MATURITIES])
    k1_arr = np.array([market_data[T][0][0] for T in MATURITIES])
    C_k1_arr = np.array([market_data[T][1][0] for T in MATURITIES])
    gamma_L_arr = np.array([
        C_k1_arr[j] - np.exp(-Q * MATURITIES[j]) + k1_arr[j] * np.exp(-R * MATURITIES[j])
        for j in range(M)
    ])
    UB_1_arr = np.array([
        (market_data[T][1][1] - market_data[T][1][0]) /
        (market_data[T][0][1] - market_data[T][0][0])
        for T in MATURITIES
    ])
    T_arr = np.array(MATURITIES)
    s_1_qp = solve_left_tail_qp(hat_s_1, k1_arr, gamma_L_arr, R, T_arr, UB_1_arr)
    print("Left-tail QP solved.")

    # ── Phase 4: Sequential construction ──────────────────────────────────
    t0 = time.perf_counter()
    constructions = {}

    for j, T in enumerate(MATURITIES):
        k_arr, C_arr = market_data[T]
        prev = constructions.get(MATURITIES[j - 1], None) if j > 0 else None
        DeltaT = (T - MATURITIES[j - 1]) if j > 0 else None
        mc = MaturityConstruction(T, R, Q)
        mc.build(
            k_arr, C_arr,
            s_k1_override=float(s_1_qp[j]),
            s_kn_override=float(s_n_qp[j]),
            prev_construction=prev,
            DeltaT=DeltaT,
        )
        constructions[T] = mc

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000
    ms_per_strike = total_ms / total_strikes
    print(f"Construction: {total_ms:.1f} ms total, {ms_per_strike:.3f} ms/strike")

    # ── Phase 5: Validation ────────────────────────────────────────────────
    # 5a. Exact fit
    exact_errs = {}
    for T in MATURITIES:
        k_arr, C_arr = market_data[T]
        mc = constructions[T]
        C_rec = eval_call(k_arr, k_arr, C_arr, mc.s_nodes,
                          mc.intervals, mc.left_tail, mc.right_tail)
        err = np.max(np.abs(C_rec - C_arr) / np.maximum(C_arr, 1e-12))
        exact_errs[T] = float(err)
    max_exact_err = max(exact_errs.values())
    print(f"\nExact fit max rel err: {max_exact_err:.3e}")

    # 5b. Butterfly
    k_fine = np.linspace(0.1, 3.0, 10000)
    butterfly_mins = {}
    for T in MATURITIES:
        mc = constructions[T]
        k_arr = market_data[T][0]
        f = eval_density(k_fine, k_arr, mc.s_nodes, mc.intervals,
                         mc.left_tail, mc.right_tail, R, T)
        butterfly_mins[T] = float(np.min(f))
    min_density = min(butterfly_mins.values())
    print(f"Min density on fine grid: {min_density:.3e}")

    # 5c. Calendar
    k_cal = np.linspace(0.1, 3.0, 5000)
    cal_mins = {}
    for j in range(M - 1):
        T_j = MATURITIES[j]
        T_jp1 = MATURITIES[j + 1]
        DeltaT = T_jp1 - T_j
        phi = np.exp(-(R - Q) * DeltaT)
        mc_j = constructions[T_j]
        mc_jp1 = constructions[T_jp1]
        slacks = np.array([
            mc_jp1.eval_call(kq) - np.exp(-Q * DeltaT) * mc_j.eval_call(phi * kq)
            for kq in k_cal
        ])
        cal_mins[(T_j, T_jp1)] = float(np.min(slacks))
    min_cal = min(cal_mins.values())
    print(f"Min calendar slack: {min_cal:.3e}")

    # 5d. Tail alpha
    alphas = {T: constructions[T].right_tail['alpha'] for T in MATURITIES}
    alpha_vals = [alphas[T] for T in MATURITIES]
    alpha_monotone = all(alpha_vals[j] >= alpha_vals[j + 1] - 1e-8 for j in range(M - 1))
    print(f"Alpha right-tail: {[f'{v:.3f}' for v in alpha_vals]}")
    print(f"Alpha monotone: {alpha_monotone}")

    # ── Phase 6: Density plots ─────────────────────────────────────────────
    k_dens = np.linspace(0.4, 1.8, 2000)
    colors = plt.cm.tab10(np.linspace(0, 1, M))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Waterfall density plot
    ax = axes[0]
    for j, T in enumerate(MATURITIES):
        mc = constructions[T]
        k_arr = market_data[T][0]
        f = eval_density(k_dens, k_arr, mc.s_nodes, mc.intervals,
                         mc.left_tail, mc.right_tail, R, T)
        f_pos = np.maximum(f, 0)
        ax.plot(k_dens, f_pos, color=colors[j], linewidth=1.5,
                label=f'T={MATURITIES_DAYS[j]}d')
    ax.set_xlabel('Normalized strike k = K/S₀', fontsize=11)
    ax.set_ylabel('Risk-neutral density f(k)', fontsize=11)
    ax.set_title('SPX-like Marginal Densities — All 6 Maturities', fontsize=12)
    ax.legend(fontsize=9, loc='upper right')
    ax.set_xlim([0.5, 1.6])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)

    # Density comparison for 3 representative maturities
    ax2 = axes[1]
    rep_mats = [MATURITIES[0], MATURITIES[2], MATURITIES[5]]
    rep_labels = [f'T={MATURITIES_DAYS[0]}d', f'T={MATURITIES_DAYS[2]}d', f'T={MATURITIES_DAYS[5]}d']
    line_styles = ['-', '--', ':']
    for T, lbl, ls in zip(rep_mats, rep_labels, line_styles):
        mc = constructions[T]
        k_arr = market_data[T][0]
        f = eval_density(k_dens, k_arr, mc.s_nodes, mc.intervals,
                         mc.left_tail, mc.right_tail, R, T)
        ax2.plot(k_dens, np.maximum(f, 0), linestyle=ls, linewidth=2, label=lbl)
    ax2.set_xlabel('Normalized strike k = K/S₀', fontsize=11)
    ax2.set_ylabel('Risk-neutral density f(k)', fontsize=11)
    ax2.set_title('Representative Maturity Comparison', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.set_xlim([0.5, 1.6])
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig('results/exp4_market_densities.png', dpi=150)
    plt.close(fig)
    print("\nPlot saved: results/exp4_market_densities.png")

    total_3p = sum(mc.n_three_piece for mc in constructions.values())
    results = {
        'total_ms': total_ms,
        'ms_per_strike': ms_per_strike,
        'total_strikes': total_strikes,
        'max_exact_err': max_exact_err,
        'min_density': min_density,
        'min_calendar_slack': min_cal,
        'alpha_monotone': alpha_monotone,
        'total_3p_intervals': total_3p,
        'alphas': {str(T): float(v) for T, v in alphas.items()},
    }
    pd.DataFrame([{k: v for k, v in results.items() if not isinstance(v, dict)}]).to_csv(
        'results/exp4_metrics.csv', index=False
    )
    print("Metrics saved: results/exp4_metrics.csv")
    return results


if __name__ == '__main__':
    run_exp4()
