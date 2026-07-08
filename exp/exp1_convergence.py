"""Experiment 1: Single-Maturity SSVI Convergence and Runtime Scaling.

Tests off-grid reconstruction accuracy as n increases from 5 to 200 and
validates O(n) runtime complexity for the two-piece piecewise construction.
Ground truth: SSVI Power-Law call prices with T=1, eta=2, gamma=0.2, rho=0.5.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import timeit
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.ssvi import ssvi_call
from src.slopes import estimate_slopes
from src.construction import two_piece_params
from src.tails import left_tail_params, pl2_tail_params
from src.evaluation import eval_call

# ─── SSVI parameters ────────────────────────────────────────────────────────
ETA = 2.0
GAMMA = 0.2
RHO = 0.5
R = 0.03
Q = 0.01
S0 = 1.0
T = 1.0

# ─── Off-grid evaluation points ─────────────────────────────────────────────
# 1000 points strictly inside [0.5, 1.5], avoiding endpoints
OFF_GRID_BASE = np.linspace(0.5, 1.5, 1002)[1:-1]  # 1000 interior points


def run_single_construction(k_input: np.ndarray, C_input: np.ndarray, r: float, q: float, t: float):
    """Run one complete construction pass and return all components."""
    C0 = np.exp(-q * t)
    dC0 = -np.exp(-r * t)
    s = estimate_slopes(k_input, C_input, C0, dC0, r, q, t)
    intervals = [
        two_piece_params(k_input[i], k_input[i + 1], C_input[i], C_input[i + 1], s[i], s[i + 1])
        for i in range(len(k_input) - 1)
    ]
    left_t = left_tail_params(k_input[0], C_input[0], s[0], r, q, t)
    right_t = pl2_tail_params(k_input[-1], C_input[-1], s[-1], r, t)
    return s, intervals, left_t, right_t


def run_exp1() -> dict:
    """Run Experiment 1: convergence and runtime scaling.

    Returns
    -------
    dict
        Keyed by n, each value is a result dict with eps_avg, eps_max,
        runtime_ms, exact_fit_maxerr, butterfly_pass, alpha_right, beta_L_left.
    """
    os.makedirs('results', exist_ok=True)
    n_vals = [5, 10, 20, 50, 100, 200]
    results = {}

    print(f"\n{'n':>6} {'eps_avg':>12} {'eps_max':>12} {'runtime_ms':>12} "
          f"{'exact_err':>12} {'butterfly':>10} {'alpha_R':>10} {'beta_L':>10}")
    print('-' * 90)

    for n in n_vals:
        k_input = np.linspace(0.5, 1.5, n)
        C_input = ssvi_call(k_input * S0, T, eta=ETA, gamma=GAMMA, rho=RHO, r=R, q=Q, S0=S0) / S0

        # Full construction
        s, intervals, left_t, right_t = run_single_construction(k_input, C_input, R, Q, T)

        # ── Off-grid accuracy ─────────────────────────────────────────────
        # Filter out grid points that exactly match input (robustness)
        off_grid = OFF_GRID_BASE.copy()
        min_dist = np.min(np.abs(off_grid[:, None] - k_input[None, :]), axis=1)
        off_grid = off_grid[min_dist > 1e-12]

        C_rec = eval_call(off_grid, k_input, C_input, s, intervals, left_t, right_t)
        C_truth = ssvi_call(off_grid * S0, T, eta=ETA, gamma=GAMMA, rho=RHO, r=R, q=Q, S0=S0) / S0
        eps_rel = np.abs(C_rec - C_truth) / np.maximum(C_truth, 1e-10)
        eps_avg = float(np.mean(eps_rel))
        eps_max = float(np.max(eps_rel))

        # ── Timing (100 independent runs) ─────────────────────────────────
        times = timeit.repeat(
            stmt=lambda: run_single_construction(k_input, C_input, R, Q, T),
            number=1,
            repeat=100,
        )
        runtime_ms = float(np.mean(times) * 1000)

        # ── Exact fit at input strikes ─────────────────────────────────────
        C_rec_in = eval_call(k_input, k_input, C_input, s, intervals, left_t, right_t)
        exact_err = float(np.max(np.abs(C_rec_in - C_input)))

        # ── Butterfly freedom ─────────────────────────────────────────────
        butterfly_pass = all(iv.get('h', 0.0) >= -1e-12 and iv.get('c', 0.0) >= -1e-12
                             for iv in intervals)

        # ── Tail validity ─────────────────────────────────────────────────
        alpha_right = float(right_t['alpha'])
        beta_L_left = float(left_t.get('beta_L', -99.0)) if left_t.get('valid', False) else -99.0

        results[n] = {
            'eps_avg': eps_avg,
            'eps_max': eps_max,
            'runtime_ms': runtime_ms,
            'exact_fit_maxerr': exact_err,
            'butterfly_pass': butterfly_pass,
            'alpha_right': alpha_right,
            'beta_L_left': beta_L_left,
        }

        print(f"{n:>6} {eps_avg:>12.3e} {eps_max:>12.3e} {runtime_ms:>12.3f} "
              f"{exact_err:>12.3e} {str(butterfly_pass):>10} {alpha_right:>10.4f} {beta_L_left:>10.4f}")

    # ── Save CSV table ─────────────────────────────────────────────────────
    df = pd.DataFrame([{'n': n, **results[n]} for n in n_vals])
    df.to_csv('results/exp1_table.csv', index=False)
    print(f"\nTable saved to results/exp1_table.csv")

    # ── Convergence plot (eps_max vs n, log-log) ───────────────────────────
    eps_max_vals = [results[n]['eps_max'] for n in n_vals]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(n_vals, eps_max_vals, 'bo-', linewidth=2, markersize=7, label='Max relative error')
    # Reference line slope −4
    ref_x = np.array([n_vals[0], n_vals[-1]], dtype=float)
    ref_y = eps_max_vals[0] * (ref_x / n_vals[0]) ** (-4)
    ax.loglog(ref_x, ref_y, 'r--', linewidth=1.5, label='Slope −4 reference')
    ax.set_xlabel('n (number of input strikes)', fontsize=12)
    ax.set_ylabel('Max off-grid relative error', fontsize=12)
    ax.set_title('Exp 1: Convergence of Piecewise Call Construction', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig('results/exp1_convergence.png', dpi=150)
    plt.close(fig)

    # ── Runtime plot (runtime_ms vs n, log-log) ────────────────────────────
    runtime_vals = [results[n]['runtime_ms'] for n in n_vals]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(n_vals, runtime_vals, 'go-', linewidth=2, markersize=7, label='Mean runtime (ms)')
    ref_y2 = runtime_vals[0] * np.array(n_vals, dtype=float) / n_vals[0]
    ax.loglog(n_vals, ref_y2, 'r--', linewidth=1.5, label='O(n) reference')
    ax.set_xlabel('n (number of input strikes)', fontsize=12)
    ax.set_ylabel('Mean runtime per fit (ms)', fontsize=12)
    ax.set_title('Exp 1: Runtime Scaling — O(n) Validation', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig('results/exp1_runtime.png', dpi=150)
    plt.close(fig)

    print("Plots saved: results/exp1_convergence.png, results/exp1_runtime.png")
    return results


if __name__ == '__main__':
    run_exp1()
