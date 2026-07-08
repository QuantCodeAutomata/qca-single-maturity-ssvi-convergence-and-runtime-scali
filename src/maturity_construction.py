"""MaturityConstruction: full single-maturity piecewise call-price surface.

Bundles slope estimation, interval construction (two-piece / three-piece),
and tail construction into a single object with eval_call / eval_density methods.
"""
import numpy as np
from typing import Dict, List, Optional

from src.slopes import estimate_slopes
from src.construction import two_piece_params, three_piece_params
from src.tails import left_tail_params, pl2_tail_params
from src.evaluation import (
    eval_call_single,
    eval_density_single,
    _eval_call_left_tail,
    _eval_call_right_pl2,
    _eval_interval_call,
)


class MaturityConstruction:
    """Full arbitrage-free call-price curve for one maturity.

    Parameters
    ----------
    T : float
        Maturity in years.
    r, q : float
        Risk-free rate and dividend yield.
    """

    def __init__(self, T: float, r: float, q: float) -> None:
        self.T = T
        self.r = r
        self.q = q
        self.k_nodes: Optional[np.ndarray] = None
        self.c_nodes: Optional[np.ndarray] = None
        self.s_nodes: Optional[np.ndarray] = None
        self.intervals: Optional[List[Dict]] = None
        self.left_tail: Optional[Dict] = None
        self.right_tail: Optional[Dict] = None
        self._cached_intervals: Optional[List[Dict]] = None
        self.n_three_piece: int = 0

    def build(
        self,
        k_nodes: np.ndarray,
        c_nodes: np.ndarray,
        s_k1_override: Optional[float] = None,
        s_kn_override: Optional[float] = None,
        prev_construction: Optional['MaturityConstruction'] = None,
        DeltaT: Optional[float] = None,
    ) -> None:
        """Build the full piecewise construction.

        Parameters
        ----------
        k_nodes, c_nodes : 1-D arrays
            Sorted strikes and normalized call prices.
        s_k1_override : float, optional
            Replace the Lagrange slope estimate at k1 (from left QP).
        s_kn_override : float, optional
            Replace the Lagrange slope estimate at kn (from right QP).
        prev_construction : MaturityConstruction, optional
            Previous (shorter) maturity used for calendar floor.
        DeltaT : float, optional
            T - T_prev, needed for calendar floor.
        """
        self.k_nodes = np.asarray(k_nodes, dtype=np.float64)
        self.c_nodes = np.asarray(c_nodes, dtype=np.float64)

        C0 = np.exp(-self.q * self.T)
        dC0 = -np.exp(-self.r * self.T)

        # Initial slope estimates via Algorithm 1
        s = estimate_slopes(
            self.k_nodes, self.c_nodes, C0, dC0, self.r, self.q, self.T
        )

        # Override tail slopes from QP if provided
        if s_k1_override is not None:
            s[0] = s_k1_override
        if s_kn_override is not None:
            s[-1] = s_kn_override

        self.s_nodes = s

        # Build left tail
        self.left_tail = left_tail_params(
            self.k_nodes[0], self.c_nodes[0], s[0], self.r, self.q, self.T
        )

        # Build intervals (with optional calendar floor)
        n = len(self.k_nodes)
        intervals = []
        self.n_three_piece = 0

        for i in range(n - 1):
            k_l = self.k_nodes[i]
            k_r = self.k_nodes[i + 1]
            C_kl = self.c_nodes[i]
            C_kr = self.c_nodes[i + 1]
            s_kl = s[i]
            s_kr = s[i + 1]
            Dk = k_r - k_l

            # Standard two-piece
            iv = two_piece_params(k_l, k_r, C_kl, C_kr, s_kl, s_kr)
            iv['_Dk'] = Dk

            # Apply calendar floor if previous construction is given
            if prev_construction is not None and DeltaT is not None and DeltaT > 0:
                phi = np.exp(-(self.r - self.q) * DeltaT)
                L_l = np.exp(-self.q * DeltaT) * prev_construction.eval_call(phi * k_l)
                L_r = np.exp(-self.q * DeltaT) * prev_construction.eval_call(phi * k_r)
                delta_l = C_kl - L_l
                delta_r = C_kr - L_r
                delta_min = min(delta_l, delta_r)

                A = s_kr - s_kl
                if A > 1e-15:
                    DC = C_kr - C_kl - s_kl * Dk
                    rho = DC / (A * Dk)
                    rho = float(np.clip(rho, 1e-14, 1.0 - 1e-14))

                    # Calendar floor components
                    h1_geom = rho * A / ((1 - rho) * Dk) if (1 - rho) > 1e-15 else 0.0
                    h1_slack = (
                        rho ** 2 * A ** 2 / (2 * delta_min)
                        if delta_min > 1e-15
                        else 1e30
                    )
                    h1_cal = max(h1_geom, h1_slack)

                    if iv['h'] < h1_cal - 1e-14:
                        # Try three-piece
                        iv3 = three_piece_params(k_l, k_r, C_kl, C_kr, s_kl, s_kr, h1_cal)
                        if iv3 is not None:
                            iv3['_Dk'] = Dk
                            iv = iv3
                            self.n_three_piece += 1

            intervals.append(iv)

        self.intervals = intervals
        self._cached_intervals = intervals  # already have _Dk

        # Build right tail (PL2)
        self.right_tail = pl2_tail_params(
            self.k_nodes[-1], self.c_nodes[-1], s[-1], self.r, self.T
        )
        # Store r,T in right_tail for PL3 evaluation if needed
        self.right_tail['r'] = self.r
        self.right_tail['T'] = self.T

    def eval_call(self, k: float) -> float:
        """Evaluate reconstructed call price at normalized strike k."""
        return eval_call_single(
            k,
            self.k_nodes,
            self.c_nodes,
            self.s_nodes,
            self._cached_intervals,
            self.left_tail,
            self.right_tail,
        )

    def eval_density(self, k: float) -> float:
        """Evaluate risk-neutral density f(k) = exp(r*T)*C''(k) at k."""
        return eval_density_single(
            k,
            self.k_nodes,
            self.s_nodes,
            self._cached_intervals,
            self.left_tail,
            self.right_tail,
            self.r,
            self.T,
        )

    def get_last_interval_c_second(self) -> float:
        """Return second-piece curvature c of the last interior interval.

        Used to compute D0 = exp(r*T) * c for PL3 tail construction.
        """
        if self.intervals is None:
            return 0.0
        last = self.intervals[-1]
        if last.get('type') == 'affine':
            return 0.0
        if last.get('type') == 'three_piece':
            return last.get('h3', 0.0)  # last sub-piece curvature
        return last.get('c', 0.0)
