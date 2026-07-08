"""Slope estimation for the piecewise call-price construction.

Implements Algorithm 1 from the paper: Lagrange-based derivative estimation
with boundary bootstrapping for the leftmost node, and bracket projection
to enforce no-arbitrage (monotone slope) constraints.
"""
import numpy as np


def lagrange_derivative(
    x_nodes: np.ndarray, y_nodes: np.ndarray, x_target: float
) -> float:
    """Derivative of the Lagrange interpolating polynomial at one of its nodes.

    Parameters
    ----------
    x_nodes : 1-D array
        Interpolation nodes (must contain x_target exactly).
    y_nodes : 1-D array
        Function values at x_nodes.
    x_target : float
        The node at which to evaluate p'(x_target).

    Returns
    -------
    float
        p'(x_target).
    """
    x_nodes = np.asarray(x_nodes, dtype=np.float64)
    y_nodes = np.asarray(y_nodes, dtype=np.float64)
    n = len(x_nodes)
    diffs = x_nodes - x_target
    m_idx = int(np.where(np.abs(diffs) < 1e-14)[0][0])
    result = 0.0
    for j in range(n):
        if j == m_idx:
            # l_m'(x_m) = sum_{p != m} 1/(x_m - x_p)
            coeff = sum(
                1.0 / (x_target - x_nodes[p]) for p in range(n) if p != m_idx
            )
        else:
            # l_j'(x_m) = [1/(x_j - x_m)] * prod_{p != j, p != m} (x_m-x_p)/(x_j-x_p)
            denom = x_nodes[j] - x_target
            prod = 1.0
            for p in range(n):
                if p != j and p != m_idx:
                    prod *= (x_target - x_nodes[p]) / (x_nodes[j] - x_nodes[p])
            coeff = prod / denom
        result += y_nodes[j] * coeff
    return result


def estimate_slopes(
    k_nodes: np.ndarray,
    c_nodes: np.ndarray,
    C0: float,
    dC0: float,
    r: float,
    q: float,
    T: float,
) -> np.ndarray:
    """Estimate call-price slopes at all observed nodes (Algorithm 1 + Lagrange).

    Parameters
    ----------
    k_nodes : 1-D array
        Sorted normalized strikes k = K/S0.
    c_nodes : 1-D array
        Normalized call prices c = C/S0 at each node.
    C0 : float
        Boundary value C(0) = exp(-q*T).
    dC0 : float
        Boundary slope C'(0) = -exp(-r*T).
    r, q : float
        Risk-free rate and dividend yield.
    T : float
        Maturity in years.

    Returns
    -------
    np.ndarray
        Array of slope estimates s[i] = C'(k_nodes[i]).
    """
    k = np.asarray(k_nodes, dtype=np.float64)
    c = np.asarray(c_nodes, dtype=np.float64)
    n = len(k)
    s = np.zeros(n, dtype=np.float64)
    expqT = np.exp(-q * T)
    exprT = np.exp(-r * T)

    # ------------------------------------------------------------------ k1 (index 0)
    h1_gap = k[1] - k[0]
    h2_gap = k[2] - k[1]
    bootstrap_used = h1_gap < k[0]
    k_aux = None  # auxiliary node used in bootstrap case

    if not bootstrap_used:
        # 4-point Lagrange on {0, k[0], k[1], k[2]}
        nodes_x = np.array([0.0, k[0], k[1], k[2]])
        nodes_y = np.array([C0, c[0], c[1], c[2]])
        s[0] = lagrange_derivative(nodes_x, nodes_y, k[0])
    else:
        # 3-point backward finite-difference estimate at k[0]
        s1_boot = (
            -(2 * h1_gap + h2_gap) / (h1_gap * (h1_gap + h2_gap)) * c[0]
            + (h1_gap + h2_gap) / (h1_gap * h2_gap) * c[1]
            - h1_gap / (h2_gap * (h1_gap + h2_gap)) * c[2]
        )
        # Compute auxiliary PL tail anchored at k[0]
        gamma_L_tmp = c[0] - expqT + k[0] * exprT
        delta_L_tmp = s1_boot + exprT
        if delta_L_tmp > 0 and gamma_L_tmp > 0:
            beta_L_tmp = k[0] * delta_L_tmp / gamma_L_tmp - 2
            beta_L_tmp = max(beta_L_tmp, -1 + 1e-10)
        else:
            beta_L_tmp = 0.0
        k_aux = k[0] - h1_gap
        C_aux = (
            expqT - exprT * k_aux
            + gamma_L_tmp * (k_aux / k[0]) ** (beta_L_tmp + 2)
        )
        s[0] = (c[1] - C_aux) / (2 * h1_gap)

    # Project s[0] to no-arbitrage bracket
    LB0 = (c[0] - expqT) / k[0]
    UB0 = (c[1] - c[0]) / h1_gap
    s[0] = float(np.clip(s[0], LB0, UB0))

    # ------------------------------------------------------------------ k2 (index 1)
    if bootstrap_used and k_aux is not None:
        nodes_x = np.array([k_aux, k[0], k[1], k[2]])
        nodes_y = np.array([C_aux, c[0], c[1], c[2]])
    else:
        nodes_x = np.array([0.0, k[0], k[1], k[2]])
        nodes_y = np.array([C0, c[0], c[1], c[2]])
    s[1] = lagrange_derivative(nodes_x, nodes_y, k[1])
    lb1 = (c[1] - c[0]) / (k[1] - k[0])
    ub1 = (c[2] - c[1]) / (k[2] - k[1])
    s[1] = float(np.clip(s[1], lb1, ub1))

    # ------------------------------------------------------------------ interior k3..k_{n-2}
    for i in range(2, n - 2):
        nodes_x = k[i - 2: i + 3]
        nodes_y = c[i - 2: i + 3]
        s[i] = lagrange_derivative(nodes_x, nodes_y, k[i])
        lb_i = (c[i] - c[i - 1]) / (k[i] - k[i - 1])
        ub_i = (c[i + 1] - c[i]) / (k[i + 1] - k[i])
        s[i] = float(np.clip(s[i], lb_i, ub_i))

    # ------------------------------------------------------------------ k_{n-1} (index n-2)
    if n >= 5:
        nodes_x = k[n - 4: n]
        nodes_y = c[n - 4: n]
        s[n - 2] = lagrange_derivative(nodes_x, nodes_y, k[n - 2])
    else:
        # Fallback for very small n
        nodes_x = k[max(0, n - 4): n]
        nodes_y = c[max(0, n - 4): n]
        s[n - 2] = lagrange_derivative(nodes_x, nodes_y, k[n - 2])
    lb_nm2 = (c[n - 2] - c[n - 3]) / (k[n - 2] - k[n - 3])
    ub_nm2 = (c[n - 1] - c[n - 2]) / (k[n - 1] - k[n - 2])
    s[n - 2] = float(np.clip(s[n - 2], lb_nm2, ub_nm2))

    # ------------------------------------------------------------------ k_n (index n-1)
    h1b = k[n - 2] - k[n - 3]
    h2b = k[n - 1] - k[n - 2]
    s_n = (
        h2b / (h1b * (h1b + h2b)) * c[n - 3]
        - (h1b + h2b) / (h1b * h2b) * c[n - 2]
        + (h1b + 2 * h2b) / ((h1b + h2b) * h2b) * c[n - 1]
    )
    lb_n = (c[n - 1] - c[n - 2]) / (k[n - 1] - k[n - 2])
    s[n - 1] = float(np.clip(s_n, lb_n, 0.0))

    return s
