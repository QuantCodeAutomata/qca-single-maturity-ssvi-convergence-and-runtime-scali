# SSVI Arbitrage-Free Call Price Construction Repository

## Repository Structure
- src/: Core modules (ssvi.py, slopes.py, construction.py, tails.py, evaluation.py, qp_solver.py, maturity_construction.py)
- exp/: Experiment scripts (exp1-4)
- tests/: pytest unit and integration tests
- data/: Data generation utilities
- results/: Output artifacts

## Key Implementation Details
- SSVI Power-Law: theta=0.4*T, phi=eta/theta^gamma
- Two-piece construction: piecewise-constant curvature with cases based on r_ratio = DC/(A*Dk)
- Slope estimation: Algorithm 1 (bootstrap if h1_gap < k1, Lagrange otherwise)
- Calendar floor: h1_cal = max(h1_geom, h1_slack) for multi-maturity
- Left tail: power-law C(k)=exp(-qT)-exp(-rT)*k+gamma_L*(k/k1)^(beta_L+2)
- Right tail PL2: C(K)=C_kn*(kn/K)^(alpha-2), requires alpha>2
- Right tail PL3: density-continuous extension, requires D0*Pi > lambda^2

## Running Tests
```bash
cd /workspace/project && python -m pytest tests/ -v
```

## Notes
- Exp 4 uses synthetic SPX-like SSVI data (OptionMetrics not available)
- All src functions use numpy float64
- QP solved via scipy SLSQP
