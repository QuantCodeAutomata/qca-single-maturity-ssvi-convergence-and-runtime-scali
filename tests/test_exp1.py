import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_exp1_convergence():
    from exp.exp1_convergence import run_exp1
    results = run_exp1()
    n_vals = [5, 10, 20, 50, 100, 200]
    for i in range(len(n_vals)-1):
        assert results[n_vals[i]]['eps_max'] > results[n_vals[i+1]]['eps_max']

def test_exp1_exact_fit():
    from exp.exp1_convergence import run_exp1
    results = run_exp1()
    for n, res in results.items():
        assert res['exact_fit_maxerr'] < 1e-10, f'n={n}: exact err={res["exact_fit_maxerr"]}'

def test_exp1_butterfly_freedom():
    from exp.exp1_convergence import run_exp1
    results = run_exp1()
    for n, res in results.items():
        assert res['butterfly_pass'], f'n={n}: butterfly failed'

def test_exp1_tail_validity():
    from exp.exp1_convergence import run_exp1
    results = run_exp1()
    for n, res in results.items():
        assert res['alpha_right'] > 2
        if res.get('beta_L_left') is not None and res['beta_L_left'] != -99:
            assert res['beta_L_left'] > -1
