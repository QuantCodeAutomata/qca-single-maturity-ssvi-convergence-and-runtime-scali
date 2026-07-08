import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_exp3_exact_fit():
    from exp.exp3_multi_maturity import run_exp3
    res = run_exp3()
    assert res['max_exact_err'] < 1e-10

def test_exp3_butterfly_freedom():
    from exp.exp3_multi_maturity import run_exp3
    res = run_exp3()
    assert res['butterfly_pass']

def test_exp3_calendar_freedom():
    from exp.exp3_multi_maturity import run_exp3
    res = run_exp3()
    assert res['calendar_pass']

def test_exp3_tail_monotonicity():
    from exp.exp3_multi_maturity import run_exp3
    res = run_exp3()
    alphas = res['alpha_values']
    for j in range(len(alphas)-1):
        assert alphas[j] >= alphas[j+1] - 1e-4
