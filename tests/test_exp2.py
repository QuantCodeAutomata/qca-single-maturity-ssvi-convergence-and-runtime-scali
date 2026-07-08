import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_exp2_pl3_density_continuity():
    from exp.exp2_pl2_pl3 import run_exp2
    res = run_exp2()
    assert abs(res['jump_PL3']) < 1e-8

def test_exp2_pl2_density_jump_significant():
    from exp.exp2_pl2_pl3 import run_exp2
    res = run_exp2()
    assert abs(res['jump_PL2']) > 0.01

def test_exp2_alpha_greater_2():
    from exp.exp2_pl2_pl3 import run_exp2
    res = run_exp2()
    assert res['alpha_PL2'] > 2
    assert res['alpha_PL3'] > 2

def test_exp2_boundary_matching():
    from exp.exp2_pl2_pl3 import run_exp2
    res = run_exp2()
    assert res['price_err_PL2'] < 1e-12
    assert res['price_err_PL3'] < 1e-12
    assert res['slope_err_PL2'] < 1e-10
    assert res['slope_err_PL3'] < 1e-10

def test_exp2_pl3_condition():
    from exp.exp2_pl2_pl3 import run_exp2
    res = run_exp2()
    assert res['pl3_condition_holds']
