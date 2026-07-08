import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ssvi import ssvi_call

def test_ssvi_call_atm_positive():
    C = ssvi_call(1.0, 1.0)
    assert C > 0

def test_ssvi_call_deep_itm():
    S0=1.0; K=0.5; T=1.0; r=0.03; q=0.01
    C = ssvi_call(K, T, r=r, q=q, S0=S0)
    intrinsic = max(0, np.exp(-q*T)*S0 - K*np.exp(-r*T))
    assert C >= intrinsic - 1e-10

def test_ssvi_call_array_input():
    K = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    C = ssvi_call(K, 1.0)
    assert C.shape == (5,)
    assert np.all(C >= 0)
    assert np.all(np.diff(C) <= 1e-10)

def test_ssvi_call_monotone_decreasing():
    K = np.linspace(0.5, 1.5, 50)
    C = ssvi_call(K, 1.0)
    assert np.all(np.diff(C) <= 1e-10)

def test_ssvi_call_convex():
    K = np.linspace(0.5, 1.5, 200)
    C = ssvi_call(K, 1.0)
    d2C = np.diff(np.diff(C))
    assert np.all(d2C >= -1e-10)

def test_ssvi_call_boundary():
    # K_small[1]=0.001 < K_small[0]=0.01 → lower strike gives higher call price
    T=1.0; q=0.01; r=0.03; S0=1.0
    C_boundary = np.exp(-q*T)  # limiting value as K→0
    K_small = np.array([0.01, 0.001])
    C = ssvi_call(K_small, T, r=r, q=q, S0=S0)
    assert C[1] > C[0]                          # lower strike → higher call
    assert abs(C[1] - C_boundary) < 0.01        # K=0.001 ≈ boundary
