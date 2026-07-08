import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ssvi import ssvi_call
from src.slopes import estimate_slopes, lagrange_derivative

def test_lagrange_derivative_polynomial():
    x = np.array([0.5, 1.0, 1.5, 2.0])
    y = x**3
    deriv = lagrange_derivative(x, y, 1.0)
    assert abs(deriv - 3.0) < 1e-8, f'Expected 3.0, got {deriv}'

def test_lagrange_derivative_linear():
    x = np.array([0.0, 1.0, 2.0])
    y = 2.0 * x + 1
    for xi in x:
        d = lagrange_derivative(x, y, xi)
        assert abs(d - 2.0) < 1e-12

def test_slopes_no_arbitrage_bracket():
    k = np.linspace(0.5, 1.5, 20)
    T=1.0; r=0.03; q=0.01
    C = ssvi_call(k, T, r=r, q=q) / 1.0
    C0=np.exp(-q*T); dC0=-np.exp(-r*T)
    s = estimate_slopes(k, C, C0, dC0, r, q, T)
    for i in range(len(k)-1):
        chord = (C[i+1]-C[i])/(k[i+1]-k[i])
        assert s[i] <= chord + 1e-10

def test_slopes_length():
    k = np.linspace(0.5, 1.5, 50)
    T=1.0; r=0.03; q=0.01
    C = ssvi_call(k, T, r=r, q=q)
    C0=np.exp(-q*T); dC0=-np.exp(-r*T)
    s = estimate_slopes(k, C, C0, dC0, r, q, T)
    assert len(s) == len(k)

def test_slopes_edge_case_n5():
    k = np.linspace(0.5, 1.5, 5)
    T=1.0; r=0.03; q=0.01
    C = ssvi_call(k, T, r=r, q=q)
    C0=np.exp(-q*T); dC0=-np.exp(-r*T)
    s = estimate_slopes(k, C, C0, dC0, r, q, T)
    assert len(s) == 5
    assert all(np.isfinite(s))
