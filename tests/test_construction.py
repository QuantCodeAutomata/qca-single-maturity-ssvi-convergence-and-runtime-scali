import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.construction import two_piece_params
from src.ssvi import ssvi_call
from src.slopes import estimate_slopes
from src.tails import left_tail_params, pl2_tail_params
from src.evaluation import eval_call

def test_two_piece_butterfly_freedom():
    k=np.linspace(0.5,1.5,50); T=1.0; r=0.03; q=0.01
    C=ssvi_call(k,T,r=r,q=q)/1.0
    s=estimate_slopes(k,C,np.exp(-q*T),-np.exp(-r*T),r,q,T)
    for i in range(len(k)-1):
        p=two_piece_params(k[i],k[i+1],C[i],C[i+1],s[i],s[i+1])
        assert p['h']>=-1e-12
        assert p['c']>=-1e-12

def test_two_piece_exact_fit_at_nodes():
    k=np.linspace(0.5,1.5,20); T=1.0; r=0.03; q=0.01
    C=ssvi_call(k,T,r=r,q=q)/1.0
    s=estimate_slopes(k,C,np.exp(-q*T),-np.exp(-r*T),r,q,T)
    intervals=[two_piece_params(k[i],k[i+1],C[i],C[i+1],s[i],s[i+1]) for i in range(len(k)-1)]
    lt=left_tail_params(k[0],C[0],s[0],r,q,T)
    rt=pl2_tail_params(k[-1],C[-1],s[-1],r,T)
    C_rec=eval_call(k,k,C,s,intervals,lt,rt)
    assert np.max(np.abs(C_rec-C)) < 1e-10

def test_tail_pl2_alpha_greater_2():
    k=np.linspace(0.5,1.5,50); T=1.0; r=0.03; q=0.01
    C=ssvi_call(k,T,r=r,q=q)/1.0
    s=estimate_slopes(k,C,np.exp(-q*T),-np.exp(-r*T),r,q,T)
    rt=pl2_tail_params(k[-1],C[-1],s[-1],r,T)
    assert rt['alpha'] > 2

def test_tail_left_beta_L_greater_minus1():
    k=np.linspace(0.5,1.5,50); T=1.0; r=0.03; q=0.01
    C=ssvi_call(k,T,r=r,q=q)/1.0
    s=estimate_slopes(k,C,np.exp(-q*T),-np.exp(-r*T),r,q,T)
    lt=left_tail_params(k[0],C[0],s[0],r,q,T)
    assert lt['valid']
    assert lt['beta_L'] > -1
