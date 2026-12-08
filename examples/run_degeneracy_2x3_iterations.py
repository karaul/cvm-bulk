"""Полоса 2x3: сходятся ли итерации простого метода Ньютона за точкой beta_g/beta_c = 1.31 рис. 4б.

Метод Ньютона с полным якобианом при фиксированной намагниченности; шаг делится пополам только
при неположительных вероятностях. Проверяется: (А) холодный старт при разных beta; (Б) продолжение
по beta с шагом 0.05, 0.02, 0.01 при допуске по невязке 1e-10; (В) где итерации перестают сходиться
в зависимости от допуска (уровень округления невязки растет, когда наименьшая вероятность падает).
Запуск: python3 run_degeneracy_2x3_iterations.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.linalg import solve
from cvm_bulk import *
SQ=Lattice(2,"D4"); n=3; KC=0.420842344
M=CVM([rect(2,n)],SQ,engine="auto",verbose=False); T=M.ntypes
def jac(th):
    J=np.empty((T,T)); e=np.zeros(T)
    for k in range(T): e[k]=1; J[:,k]=M.kernel.jvp(th,e); e[k]=0
    return J[2:,2:]
def newton(beta,m,xi0,maxit=200,damp=True):
    """простой метод Ньютона; шаг делится пополам только при неположительных вероятностях"""
    xi=np.array(xi0,float); xi[0]=1; xi[1]=m; bare=M.bare(beta,0.0); hist=[]
    ev=M.kernel.forward(xi,bare)
    if ev is None: return "start not positive",hist
    for it in range(maxit):
        th,G,F,mn=ev; res=abs(G[2:]).max(); hist.append(res)
        if res<1e-10: return "converged in %d"%it,hist
        d=solve(jac(th),-G[2:]); lam=1.0
        while True:
            tr=xi.copy(); tr[2:]+=lam*d; ev=M.kernel.forward(tr,bare)
            if ev is not None: break
            lam/=2
            if lam<1e-12: return "step -> 0 at it %d (res %.1e)"%(it,res),hist
        xi=tr
    return "no convergence in %d its: last residuals %s"%(maxit," ".join("%.1e"%r for r in hist[-6:])),hist
for m in (0.0,0.4):
    print("2x3, m = %.1f"%m)
    # A: холодный старт (некоррелированное состояние) при разных beta
    for b in (0.45,0.50,0.53,0.54,0.55,0.56,0.58,0.60):
        s,h=newton(b,m,M.cold_start(m)); print("  cold start        beta=%.3f (%.3f Kc): %s"%(b,b/KC,s))
    # B: старт с решения при меньшей beta, шаг dbeta
    for db in (0.05,0.02,0.01):
        r=M.solve(0.45,m_fixed=m,verbose=False); xi=r.xi; b=0.45; out=[]
        while b<0.64:
            b+=db; s,h=newton(b,m,xi)
            out.append("%.2f:%s"%(b,"ok(%s)"%s.split()[-1] if s.startswith("conv") else "FAIL"))
            if s.startswith("conv"):
                xi=M.solve(b,m_fixed=m,xi0=xi,verbose=False).xi
            else:
                print("  continuation db=%.2f: fails at beta=%.3f (%.3f Kc): %s"%(db,b,b/KC,s)); break
        else: print("  continuation db=%.2f: converges everywhere up to %.2f; iterations: %s"%(db,b," ".join(o.split(':')[1] for o in out)))
print("\nгде итерации перестают сходиться в зависимости от допуска по невязке (2x3, продолжение с шагом 0.002)")
def newton_tol(beta,m,xi0,tol,maxit=60):
    xi=np.array(xi0,float); xi[0]=1; xi[1]=m; bare=M.bare(beta,0.0)
    ev=M.kernel.forward(xi,bare)
    for it in range(maxit):
        th,G,F,mn=ev; res=abs(G[2:]).max()
        if res<tol: return xi,mn,res
        d=solve(jac(th),-G[2:]); lam=1.0
        while True:
            tr=xi.copy(); tr[2:]+=lam*d; ev=M.kernel.forward(tr,bare)
            if ev is not None: break
            lam/=2
            if lam<1e-12: return None,mn,res
        xi=tr
    return None,mn,res
print("  допуск   " + "  ".join("m=%.1f"%m for m in (0.0,0.2,0.4,0.6,0.8)) + "   (beta/Kc первого отказа; в скобках наименьшая вероятность там)")
for tol in (1e-10,1e-11,1e-12,1e-13,1e-14):
    row=[]
    for m in (0.0,0.2,0.4,0.6,0.8):
        xi=M.solve(0.44,m_fixed=m,verbose=False).xi; b=0.44; fail=None
        while b<0.70:
            b+=0.002; x,mn,res=newton_tol(b,m,xi,tol)
            if x is None: fail=(b,mn); break
            xi=x
        row.append("%.3f (%.0e)"%(fail[0]/KC,fail[1]) if fail else ">1.66        ")
    print("  %.0e   "%tol+"  ".join(row))
