"""Цепочка полос 2x2 -> 2x3 -> ... -> 2xN: решение каждой полосы переносится на следующую через
эффективные поля (CVM.start_from). Запуск: python3 run_chain_strips.py [beta J] [N] [engine]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import *
SQ = Lattice(2, "D4"); K = float(sys.argv[1]) if len(sys.argv) > 1 else 0.50
N = int(sys.argv[2]) if len(sys.argv) > 2 else 9; E = sys.argv[3] if len(sys.argv) > 3 else "auto"
prev = None; xi = None
print(f"strips 2xn, beta J = {K}, h = 0; exact magnetization {exact.magnetization_2d(K):.8f}")
for n in range(2, N + 1):
    t0 = time.time(); m = CVM([rect(2, n)], SQ, engine=E); tt = time.time() - t0
    if prev is None:
        r = None
        for hh in (0.3, 0.1, 0.03, 0.0): r = solve_ok(m, K, h=hh, xi0=None if r is None else r.xi, m0=0.8)
        line = "start: field descent"
    else:
        t1 = time.time(); x0 = m.start_from(prev, xi); ts = time.time() - t1
        r = solve_ok(m, K, xi0=x0, res_ok=1e-7)
        line = f"chain start m = {x0[1]:.7f}, admixture {m.start_mix:.1e}, |xi0 - xi|max = {np.abs(x0 - r.xi).max():.1e}"
    cold = None
    if n <= 8:
        try:
            c = m.solve(K, m0=0.9); cold = (c.iterations, c.n_cg) if abs(abs(c.m) - abs(r.m)) < 1e-6 else "other branch"
        except Exception as e: cold = "failed"
    print(f"2x{n}: unknowns {m.n_unknowns}, m = {abs(r.m):.8f}, beta f = {r.beta_f:.10f}; {line}; Newton {r.iterations}, CG {r.n_cg}, max|R| {r.residual:.0e}; cold start (Newton, CG): {cold}; {time.time()-t0:.1f} s", flush=True)
    prev, xi = m, r.xi
