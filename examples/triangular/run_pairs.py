"""Параллелограмм 2x3 и треугольник со стороной 3 вместе (и сравнение с соседними наборами)."""
import sys, math, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
EX = exact.BETA_C_TRIANGULAR
sets = [("2x3 + tri(3)", [rect(2, 3), tri(3)]), ("hexagon", [hexagon()]), ("2x3 + hexagon", [rect(2, 3), hexagon()]),
        ("tri(3) + hexagon", [tri(3), hexagon()]), ("2x3 + tri(3) + hexagon", [rect(2, 3), tri(3), hexagon()])]
for name, b in sets:
    m = CVM(b, T, symmetrize=True, engine="auto", verbose=False)
    print(f"\n{name}: basics {len(m.basics)}, unknowns {m.n_unknowns}, engine {m.engine}, sum rules {T.sum_rules(m.basics)['got']}")
    print("  entropy:", "  ".join(f"{a:+d}x{n} S[{len(c)}: {to_tikz(c)}]" for c, a, n, _ in T.classes(m.basics)))
    bc, info = critical_point(m, 0.15, step=0.01, verbose=False)
    if bc is None:
        print("  no critical point:", info); continue
    lo = solve_ok(m, bc - 1e-3, m_fixed=1e-4); hi = solve_ok(m, bc + 1e-3, m_fixed=1e-4)
    genuine = lo is not None and hi is not None and lo.h > 0 > hi.h
    print(f"  beta_c = {bc:.9f}  ({100*(bc-EX)/EX:+.2f}% of exact); solutions on both sides, h changes sign: {genuine}")
    for beta in (0.20, 0.25):
        r = solve_ok(m, beta)
        print(f"  beta {beta}: symmetric " + (f"beta f = {r.beta_f:.10f}, <ss> = {r.xi[m.pair_types[0]]:.8f}" if r else "no solution"))
    for beta in (0.28, 0.30, 0.35):
        r = None
        for h in (0.3, 0.1, 0.03, 0.0):
            r = solve_ok(m, beta, h=h, m0=0.9, xi0=None if r is None else r.xi)
            if r is None: break
        print(f"  beta {beta}: ordered " + (f"m = {r.m:.8f} (exact {exact.magnetization_triangular(beta):.8f}), beta f = {r.beta_f:.10f}" if r else "no solution"))
    full = m.solve(bc - 0.005, method="full")
    print(f"  full Newton at beta_c - 0.005: converged {full.converged}, positive definite {full.info['positive_definite']}")

