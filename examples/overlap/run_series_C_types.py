"""Strips 2 x n in one orientation: types by the symmetry of the construction (D2: reflections in the axes,
the series C of Kikuchi and Brush as written) against types by the full lattice group (D4), which in addition
sets the nearest-neighbour correlations along and across the strip equal (the convention of the other examples).
Usage: python run_series_C_types.py [nmax]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import time, math
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, critical_point, solve_along, exact
KS = exact.BETA_C_2D
NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 8
print("  n   group  unknowns  K_c           m(K*)       <ss> along   <ss> across   beta f(0.30)", flush=True)
for n in range(2, NMAX + 1):
    for grp in ("D4", "D2"):
        t = time.time()
        M = CVM([rect(2, n)], Lattice(2, grp), engine="auto", verbose=False)
        kc, info = critical_point(M, 0.38, step=0.01, tol=1e-10, verbose=False)
        r30 = solve_ok(M, 0.30, verbose=False)
        lv = solve_along(Lattice(2, grp), KS, basics=[rect(2, n)], engine="auto", ordered=True, verbose=False)
        r = lv[-1][1]
        cells = M.basics[0]; a = max(c[0] for c in cells) + 1; b = max(c[1] for c in cells) + 1
        long_bond = [(0, 0), (0, 1)] if b > a else [(0, 0), (1, 0)]; short_bond = [(0, 0), (1, 0)] if b > a else [(0, 0), (0, 1)]
        if r is None: print(f" {n:2d}   {grp}   {M.n_unknowns:7d}   {kc:.9f}   no ordered solution"); continue
        print(f" {n:2d}   {grp}   {M.n_unknowns:7d}   {kc:.9f}   {abs(r.m):.7f}   {r.xi[M.type_of(long_bond)]:.7f}    {r.xi[M.type_of(short_bond)]:.7f}    {r30.beta_f:.10f}   ({time.time()-t:.0f} s)", flush=True)
