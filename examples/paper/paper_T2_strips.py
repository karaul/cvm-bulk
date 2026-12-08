"""Table T2: strips 2xn on the square lattice at the EXACT critical point K* (ordered branch).
For n = 2..N: magnetization xi_1 = m, deviations of the nearest-neighbour and diagonal correlators
from the exact values sqrt(2)/2 and 2/pi.  Chain 2x2 -> ... -> 2xN (solve_along), every level converged.
Usage: python paper_T2_strips.py [N] [engine] [outdir]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import os, sys, json, time, math
import numpy as np
from cvm_bulk import Lattice, rect, solve_along, exact

N = int(sys.argv[1]) if len(sys.argv) > 1 else 9
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
os.makedirs(OUT, exist_ok=True)
KS = exact.BETA_C_2D
NN_EXACT, DIAG_EXACT = math.sqrt(2) / 2, 2 / math.pi
t0 = time.time()
levels = solve_along(Lattice(2, "D4"), KS, basics=[rect(2, N)], engine=ENGINE, ordered=True, verbose=True)
rows = []
print(f"\nstrips 2xn at exact K* = {KS:.9f}, ordered branch; exact <ss>_nn = {NN_EXACT:.9f}, <ss>_diag = {DIAG_EXACT:.9f}")
print("  n  unknowns   m = xi_1      xi_nn        d_nn = xi_nn-exact   xi_diag      d_diag       beta f           max|R|   kernel")
for model, r in levels:
    if r is None:
        print("  level not converged; chain stopped"); break
    n = max(c[1] for c in model.basics[0]) + 1
    nn = float(r.xi[model.type_of([(0, 0), (0, 1)])]); dg = float(r.xi[model.type_of([(0, 0), (1, 1)])])
    row = dict(n=n, unknowns=model.n_unknowns, m=abs(r.m), xi_nn=nn, d_nn=nn - NN_EXACT, xi_diag=dg, d_diag=dg - DIAG_EXACT,
               beta_f=r.beta_f, residual=r.residual, kernel=model.kernel.name)
    rows.append(row)
    print(f" {n:2d}  {model.n_unknowns:8d}  {row['m']:.8f}   {nn:.8f}   {row['d_nn']:+.6e}       {dg:.8f}   {row['d_diag']:+.6e}  "
          f"{r.beta_f:.10f}   {r.residual:.0e}   {row['kernel']}", flush=True)
    json.dump(rows, open(os.path.join(OUT, f"out_T2_strips_N{N}.json"), "w"), indent=1)
print(f"total {time.time() - t0:.0f} s")
