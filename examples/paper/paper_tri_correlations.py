"""Triangular lattice at the exact critical point (beta J)_c = ln(3)/4: pair correlations of the strips 2 x n
(one orientation, group C2, ordered solution at h = 0) against the exact values of K. Kano,
Prog. Theor. Phys. 35, 1 (1966): 2/3 (nearest neighbours), 8/3 (sqrt(3)/pi - 1/3) = 0.581321 (distance sqrt 3),
16/9 - 12/pi^2 = 0.561924 (distance 2).  The deviation decreases as A/n, as on the square lattice.
Usage: python paper_tri_correlations.py [nmax]   (default 8; 2 x 8 has 24718 unknowns)"""
import math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import Lattice, rect, default_trajectory, solve_along

NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 8
BC = 0.25 * math.log(3.0)
EXACT = {"nn": 2.0 / 3.0, "sqrt3": 8.0 / 3.0 * (math.sqrt(3.0) / math.pi - 1.0 / 3.0), "2": 16.0 / 9.0 - 12.0 / math.pi ** 2}
# the strip rect(2, n) runs along y: sites (x, y), x = 0, 1; the six neighbours of a site are +-(1,0), +-(0,1), +-(1,1)
PAIRS = {"nn": [(0, 0), (0, 1)], "nn across": [(0, 0), (1, 0)], "sqrt3": [(0, 1), (1, 0)], "2": [(0, 0), (0, 2)]}
T2 = Lattice(2, "C2", kind="triangular")
print(f"(beta J)_c = {BC:.9f}; exact <ss>: " + ", ".join(f"{k}: {v:.6f}" for k, v in EXACT.items()))
print(f"{'strip':>6} {'unknowns':>8} {'m':>9} {'beta f':>13} {'nn':>9} {'nn across':>9} {'sqrt3':>9} {'2':>9}   n*(xi - exact): nn, sqrt3, 2")
rows = {}
for n in range(2, NMAX + 1):
    t0 = time.time()
    out = solve_along(T2, BC, trajectory=default_trajectory([rect(2, n)], T2), engine="auto", ordered=True, verbose=False)
    M, r = out[-1]
    if r is None:
        print(f"2x{n}: chain stopped at level {len(out)}"); break
    v = {}
    cells = set(rect(2, n))
    for k, p in PAIRS.items():                       # a pair that does not fit into the strip has no type
        v[k] = float(r.xi[M.type_of(p)]) if set(p) <= cells else float("nan")
    rows[n] = v
    prod = ", ".join(f"{n * (v[k] - EXACT[k]):.4f}" for k in ("nn", "sqrt3", "2"))
    print(f"{'2x' + str(n):>6} {M.n_unknowns:8d} {abs(r.m):9.6f} {r.beta_f:13.9f} {v['nn']:9.6f} {v['nn across']:9.6f} {v['sqrt3']:9.6f} {v['2']:9.6f}   {prod}"
          f"   [max|R| = {r.residual:.0e}, {time.time() - t0:.0f} s]", flush=True)
if NMAX in rows and NMAX - 1 in rows:
    a, b = rows[NMAX], rows[NMAX - 1]
    print(f"two-point extrapolation {NMAX} xi({NMAX}) - {NMAX - 1} xi({NMAX - 1}): " +
          ", ".join(f"{k}: {NMAX * a[k] - (NMAX - 1) * b[k]:.6f} (exact {EXACT[k]:.6f})" for k in ("nn", "sqrt3", "2")))
