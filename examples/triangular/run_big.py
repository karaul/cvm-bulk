"""Большие кластеры семейства шестиугольника: только критическая точка (метод Ньютона-Крылова, ядро на C)."""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular"); EX = exact.BETA_C_TRIANGULAR
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
SETS = {"disk(4)": [disk(4)], "6 hexagons (triangle)": [union(*[sh(hx, t) for t in ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2))])]}
for name in sys.argv[1:]:
    t0 = time.time(); m = CVM(SETS[name], T, symmetrize=True, engine="auto", verbose=False)
    print(f"\n=== {name}: basics {len(m.basics)}, unknowns {m.n_unknowns}, engine {m.engine}, sum rules {T.sum_rules(m.basics)['got']}, tables {time.time()-t0:.1f}s", flush=True)
    print("  entropy: " + "  ".join(f"{a:+d}x{k} S[{len(c)}]" for c, a, k, _ in T.classes(m.basics)), flush=True)
    x = None; prev = None; zero = None
    for beta in (0.20, 0.23, 0.25, 0.26, 0.265, 0.268, 0.270, 0.272, 0.274, 0.276, 0.280):
        r = solve_ok(m, beta, m_fixed=1e-4, xi0=x)
        if r is None:
            print(f"  {beta:.3f}  no solution  [{time.time()-t0:.0f}s]", flush=True); break
        x = r.xi; print(f"  {beta:.3f}  <ss> = {r.xi[m.pair_types[0]]:.5f}  h/m = {r.h/1e-4:+.6f}  CG {r.n_cg}  [{time.time()-t0:.0f}s]", flush=True)
        if prev and prev[1] > 0 > r.h:
            zero = (prev[0], beta, prev[2]); break
        prev = (beta, r.h, r.xi)
    if zero is None:
        print("  no sign change found"); continue
    lo, hi, xlo = zero
    while hi - lo > 2e-7:
        mid = 0.5 * (lo + hi); r = solve_ok(m, mid, m_fixed=1e-4, xi0=xlo)
        if r is None:
            print(f"  bisection: no solution at {mid:.8f}"); break
        if r.h > 0: lo, xlo = mid, r.xi
        else: hi = mid
    bc = 0.5 * (lo + hi)
    print(f"  beta_c = {bc:.7f}  ({100*(bc-EX)/EX:+.3f}% of exact), bracket {hi-lo:.0e}  [{time.time()-t0:.0f}s]", flush=True)

