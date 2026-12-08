"""Верхняя ветвь симметричного решения за точкой поворота: старт от упорядоченного решения шестиугольника
с обнуленными нечетными корреляторами (смесь двух фаз), затем продолжение вниз по beta."""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
H = CVM([hx], T, symmetrize=True, engine="auto", verbose=False)
SETS = {"box(3,4)": [box(3, 4)], "row of 3 hexagons": [union(*[sh(hx, (k, 0)) for k in range(3)])], "disk(3)": [disk(3)]}
for name in sys.argv[1:] or list(SETS):
    t0 = time.time(); m = CVM(SETS[name], T, symmetrize=True, engine="auto", verbose=False); nn = m.pair_types[0]
    odd = m.size % 2 == 1
    def sym(beta, x):
        try:
            r = m.solve(beta, xi0=x, method="full")
            return r if (r.converged and r.residual < 1e-9 and abs(r.m) < 1e-9) else None
        except Divergence:
            return None
    print(f"\n=== {name}: {m.n_unknowns} unknowns", flush=True)
    up = None
    for beta in (0.30, 0.28, 0.27, 0.26):
        r = None
        for h in (0.3, 0.1, 0.03, 0.0):
            r = solve_ok(H, beta, h=h, m0=0.9, xi0=None if r is None else r.xi)
        x0 = m.start_from(H, r.xi); x0[odd] = 0.0
        q = sym(beta, x0)
        print(f"  start from the two-phase mixture at beta = {beta}: " + (f"<ss> = {q.xi[nn]:.5f}, beta f = {q.beta_f:.8f}, posdef {q.info['positive_definite']}" if q else "not converged")
              + f"  [{time.time()-t0:.0f}s]", flush=True)
        if q is not None:
            up = (beta, q); break
    if up is None: continue
    beta, r = up; step = 0.004
    print("  continuation downward:\n  beta        <ss>      beta f")
    while step > 1e-6 and time.time() - t0 < 170 and beta > 0.20:
        q = sym(beta - step, r.xi)
        if q is None or abs(q.xi[nn] - r.xi[nn]) > 0.03:
            step *= 0.5; continue
        beta -= step; r = q
        print(f"  {beta:.6f}  {r.xi[nn]:.6f}  {r.beta_f:.8f}", flush=True)
    print(f"  upper branch followed down to beta = {beta:.6f}")

