"""Упорядоченная ветвь (h = 0) у кластеров с точкой поворота симметричного решения: старт от разложения
решения треугольника, продолжение вниз по beta; сравнение свободных энергий с симметричной ветвью."""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
SETS = {"box(3,4)": [box(3, 4)], "row of 3 hexagons": [union(*[sh(hx, (k, 0)) for k in range(3)])], "disk(3)": [disk(3)], "box(3,3)": [box(3, 3)]}
for name in sys.argv[1:] or list(SETS):
    t0 = time.time(); m = CVM(SETS[name], T, symmetrize=True, engine="auto", verbose=False); nn = m.pair_types[0]
    def run(beta, x, **kw):
        try:
            r = m.solve(beta, xi0=x, method="full", **kw)
            return r if (r.converged and r.residual < 1e-9) else None
        except Divergence:
            return None
    print(f"\n=== {name}: {m.n_unknowns} unknowns", flush=True)
    top = None
    for beta in (0.30, 0.28):
        try:
            q = m.solve(beta, m0=0.9, start="plaquette", method="full"); q = q if q.converged and q.residual < 1e-9 else None
        except Divergence:
            q = None
        print(f"  ordered, triangle spread, beta = {beta}: " + (f"m = {q.m:.6f}, beta f = {q.beta_f:.8f}, posdef {q.info['positive_definite']}" if q else "not converged"), flush=True)
        if q is not None and top is None: top = (beta, q)
    if top is None: continue
    # симметричная ветвь снизу
    symf = {}; x = None
    for b in np.round(np.arange(0.200, 0.2801, 0.002), 4):
        s = run(float(b), x)
        if s is None or abs(s.m) > 1e-9: break
        x = s.xi; symf[float(b)] = s.beta_f
    beta, r = top; step = 0.002
    print("  ordered branch going down:\n  beta      m         <ss>      beta f        beta f (symmetric)  f_ord - f_sym")
    while step > 2e-6 and time.time() - t0 < 180 and beta > 0.21:
        q = run(round(beta - step, 7), r.xi)
        if q is None or abs(q.m) < 1e-6 or abs(q.m - r.m) > 0.08:
            step *= 0.5; continue
        beta = round(beta - step, 7); r = q; fs = symf.get(round(beta, 4))
        if step == 0.002 or True:
            print(f"  {beta:.6f}  {r.m:.6f}  {r.xi[nn]:.6f}  {r.beta_f:.8f}  " + (f"{fs:.8f}         {r.beta_f - fs:+.2e}" if fs is not None else ""), flush=True)
    print(f"  ordered branch followed down to beta = {beta:.6f} (m = {r.m:.5f}); symmetric branch exists up to beta = {max(symf):.3f}  [{time.time()-t0:.0f}s]")

