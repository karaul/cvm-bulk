"""Ряд из трех шестиугольников и параллелограмм 3x4: симметричное решение и h/m мелким шагом (полный метод Ньютона)."""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
for name, b in (("row of 3 hexagons", [union(*[sh(hx, (k, 0)) for k in range(3)])]), ("box(3,4)", [box(3, 4)])):
    m = CVM(b, T, symmetrize=True, engine="auto", verbose=False); nn = m.pair_types[0]; t0 = time.time()
    xs = m.solve(0.24, method="full").xi; xm = None
    print(f"\n{name} ({m.n_unknowns} unknowns)\n  beta     <ss>      beta f         h/m", flush=True)
    for beta in [0.245, 0.250, 0.252, 0.253, 0.2535, 0.254, 0.2545, 0.255, 0.256, 0.258, 0.260, 0.265, 0.27, 0.28, 0.30]:
        try:
            s = m.solve(beta, xi0=xs, method="full")
        except Divergence as e:
            print(f"  {beta:.4f}  symmetric: divergence"); continue
        if not (s.converged and s.residual < 1e-9):
            print(f"  {beta:.4f}  symmetric: not converged, residual {s.residual:.0e}"); continue
        xs = s.xi; hm = None
        for x0 in (xm, xs):
            if x0 is None: continue
            try:
                r = m.solve(beta, xi0=x0, m_fixed=1e-4, method="full")
                if r.converged and r.residual < 1e-9:
                    hm = r.h / 1e-4; xm = r.xi; break
            except Divergence:
                pass
        print(f"  {beta:.4f}  {s.xi[nn]:.5f}  {s.beta_f:.8f}  " + (f"{hm:+.6f}" if hm is not None else "no solution at fixed m")
              + f"   posdef {s.info['positive_definite']}  [{time.time()-t0:.0f}s]", flush=True)

