"""Этап 5: алгебраическое решение треугольника как старт на треугольной решетке.
Сравнение трех видов старта (цепочка, разложение по треугольникам, холодный со спуском по полю) в упорядоченной фазе."""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
SETS = [("hexagon", [hx]), ("rhombus 3x3", [box(3, 3)]), ("3 hexagons", [union(hx, sh(hx, (1, 0)), sh(hx, (1, 1)))]), ("rhombus 4x4", [box(4, 4)])]
names = sys.argv[1:]
print("algebraic triangle: beta_c = %.6f, beta_g = %.6f" % (plaquette.beta_c(6), plaquette.beta_g(6)))
for name, b in SETS:
    if names and name not in names: continue
    t0 = time.time(); m = CVM(b, T, symmetrize=True, engine="auto", verbose=False)
    print(f"\n=== {name}: {m.n_unknowns} unknowns, engine {m.engine}, tables {time.time()-t0:.1f}s", flush=True)
    traj = default_trajectory(b, T)
    models = [CVM(bs, T, symmetrize=True, engine="auto", verbose=False) for bs in traj[:-1]] + [m] if traj else None
    for beta in (0.28, 0.30, 0.35):
        row = []
        # 1) цепочка
        if traj:
            t1 = time.time(); out = solve_along(T, beta, trajectory=traj, models=models, symmetrize=True, verbose=False)
            r = out[-1][1]; passes = sum(q.passes for _, q in out if q is not None)
            row.append(("chain %d levels" % len(traj), r, passes, time.time() - t1))
        # 2) разложение по треугольникам
        t1 = time.time()
        try:
            r = m.solve(beta, m0=0.9, start="plaquette"); r = r if (r.converged and r.residual < 1e-8) else None
        except Divergence:
            r = None
        row.append(("triangle spread", r, r.passes if r else None, time.time() - t1))
        # 3) холодный старт со спуском по полю
        if m.n_unknowns < 5000:
            t1 = time.time(); r = None; passes = 0
            for h in (0.3, 0.1, 0.03, 0.0):
                r = solve_ok(m, beta, h=h, m0=0.9, start="cold", xi0=None if r is None else r.xi)
                if r is None: break
                passes += r.passes
            row.append(("cold, field descent", r, passes if r else None, time.time() - t1))
        for label, r, passes, dt in row:
            print(f"  beta {beta:.2f}  {label:20s} " + (f"m = {r.m:.8f}  beta f = {r.beta_f:.10f}  passes {passes:5d}  {dt:6.1f}s  max|R| {r.residual:.0e}"
                                                       if r else f"no solution  {dt:6.1f}s") + f"   exact m {exact.magnetization_triangular(beta):.8f}", flush=True)

