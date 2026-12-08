"""Этап 4: семейство приближений, выращенных из шестиугольника с центром, на треугольной решетке.
Запуск: python3 run_hexagon_family.py [имя набора ...]   (без аргументов - все наборы, кроме disk(4))"""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
EX = exact.BETA_C_TRIANGULAR
hx = hexagon()
union = lambda *cs: sorted(set().union(*[set(c) for c in cs]))
sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
SETS = {"hexagon": [hx], "tri(3)+hexagon": [tri(3), hx], "box(3,3)": [box(3, 3)], "tri(4)+hexagon": [tri(4), hx],
        "2 hexagons": [union(hx, sh(hx, (1, 0)))], "3 hexagons": [union(hx, sh(hx, (1, 0)), sh(hx, (1, 1)))],
        "disk(3)": [disk(3)], "disk(4)": [disk(4)],
        # ряды шестиугольников (аналог полос) и параллелограммы ширины 3 и 4
        **{f"row of {n} hexagons": [union(*[sh(hx, (k, 0)) for k in range(n)])] for n in (3, 4, 5)},
        **{f"box(3,{n})": [box(3, n)] for n in (4, 5, 6)}, "box(4,4)": [box(4, 4)],
        "6 hexagons (triangle)": [union(*[sh(hx, t) for t in ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2))])]}
BIG = ("disk(4)", "row of 5 hexagons", "box(3,6)", "6 hexagons (triangle)")
names = sys.argv[1:] or [n for n in SETS if n not in BIG]
H = CVM([hx], T, symmetrize=True, engine="auto", verbose=False)

def robust(m, beta, **kw):
    for meth in (("newton", "full") if m.n_unknowns <= 1500 else ("newton",)):
        try:
            r = m.solve(beta, method=meth, **kw)
            if r.converged and r.residual < 1e-8:
                return r
        except Divergence:
            pass
    return None

for name in names:
    b = SETS[name]; t0 = time.time()
    m = CVM(b, T, symmetrize=True, engine="auto", verbose=False)
    print(f"\n=== {name}: basics {len(m.basics)}, unknowns {m.n_unknowns}, engine {m.engine}, sum rules {T.sum_rules(m.basics)['got']}, tables {time.time()-t0:.1f}s", flush=True)
    print("  entropy: " + "  ".join(f"{a:+d}x{k} S[{len(c)}]" for c, a, k, _ in T.classes(m.basics)))
    for c, a, k, _ in T.classes(m.basics):
        print(f"    {a:+d} x{k}  {to_tikz(c)}")
    # проход по beta: симметричное решение и обратная восприимчивость
    xs = None; xm = None; prev = None; zero = None; t1 = time.time()
    print("  beta    <ss>      h/m (m = 1e-4)   min theta")
    for beta in [round(0.15 + 0.01 * k, 4) for k in range(11)] + [round(0.252 + 0.002 * k, 4) for k in range(12)]:
        s = robust(m, beta, xi0=xs)
        if s is None:
            print(f"  {beta:.3f}  symmetric solution not found"); break
        xs = s.xi
        r = robust(m, beta, xi0=xm, m_fixed=1e-4) or robust(m, beta, xi0=None, m_fixed=1e-4)
        if r is None:
            print(f"  {beta:.3f}  {s.xi[m.pair_types[0]]:.5f}   no solution at fixed m"); continue
        xm = r.xi; hm = r.h / 1e-4
        th = min(m.cluster_theta(c, s.xi).min() for c, _ in m.clusters[:1])
        print(f"  {beta:.3f}  {s.xi[m.pair_types[0]]:.5f}   {hm:+.6f}        {th:.1e}", flush=True)
        if prev is not None and prev[1] > 0 > hm and zero is None:
            zero = (prev[0], beta, prev[2])
        prev = (beta, hm, r.xi)
    print(f"  scan {time.time()-t1:.1f}s")
    if zero is None:
        print("  no sign change of h/m on the grid"); continue
    lo, hi, xlo = zero; t1 = time.time()
    while hi - lo > 1e-9:
        mid = 0.5 * (lo + hi); r = robust(m, mid, xi0=xlo, m_fixed=1e-4)
        if r is None:
            print(f"  bisection: no solution at {mid:.9f}"); break
        if r.h > 0: lo, xlo = mid, r.xi
        else: hi = mid
    bc = 0.5 * (lo + hi)
    print(f"  beta_c = {bc:.9f}  ({100*(bc-EX)/EX:+.3f}% of exact {EX:.6f}), bracket {hi-lo:.1e}, {time.time()-t1:.1f}s", flush=True)
    for beta in (0.27, 0.28, 0.30, 0.35):
        r = None
        for h in (0.3, 0.1, 0.03, 0.0):
            r = solve_ok(H, beta, h=h, m0=0.9, xi0=None if r is None else r.xi)
        q = robust(m, beta, xi0=m.start_from(H, r.xi)) if m is not H else r
        print(f"  beta {beta}: " + (f"m = {q.m:.8f}, beta f = {q.beta_f:.10f}" if q else "ordered solution not found")
              + f"  (hexagon {r.m:.8f}, exact {exact.magnetization_triangular(beta):.8f})", flush=True)
    print(f"  total {time.time()-t0:.1f}s", flush=True)

