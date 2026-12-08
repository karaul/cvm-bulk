"""Отказы вытянутых кластеров: продолжение симметричного решения по beta с дроблением шага до точки отказа
(полный метод Ньютона). Печатается коррелятор соседей, наименьшая вероятность по всем кластерам приближения,
h/m при m = 1e-4. Запуск: python3 run_failures.py [имя ...]"""
import sys, time
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
SETS = {"box(3,4)": ([box(3, 4)], 0.240), "row of 3 hexagons": ([union(*[sh(hx, (k, 0)) for k in range(3)])], 0.245),
        "disk(3)": ([disk(3)], 0.225), "tri(4)+hexagon": ([tri(4), hx], 0.205), "box(3,3)": ([box(3, 3)], 0.255)}
for name in sys.argv[1:] or ["box(3,4)", "row of 3 hexagons", "disk(3)"]:
    b, b0 = SETS[name]; t0 = time.time()
    m = CVM(b, T, symmetrize=True, engine="auto", verbose=False); nn = m.pair_types[0]
    def sym(beta, x):
        try:
            r = m.solve(beta, xi0=x, method="full")
            return r if (r.converged and r.residual < 1e-9 and abs(r.m) < 1e-9) else None
        except Divergence:
            return None
    def minth(x):
        v = [(m.cluster_theta(c, x).min(), len(c)) for c, _ in m.clusters]
        return min(v)
    r = sym(b0, None); beta = b0; step = 0.002; hist = [(beta, r)]
    print(f"\n=== {name}: {m.n_unknowns} unknowns\n  beta        <ss>      d<ss>/dbeta  min theta (cluster)   h/m        posdef", flush=True)
    xm = None
    while step > 2e-8 and time.time() - t0 < 230:
        q = sym(beta + step, r.xi)
        if q is None or abs(q.xi[nn] - r.xi[nn]) > 0.02:
            step *= 0.5; continue
        d = (q.xi[nn] - r.xi[nn]) / step; beta += step; r = q; hist.append((beta, r))
        try:
            f = m.solve(beta, xi0=xm if xm is not None else r.xi, m_fixed=1e-4, method="full")
            hm = f"{f.h/1e-4:+.5f}" if f.converged and f.residual < 1e-9 else "   -   "; xm = f.xi if f.converged else xm
        except Divergence:
            hm = "   -   "
        mt = minth(r.xi)
        print(f"  {beta:.7f}  {r.xi[nn]:.6f}  {d:9.2f}    {mt[0]:.2e} ({mt[1]:2d})        {hm}   {r.info['positive_definite']}", flush=True)
        if beta > 0.30: break
    print(f"  last beta with a solution: {beta:.7f}; step at stop {step:.1e}; {time.time()-t0:.0f}s")
    # признак точки поворота: (ss* - ss)^2 линейно по beta вблизи конца
    hb = np.array([h[0] for h in hist[-8:]]); hs = np.array([h[1].xi[nn] for h in hist[-8:]])
    if len(hb) >= 6:
        k = np.polyfit(hs, hb, 2)                      # beta как парабола от <ss>: вершина = точка поворота
        if k[0] < 0:
            sv = -k[1] / (2 * k[0]); print(f"  parabola beta(<ss>) through the last 8 points: turning point at beta = {np.polyval(k, sv):.7f}, <ss> = {sv:.5f}")
        else:
            print("  parabola beta(<ss>) through the last 8 points opens upward: no turning point indicated")

