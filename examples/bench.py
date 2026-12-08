"""Сравнение ядер: время одного прохода сопряженных градиентов (прямой + обратный) и полного решения.
Запуск: python3 bench.py [small]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, rect, box, cross, remove, find_library

k14 = remove(rect(4, 4), [(0, 0), (3, 3)])
CASES = [("cross 4x4 (2D, 12 sites)", [cross(4)], Lattice(2, "D4"), 0.42, 0.3),
         ("4x4 minus 2 corners, both (2D, 14 sites)", [k14], Lattice(2, "D4"), 0.42, 0.3)]
if "small" not in sys.argv:
    CASES.append(("3x3x2 (3D, 18 sites)", [box(3, 3, 2)], Lattice(3, "D4h"), 1 / 4.2, 0.5))
engines = ["numpy"] + (["native"] if find_library() else [])
for name, basics, lat, beta, m0 in CASES:
    t0 = time.time(); m = CVM(basics, lat, symmetrize=lat.group == "D4"); tt = time.time() - t0
    print(f"=== {name}: unknowns = {m.n_unknowns}, configurations in all clusters = {m.tables.tab.size}, tables {tt:.1f} s", flush=True)
    ref = None
    for eng in engines:
        m.set_engine(eng); K = m.kernel
        xi = m.cold_start(m0); th = K.forward(xi, m.bare(beta, 0.0))[0]; v = np.random.default_rng(0).standard_normal(m.ntypes)
        n = 0; t0 = time.time()
        while time.time() - t0 < 1.0:
            K.back(th, K.jvp(th, v)); n += 1
        tp = (time.time() - t0) / n
        t0 = time.time(); r = m.solve(beta, 0.0, m0=m0); ts = time.time() - t0
        ref = ref if ref is not None else r
        print(f"   {m.engine:16s}: pass {1e3 * tp:8.2f} ms; solve {ts:7.2f} s ({r.iterations} Newton steps, {r.n_cg} CG passes), "
              f"m = {abs(r.m):.7f}, max|R| = {r.residual:.0e}, max|xi - xi_numpy| = {np.abs(np.abs(r.xi) - np.abs(ref.xi)).max():.1e}", flush=True)
