"""Упорядоченная фаза набора из четырех кубов (23 узла) без лестницы по намагниченности:
решение для куба 2x2x2 переносится на большой кластер через эффективные поля (CVM.start_from).
Запуск: python3 run_chain_tetra4.py [engine] [T1 T2 ...]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, solve_ok

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
temps = [float(x) for x in sys.argv[2:]] or [4.0, 4.1, 4.2]
lat = Lattice(3, "Oh")
tetra4 = sorted({(a + i, b + j, c + k) for a, b, c in ((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1))
                 for i in (0, 1) for j in (0, 1) for k in (0, 1)})
cube = CVM([box(2, 2, 2)], lat, engine=engine)
t0 = time.time(); big = CVM([tetra4], lat, symmetrize=True, engine=engine)
print(f"four cubes: unknowns = {big.n_unknowns}, tables {time.time() - t0:.0f} s, engine {big.engine}", flush=True)
REF18 = {4.0: 0.7509518, 4.1: None, 4.2: 0.6572405, 4.3: 0.5891016, 4.4: 0.4905665, 3.7: 0.8399256, 3.4: 0.8972562}
for T in temps:
    K = 1.0 / T; r = None
    for h in (0.3, 0.1, 0.03, 0.0):                                # куб: спуск по полю к h = 0
        r = solve_ok(cube, K, h=h, xi0=None if r is None else r.xi, m0=0.8)
    t1 = time.time(); x0 = big.start_from(cube, r.xi)
    print(f"T = {T}: cube m = {abs(r.m):.7f}; start for four cubes: m = {x0[1]:.7f}, admixture {big.start_mix:.1e} ({time.time() - t1:.0f} s)", flush=True)
    t1 = time.time(); R = solve_ok(big, K, h=0.0, xi0=x0, max_passes=8000)
    ref = REF18.get(T)
    print(f"T = {T}: " + (f"m = {abs(R.m):.7f}" + (f" (18-point {ref:.7f})" if ref else "") + f"  beta f = {R.beta_f:.10f}  <ss> = {R.xi[2]:.6f}  "
          f"max|R| = {R.residual:.0e}  Newton {R.iterations}, CG passes {R.n_cg}, damped {R.n_damped}" if R else "no solution") + f" ({time.time() - t1:.0f} s)", flush=True)
