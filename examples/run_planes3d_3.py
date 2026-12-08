"""3D: куб 2x2x2 + три взаимно перпендикулярные плоскости 3x3 с общим центром (19 узлов, симметрия O_h).
Запуск: python3 run_planes3d_3.py [engine]     (engine = fortran, c, numpy или auto)"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, critical_point, solve_ok, to_ascii, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
lat = Lattice(3, "Oh")
R = range(3)
planes3 = sorted({(x, y, 1) for x in R for y in R} | {(x, 1, z) for x in R for z in R} | {(1, y, z) for y in R for z in R})
CASES = [("three crossed 3x3 planes alone", [planes3], 0.02), ("cube + three crossed 3x3 planes", [box(2, 2, 2), planes3], 0.15)]
for name, basics, start in CASES:
    t0 = time.time()
    m = CVM(basics, lat, name=name, symmetrize=True, engine=engine)
    sr = lat.sum_rules(m.basics)
    print(f"=== {name}: basic clusters with orientations = {len(m.basics)}, unknowns = {m.n_unknowns}, "
          f"sum rules {sr['got']} (lattice {sr['expected']}), tables {time.time() - t0:.1f} s, engine {m.engine}", flush=True)
    print("    s/k = " + m.entropy_formula())
    for cells, a, n, total in lat.classes(m.basics):
        print(f"    {len(cells)} sites, {n} orientation(s), a = {a}:"); print(to_ascii(cells, "        "))
    for K in (0.10, 0.15, 0.18, 0.20):
        t1 = time.time(); r = solve_ok(m, K)
        print(f"    K = {K:.2f}, h = 0: " + (f"beta f = {r.beta_f:.10f}  <ss> = {r.xi[2]:.6f}  max|R| = {r.residual:.0e}  CG passes {r.n_cg}" if r else "no solution")
              + f"  ({time.time() - t1:.1f} s)", flush=True)
    t1 = time.time()
    Kc, info = critical_point(m, start, step=0.005, stop=0.30, tol=1e-7, verbose=True)
    print(f"    K_c = {Kc:.6f}; deviation from {exact.K_C_3D}: {100 * (1 - Kc / exact.K_C_3D):.2f}%" if Kc
          else f"    no critical point: paramagnetic branch followed to K = {info[0]:.3f}, lost at K = {info[2]:.3f}", f" ({time.time() - t1:.1f} s)", flush=True)
    if Kc:
        for K in (0.23, 0.25):
            xi = None; r = None
            for h in (0.2, 0.1, 0.05, 0.0):
                r = solve_ok(m, K, h=h, xi0=xi, m0=0.6)
                if r is None:
                    break
                xi = r.xi
            print(f"    ordered K = {K}: " + (f"m = {abs(r.m):.6f}, beta f = {r.beta_f:.10f}, max|R| = {r.residual:.0e}" if r else "not found"), flush=True)
