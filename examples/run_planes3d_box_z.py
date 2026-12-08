"""3D, одна ориентация с выделенной осью z (группа D4h, как у 18-узельного приближения Пелиццолы):
две плоскости 3x3 с общей линией вдоль z (15 узлов) + параллелепипед 2x2x3, вытянутый вдоль z.
Запуск: python3 run_planes3d_box_z.py [engine]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, critical_point, solve_ok, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
lat = Lattice(3, "D4h"); R = range(3)
planes_z = sorted({(1, y, z) for y in R for z in R} | {(x, 1, z) for x in R for z in R})
PAPER18 = {4.2: 0.6572414, 4.0: 0.7509519, 3.7: 0.8399256, 4.3: 0.5891051, 4.4: 0.4905811, 4.5: 0.3067063}   # m, 18 узлов, табл. II
for name, basics in (("2x2x3, axis z", [box(2, 2, 3)]), ("planes (common line along z) + 2x2x3 (axis z)", [planes_z, box(2, 2, 3)])):
    t0 = time.time(); m = CVM(basics, lat, name=name, engine=engine); sr = lat.sum_rules(m.basics)
    pxy, pz = m.pair_types[0], m.pair_types[2]
    print(f"=== {name}: invariant under D4h: {lat.is_invariant(m.basics)}, unknowns = {m.n_unknowns}, sum rules {sr['got']}, engine {m.engine}")
    print("    s/k = " + m.entropy_formula())
    for K in (0.10, 0.15, 0.18, 0.20):
        r = solve_ok(m, K)
        print(f"    K = {K:.2f}, h = 0: beta f = {r.beta_f:.10f}  <ss>_xy = {r.xi[pxy]:.6f}  <ss>_z = {r.xi[pz]:.6f}  max|R| = {r.residual:.0e}", flush=True)
    Kc, info = critical_point(m, 0.15, step=0.005, stop=0.26, tol=1e-9)
    print(f"    K_c = {Kc:.6f}; deviation from {exact.K_C_3D}: {100 * (1 - Kc / exact.K_C_3D):.2f}%  ({time.time() - t0:.1f} s)" if Kc else f"    no critical point: {info}", flush=True)
    xi = None
    for T, mref in PAPER18.items():
        if T == 4.3:
            xi = x42
        r = solve_ok(m, 1.0 / T, xi0=xi, m0=0.5)
        if r is None:
            print(f"    T = {T}: no solution"); continue
        xi = r.xi
        if T == 4.2:
            x42 = r.xi
        print(f"    T = {T}: m = {abs(r.m):.7f}  (18-point, paper: {mref:.7f})  <ss>_xy = {r.xi[pxy]:.6f}  <ss>_z = {r.xi[pz]:.6f}  max|R| = {r.residual:.0e}", flush=True)
