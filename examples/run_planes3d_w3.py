"""3D: три скрещенные плоскости 3x3 (19 узлов) + куб 2x2x2 с весом w в формуле для числа состояний
(вес задан вручную, коэффициенты перекрытий пересчитаны по рекурсии Мебиуса). Для проверки идеи -
тот же прием в 2D: К1 + квадрат 2x2 с весом w.   Запуск: python3 run_planes3d_w3.py [engine]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, rect, star, critical_point, solve_ok, to_ascii, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
R = range(3)
planes3 = sorted({(x, y, 1) for x in R for y in R} | {(x, 1, z) for x in R for z in R} | {(1, y, z) for y in R for z in R})
CASES = [("2D: K1 + square, weight 1", Lattice(2, "D4"), [star(2), rect(2, 2)], [None, 1], 0.30, exact.BETA_C_2D),
         ("2D: K1 + square, weight 2", Lattice(2, "D4"), [star(2), rect(2, 2)], [None, 2], 0.30, exact.BETA_C_2D),
         ("3D: star + cube, weight 3", Lattice(3, "Oh"), [star(3), box(2, 2, 2)], [None, 3], 0.15, exact.K_C_3D),
         ("3D: three planes + cube, weight 2", Lattice(3, "Oh"), [planes3, box(2, 2, 2)], [None, 2], 0.17, exact.K_C_3D),
         ("3D: three planes + cube, weight 3", Lattice(3, "Oh"), [planes3, box(2, 2, 2)], [None, 3], 0.10, exact.K_C_3D)]
for name, lat, basics, weights, start, ref in CASES:
    t0 = time.time()
    try:
        m = CVM(basics, lat, name=name, symmetrize=True, engine=engine, weights=weights)
    except ValueError as e:
        print(f"=== {name}: cannot be solved by this scheme ({e})", flush=True); continue
    sr = lat.sum_rules(m.basics, m.weights)
    print(f"=== {name}: unknowns = {m.n_unknowns}, sum rules {sr['got']} (lattice {sr['expected']}), tables {time.time() - t0:.1f} s, engine {m.engine}", flush=True)
    print("    s/k = " + m.entropy_formula(), flush=True)
    for K in ((0.30,) if lat.dim == 2 else (0.15, 0.18)):
        r = solve_ok(m, K)
        print(f"    K = {K:.2f}, h = 0: " + (f"beta f = {r.beta_f:.10f}  <ss> = {r.xi[2]:.6f}  max|R| = {r.residual:.0e}" if r else "no solution"), flush=True)
    t1 = time.time()
    Kc, info = critical_point(m, start, step=0.005, stop=0.50 if lat.dim == 2 else 0.26, tol=1e-7, verbose=lat.dim == 3)
    print(f"    K_c = {Kc:.6f}; deviation from {ref:.5f}: {100 * (1 - Kc / ref):.2f}%" if Kc
          else f"    no critical point: paramagnetic branch followed to K = {info[0]} (h/m = {info[1]}), lost at K = {info[2]}", f" ({time.time() - t1:.1f} s)", flush=True)
