"""3D: три скрещенные плоскости 3x3 (19 узлов) + кластер из нескольких кубов 2x2x2.
Запуск: python3 run_planes3d_cubes.py <вариант> [engine]
Варианты: face2 (2 куба с общей гранью = 2x2x3), edge2 (общее ребро, 14 узлов), vertex2 (общая вершина, 15 узлов),
          face3 (2x2x4), ell3 (три куба уголком, 16 узлов), edge3 (три куба вокруг общего узла с общими ребрами, 19 узлов),
          vertex3 (три куба цепочкой по пространственной диагонали, 22 узла)."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, critical_point, solve_ok, to_ascii, exact


def cubes(*corners):
    return sorted({(x + a, y + b, z + c) for a, b, c in corners for x, y, z in box(2, 2, 2)})


VARIANTS = {"face2": cubes((0, 0, 0), (0, 0, 1)), "edge2": cubes((0, 0, 0), (1, 1, 0)), "vertex2": cubes((0, 0, 0), (1, 1, 1)),
            "face3": cubes((0, 0, 0), (0, 0, 1), (0, 0, 2)), "ell3": cubes((0, 0, 0), (1, 0, 0), (0, 1, 0)),
            "edge3": cubes((1, 1, 0), (1, 0, 1), (0, 1, 1)), "vertex3": cubes((0, 0, 0), (1, 1, 1), (2, 2, 2))}
which = sys.argv[1]; engine = sys.argv[2] if len(sys.argv) > 2 else "auto"
lat = Lattice(3, "Oh"); R = range(3)
planes3 = sorted({(x, y, 1) for x in R for y in R} | {(x, 1, z) for x in R for z in R} | {(1, y, z) for y in R for z in R})
extra = VARIANTS[which]
for name, basics, start in ((f"{which} alone", [extra], 0.15), (f"three planes + {which}", [planes3, extra], 0.17)):
    t0 = time.time()
    m = CVM(basics, lat, name=name, symmetrize=True, engine=engine); sr = lat.sum_rules(m.basics)
    print(f"=== {name}: {len(extra)} sites in the cube cluster, basic clusters with orientations = {len(m.basics)}, unknowns = {m.n_unknowns}, "
          f"sum rules {sr['got']} (lattice {sr['expected']}), tables {time.time() - t0:.1f} s, engine {m.engine}", flush=True)
    print("    s/k = " + m.entropy_formula())
    for cells, a, n, total in lat.classes(m.basics):
        print(f"    {len(cells)} sites, {n} orientation(s), a = {a}:"); print(to_ascii(cells, "        "))
    for K in (0.15, 0.18):
        r = solve_ok(m, K)
        print(f"    K = {K:.2f}, h = 0: " + (f"beta f = {r.beta_f:.10f}  <ss> = {r.xi[2]:.6f}  max|R| = {r.residual:.0e}" if r else "no solution"), flush=True)
    t1 = time.time()
    Kc, info = critical_point(m, start, step=0.005, stop=0.26, tol=1e-7, verbose=True)
    if Kc is None and info[2] is not None:                       # уточнение места потери решения шагом 0.001
        Kc, info = critical_point(m, info[0], step=0.001, stop=0.26, tol=1e-7, verbose=True)
    print(f"    K_c = {Kc:.6f}; deviation from {exact.K_C_3D}: {100 * (1 - Kc / exact.K_C_3D):.2f}%" if Kc
          else f"    no critical point: paramagnetic branch followed to K = {info[0]:.3f} (h/m = {info[1]:.4f}), lost at K = {info[2]:.3f}", f" ({time.time() - t1:.1f} s)", flush=True)
    if Kc:
        for K in (0.23, 0.25):
            xi = None; r = None
            for h in (0.2, 0.1, 0.05, 0.0):
                r = solve_ok(m, K, h=h, xi0=xi, m0=0.6)
                if r is None:
                    break
                xi = r.xi
            print(f"    ordered K = {K}: " + (f"m = {abs(r.m):.6f}, beta f = {r.beta_f:.10f}, max|R| = {r.residual:.0e}" if r else "not found"), flush=True)
