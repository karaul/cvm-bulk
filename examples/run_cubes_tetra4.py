"""3D: четыре куба 2x2x2 в октантах "через один" вокруг общего центрального узла (любые два куба имеют
общее ребро, все четыре - общую вершину): куб 3x3x3 без четырех угловых узлов, 23 узла, 2 ориентации.
Кластер содержит крест из трех плоскостей 3x3 (19 узлов) и два куба с общим ребром (14 узлов).

Запуск: python3 run_cubes_tetra4.py [engine] [папка для журнала и контрольных точек]
Счет длинный, поэтому каждая посчитанная точка сразу дописывается в журнал, а решение сохраняется
в файл .npy; при повторном запуске проход по K продолжается с последней сохраненной точки."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, solve_ok, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
mode = "tetra4"
outdir = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(outdir, exist_ok=True)
log_path = os.path.join(outdir, "tetra4.log"); ckpt = os.path.join(outdir, "tetra4.npy")
DELTA = 1e-4            # малая фиксированная намагниченность
BUDGET = 6000           # предел проходов сопряженных градиентов на одну точку


def log(text):
    print(text, flush=True)
    with open(log_path, "a", encoding="utf8") as f:
        f.write(text + "\n")


lat = Lattice(3, "Oh")
tetra4 = sorted({(a + i, b + j, c + k) for a, b, c in ((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1))
                 for i in (0, 1) for j in (0, 1) for k in (0, 1)})
basics = [tetra4]
t0 = time.time()
m = CVM(basics, lat, name="tetra4", symmetrize=True, engine=engine)
sr = lat.sum_rules(m.basics)
log(f"=== four cubes around a common centre, tetrahedral octants ({len(tetra4)} sites): basic clusters with orientations = {len(m.basics)}, "
    f"unknowns = {m.n_unknowns}, sum rules {sr['got']} (lattice {sr['expected']}), tables {time.time() - t0:.0f} s, engine {m.engine}")
log("    s/k = " + m.entropy_formula())

K, step, xi, last = 0.15, 0.005, None, None
if os.path.exists(ckpt):                                    # продолжение прерванного счета
    d = np.load(ckpt, allow_pickle=True).item()
    if d["ntypes"] == m.ntypes:
        K, step, xi, last = d["K_next"], d["step"], d["xi"], d["last"]
        log(f"    resumed from checkpoint: next K = {K:.4f}, step = {step}")
Kc = None
while K < 0.2600001:
    t1 = time.time()
    r = solve_ok(m, K, m_fixed=DELTA, xi0=xi, max_passes=BUDGET)
    if r is None:
        if step > 0.0011 and last is not None:              # решение потеряно: возврат и шаг 0.001
            log(f"    K = {K:.4f}: no solution ({time.time() - t1:.0f} s); refining with step 0.001 from K = {last[0]:.4f}")
            K, step = last[0] + 0.001, 0.001
            np.save(ckpt, dict(ntypes=m.ntypes, K_next=K, step=step, xi=xi, last=last)); continue
        log(f"    K = {K:.4f}: no solution ({time.time() - t1:.0f} s)")
        log(f"    RESULT: no critical point; paramagnetic branch followed to K = {last[0]:.4f} (h/m = {last[1]:.5f}), lost at K = {K:.4f}" if last
            else "    RESULT: no solution at the starting point")
        break
    hm = r.h / DELTA
    r0 = solve_ok(m, K, xi0=r.xi, max_passes=BUDGET) if abs(K * 1000 % 10) < 1e-6 or abs(K * 1000 % 10 - 10) < 1e-6 else None
    log(f"    K = {K:.4f}: h/m = {hm:+.6f}  CG passes {r.n_cg}  max|R| = {r.residual:.0e}"
        + (f"  beta f(h=0) = {r0.beta_f:.10f}  <ss> = {r0.xi[2]:.6f}" if r0 else "") + f"  ({time.time() - t1:.0f} s)")
    if hm < 0:
        Kc = last[0] + (K - last[0]) * last[1] / (last[1] - hm) if last else None
        log(f"    RESULT: h/m changes sign between K = {last[0]:.4f} and {K:.4f}; linear interpolation K_c = {Kc:.5f}, "
            f"deviation from {exact.K_C_3D}: {100 * (1 - Kc / exact.K_C_3D):.2f}%" if last else "    RESULT: h/m < 0 already at the starting point")
        np.save(os.path.join(outdir, "tetra4_above.npy"), r.xi)
        break
    xi, last = r.xi, (K, hm); K = round(K + step, 4)
    np.save(ckpt, dict(ntypes=m.ntypes, K_next=K, step=step, xi=xi, last=last))
log(f"    total time {time.time() - t0:.0f} s")
