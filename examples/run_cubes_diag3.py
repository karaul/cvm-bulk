"""3D: три куба 2x2x2 цепочкой по пространственной диагонали (соседние кубы имеют одну общую вершину),
3*8 - 2 = 22 узла, 4 ориентации (по числу пространственных диагоналей куба).

Запуск: python3 run_cubes_diag3.py [engine] [alone|planes] [папка для журнала и контрольных точек]
  alone  - только этот кластер;   planes - вместе с тремя скрещенными плоскостями 3x3 (19 узлов).
Счет длинный, поэтому каждая посчитанная точка сразу дописывается в журнал, а решение сохраняется
в файл .npy; при повторном запуске проход по K продолжается с последней сохраненной точки."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, solve_ok, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
mode = sys.argv[2] if len(sys.argv) > 2 else "alone"
outdir = sys.argv[3] if len(sys.argv) > 3 else "."
os.makedirs(outdir, exist_ok=True)
log_path = os.path.join(outdir, f"diag3_{mode}.log"); ckpt = os.path.join(outdir, f"diag3_{mode}.npy")
DELTA = 1e-4            # малая фиксированная намагниченность
BUDGET = 6000           # предел проходов сопряженных градиентов на одну точку


def log(text):
    print(text, flush=True)
    with open(log_path, "a", encoding="utf8") as f:
        f.write(text + "\n")


lat = Lattice(3, "Oh"); R = range(3)
diag3 = sorted({(x + a, y + a, z + a) for a in range(3) for x, y, z in box(2, 2, 2)})
planes3 = sorted({(x, y, 1) for x in R for y in R} | {(x, 1, z) for x in R for z in R} | {(1, y, z) for y in R for z in R})
basics = [diag3] if mode == "alone" else [planes3, diag3]
t0 = time.time()
m = CVM(basics, lat, name=f"diag3 {mode}", symmetrize=True, engine=engine)
sr = lat.sum_rules(m.basics)
log(f"=== three cubes along the body diagonal ({len(diag3)} sites), mode {mode}: basic clusters with orientations = {len(m.basics)}, "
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
        np.save(os.path.join(outdir, f"diag3_{mode}_above.npy"), r.xi)
        break
    xi, last = r.xi, (K, hm); K = round(K + step, 4)
    np.save(ckpt, dict(ntypes=m.ntypes, K_next=K, step=step, xi=xi, last=last))
log(f"    total time {time.time() - t0:.0f} s")
