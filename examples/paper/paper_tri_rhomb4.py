"""Triangular lattice, rhombus 4x4 in all orientations (14121 unknowns): spontaneous magnetization up to
beta = 0.35 by continuation in beta along the ordered branch at h = 0.

Start: the chain solution at beta = 0.28 (triangle -> rhombus 3x3 -> rhombus 4x4), where the chain converges;
then steps in beta, each started from the previous solution (a secant predictor is tried first); a failed
step is halved.  The chain itself and the walk along the isotherm in a strong field do not reach beta = 0.35.
Every solved point is saved and reused.
Usage: python paper_tri_rhomb4.py [outdir] [beta_target] [step]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, box, solve_along, solve_ok, exact

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
TARGET = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
STEP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
BUDGET = 40000
TR = Lattice(2, "D6", kind="triangular"); os.makedirs(OUT, exist_ok=True)
fname = lambda b: os.path.join(OUT, f"rhomb4_beta{b:.5f}.npy")
t0 = time.time()
M = CVM([box(4, 4)], TR, symmetrize=True, engine="auto", verbose=False)
print(f"rhombus 4x4: unknowns {M.n_unknowns}, kernel {M.kernel.name}, tables {time.time() - t0:.0f} s", flush=True)
done = sorted(float(f[11:-4]) for f in os.listdir(OUT) if f.startswith("rhomb4_beta") and f.endswith(".npy"))
done = [b for b in done if len(np.load(fname(b))) == M.ntypes]
pts = []                                                    # [(beta, xi)], ascending
if done:
    for b in done[-2:]: pts.append((b, np.load(fname(b))))
    print(f"resumed at beta = {pts[-1][0]:.5f}, m = {abs(pts[-1][1][1]):.8f}", flush=True)
else:
    lv = solve_along(TR, 0.28, basics=[box(4, 4)], symmetrize=True, engine="auto", ordered=True, verbose=False)
    r = lv[-1][1]
    if r is None: print("chain at beta = 0.28 failed"); sys.exit(1)
    M = lv[-1][0]
    print(f"beta = 0.28000 (chain): m = {abs(r.m):.8f} (exact {exact.magnetization_triangular(0.28):.8f}), beta f = {r.beta_f:.10f}, "
          f"max|R| = {r.residual:.0e}, CG {r.n_cg}, {time.time() - t0:.0f} s", flush=True)
    np.save(fname(0.28), r.xi); pts.append((0.28, r.xi))
step = STEP
while pts[-1][0] < TARGET - 1e-12 and step > 1e-5:
    b, x = pts[-1]; bn = min(round(b + step, 10), TARGET); t = time.time(); r = None; how = ""
    if len(pts) > 1:
        a, xa = pts[-2]; g = x + (x - xa) * ((bn - b) / (b - a)); g[0] = 1.0
        r = solve_ok(M, bn, h=0.0, xi0=g, max_passes=BUDGET, verbose=False); how = "secant"
    if r is None or abs(r.m) < 1e-3:
        r = solve_ok(M, bn, h=0.0, xi0=x, max_passes=BUDGET, verbose=False); how = "previous"
    if r is None or abs(r.m) < 1e-3:
        step *= 0.5; print(f"  step to beta = {bn:.5f} failed ({time.time() - t:.0f} s); step -> {step:.5f}", flush=True); continue
    print(f"beta = {bn:.5f}: m = {abs(r.m):.8f} (exact {exact.magnetization_triangular(bn):.8f}), beta f = {r.beta_f:.10f}, "
          f"max|R| = {r.residual:.0e}, min theta = {r.min_theta:.1e}, Newton {r.iterations}, CG {r.n_cg}, start {how}, {time.time() - t:.0f} s", flush=True)
    np.save(fname(bn), r.xi); pts.append((bn, r.xi)); pts = pts[-2:]
print(f"total {time.time() - t0:.0f} s")
