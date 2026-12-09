"""Ordered solution of a rectangle m x n (one orientation) at the exact critical point K*, entered from the
paramagnetic state (the same route as paper_3d_branch.py).

Route: (1) state with a small fixed magnetization, walked in K from 0.40 to K* (the walk used for the critical
point); (2) at K* the field needed to hold a magnetization m is h = m (a + b m^2 + ...) with a < 0: the fixed
magnetization is increased in steps until the field changes sign; h/m is nearly linear in m^2 and the
root of h(m) is then found by the secant rule at fixed m; (3) the h = 0 solution is started from the state
at the root.  Every start is a converged solution of a neighbouring problem
with the odd correlators rescaled; no transfer from a smaller cluster and no admixture is used.
Every solved point is logged and saved; finished points are reused.
Usage: python paper_2d_branch.py m n [engine] [outdir]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import math, time, json
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, exact

A, B = int(sys.argv[1]), int(sys.argv[2])
ENGINE = sys.argv[3] if len(sys.argv) > 3 else "auto"
OUT = sys.argv[4] if len(sys.argv) > 4 else "."
KS = exact.BETA_C_2D; DELTA = 1e-4; BUDGET, LADDER_BUDGET = 30000, 8000
NN, DG = math.sqrt(2) / 2, 2 / math.pi
TAG = f"{A}x{B}"; os.makedirs(OUT, exist_ok=True); LOG = os.path.join(OUT, f"branch_{TAG}.log")


def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def rescaled(x, factor):
    y = np.array(x, float); y[ODD] *= factor; return y


def fixed(K, mf, x0, budget=LADDER_BUDGET):
    t = time.time()
    if x0 is not None and abs(x0[1]) > 0: x0 = rescaled(x0, mf / abs(x0[1]))
    r = solve_ok(M, K, m_fixed=mf, xi0=x0, max_passes=budget, verbose=False)
    if r is None:
        log(f"    K = {K:.7f}, m fixed {mf:.6f}: no solution ({time.time() - t:.0f} s)"); return None
    log(f"    K = {K:.7f}, m fixed {mf:.6f}: h/m = {r.h / mf:+.4e}  Newton {r.iterations}  CG {r.n_cg}  max|R| = {r.residual:.0e}  ({time.time() - t:.0f} s)")
    return r, r.h / mf


t0 = time.time()
M = CVM([rect(A, B)], Lattice(2, "D4"), engine=ENGINE, verbose=False)
ODD = (np.asarray(M.size) % 2 == 1)
log(f"=== {TAG}: unknowns {M.n_unknowns}, kernel {M.kernel.name}, tables {time.time() - t0:.0f} s")
# (1) walk in K with a small fixed magnetization
x = None; ga = None
for K in (0.40, 0.41, 0.42, 0.43, 0.44, KS):
    f = os.path.join(OUT, f"para_{TAG}_K{K:.7f}.npy")
    if os.path.exists(f) and len(np.load(f)) == M.ntypes and K != KS:
        x = np.load(f); log(f"    K = {K:.7f}: saved state reused"); continue
    ga = fixed(K, DELTA, x, budget=BUDGET)
    if ga is None: log("FAILED in the walk in K"); sys.exit(1)
    x = ga[0].xi; np.save(f, x)
if ga[1] > 0: log("h/m > 0 at K*: the approximation has no ordered phase there"); sys.exit(1)
# (2) ladder in the fixed magnetization
lad = os.path.join(OUT, f"ladder_{TAG}.npy"); pts = [(DELTA, ga[1])]; lo = (DELTA, ga[1], ga[0].xi); hi = None
if os.path.exists(lad):
    d = np.load(lad, allow_pickle=True).item()
    if len(d["xi"]) == M.ntypes:
        pts = d["pts"]; lo = (pts[-1][0], pts[-1][1], d["xi"]); log(f"    ladder resumed at m = {lo[0]:.4f}")
est = lambda: None if len(pts) < 2 or pts[-1][1] <= pts[-2][1] else pts[-1][0] ** 2 - pts[-1][1] * (pts[-1][0] ** 2 - pts[-2][0] ** 2) / (pts[-1][1] - pts[-2][1])
fails = 0; m0 = None
while hi is None:
    q = est()
    if q is not None and q > 0 and math.sqrt(q) < 1.03 * lo[0]:
        m0 = math.sqrt(q); break
    m = min(0.9, lo[0] * (2.0 if lo[0] < 0.1 else 1.5 if lo[0] < 0.25 else 1.25)) if lo[0] > DELTA else 0.05
    if q is not None and q > 0: m = min(m, 1.06 * math.sqrt(q))
    m = lo[0] + (m - lo[0]) * 0.5 ** fails
    g = fixed(KS, m, lo[2])
    if g is None:
        fails += 1
        if fails > 6: log(f"FAILED in the ladder at m = {m:.4f}"); sys.exit(1)
        continue
    fails = max(0, fails - 1)
    if g[1] > 0: hi = (m, g[1], g[0].xi)
    else:
        lo = (m, g[1], g[0].xi); pts.append((m, g[1])); np.save(lad, dict(pts=pts, xi=g[0].xi))
# (3) root of the field at fixed magnetization: secant rule in (m^2, h/m) through the two points with the smallest
#     field; then the h = 0 solution is started from the last state (it differs from it by the residual field only)
allp = [(pts[-2][0], pts[-2][1], None)] if len(pts) > 1 else []        # (m, h/m, state)
allp.append(lo)
if hi is not None:
    allp.append(hi); log(f"    field changes sign between m = {lo[0]:.4f} and {hi[0]:.4f}")
else:
    log(f"    field nearly vanishes at m = {lo[0]:.4f}")
for it in range(10):
    (ma, ga, _), (mb, gb, _) = sorted(allp, key=lambda p: abs(p[1]))[:2]
    mn = math.sqrt(mb ** 2 - gb * (mb ** 2 - ma ** 2) / (gb - ga))
    near = min((p for p in allp if p[2] is not None), key=lambda p: abs(p[0] - mn))
    g = fixed(KS, mn, near[2], budget=BUDGET)
    if g is None: log("FAILED in the secant refinement"); sys.exit(1)
    allp.append((mn, g[1], g[0].xi))
    if abs(g[1]) < 3e-8: break
best = min(allp, key=lambda p: abs(p[1])); m0 = best[0]; t1 = time.time()
log(f"    root of the field: m = {best[0]:.7f} (h/m = {best[1]:+.1e}); h = 0 solution from this state")
try:
    R = M.solve(KS, h=0.0, xi0=best[2], max_passes=BUDGET, verbose=False)
except Exception as e:
    R = None; log(f"    h = 0 solve failed: {str(e)[:120]}")
if R is None or R.residual > 1e-7 or abs(abs(R.m) - best[0]) > 1e-4:
    log("NO ordered solution at h = 0"); sys.exit(1)
nn = float(R.xi[M.type_of([(0, 0), (0, 1)])]); dg = float(R.xi[M.type_of([(0, 0), (1, 1)])])
log(f"RESULT {TAG} at K* = {KS:.10f}: m = {abs(R.m):.7f}  d_nn = {nn - NN:+.6e}  d_diag = {dg - DG:+.6e}  beta f = {R.beta_f:.10f}  "
    f"max|R| = {R.residual:.0e}  min theta = {R.min_theta:.1e}  Newton {R.iterations}  CG {R.n_cg}  ({time.time() - t1:.0f} s)")
np.save(os.path.join(OUT, f"ordered_{TAG}_Kstar.npy"), R.xi)
json.dump(dict(m=abs(R.m), d_nn=nn - NN, d_diag=dg - DG, beta_f_star=R.beta_f, residual=R.residual, unknowns=M.n_unknowns,
               m_root=m0, ladder=[[float(a), float(b)] for a, b in pts], secant=[[float(p[0]), float(p[1])] for p in allp]), open(os.path.join(OUT, f"branch_{TAG}.json"), "w"), indent=1)
log(f"total {time.time() - t0:.0f} s")
