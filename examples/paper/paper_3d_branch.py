"""Ordered branch of a 3D cluster set, entered from the critical point (Table T5).

Route: (1) paramagnetic state with a small fixed magnetization at K1 = 1/T1 slightly above K_c
(continuation from the state saved by paper_3d_kc.py, or a walk in K from 0.15);
(2) at K1 the field needed to hold a magnetization m is h = m (a + b m^2 + ...) with a < 0:
the fixed magnetization is increased in steps (x2 below 0.1, x1.5 below 0.25, x1.25 above) until
the field changes sign; h/m is nearly linear in m^2, the interpolated root starts the h = 0 solution;
(3) the following temperatures are reached by continuation in T at h = 0 (a failed step is halved).
Every start is a converged solution of a neighbouring problem with the odd correlators rescaled to the
expected magnetization; no transfer from a smaller cluster and no admixture is used.  Every solved point is logged and saved; finished points are reused.
Usage: python paper_3d_branch.py SET [engine] [outdir] T1 T2 ...   (descending, T1 slightly below T_c)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import os, sys, time, math
import numpy as np
from cvm_bulk import CVM, Lattice, box, star, solve_ok

SET = sys.argv[1] if len(sys.argv) > 1 else "tetra4"
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
TEMPS = [float(x) for x in sys.argv[4:]] or [4.5, 4.45, 4.4, 4.3, 4.2, 4.1, 4.0]
BUDGET, LADDER_BUDGET, DELTA = 8000, 3000, 1e-4
KC = {"tetra4": 0.2206132, "corner3": 0.2205794, "starcube": 0.218638}        # critical points (paper_3d_kc.py)
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, f"branch_{SET}.log")


def cubes(shifts):
    return sorted({(a + i, b + j, c + k) for a, b, c in shifts for i in (0, 1) for j in (0, 1) for k in (0, 1)})


SETS = {"tetra4": [cubes([(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)])],
        "corner3": [cubes([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])],
        "starcube": [star(3), box(2, 2, 2)]}


def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


def rescaled(x, factor):
    """The same state with all odd correlators multiplied by factor (first-order change of the magnetization)."""
    y = np.array(x, float); y[ODD] *= factor; return y


def fixed(K, mf, x0, tag=""):
    """State with the magnetization held at mf; returns (result, h/m) or None."""
    t = time.time()
    if x0 is not None and abs(x0[1]) > 0: x0 = rescaled(x0, mf / abs(x0[1]))
    r = solve_ok(M, K, m_fixed=mf, xi0=x0, max_passes=LADDER_BUDGET, verbose=False)
    if r is None:
        log(f"    K = {K:.6f}, m fixed {mf:.6f}: no solution ({time.time() - t:.0f} s) {tag}"); return None
    log(f"    K = {K:.6f}, m fixed {mf:.6f}: h/m = {r.h / mf:+.4e}  CG {r.n_cg}  max|R| = {r.residual:.0e}  ({time.time() - t:.0f} s) {tag}")
    return r, r.h / mf


t0 = time.time()
M = CVM(SETS[SET], Lattice(3, "Oh"), name=SET, symmetrize=True, engine=ENGINE)
ODD = (np.asarray(M.size) % 2 == 1)
log(f"=== {SET}: unknowns {M.n_unknowns}, kernel {M.kernel.name}, tables {time.time() - t0:.0f} s; temperatures {TEMPS}")
fname = lambda T: os.path.join(OUT, f"branch_{SET}_T{T:.3f}.npy")
prev = None                                             # (T, xi) of the last ordered solution
for T in TEMPS:
    K = 1.0 / T; t1 = time.time()
    if os.path.exists(fname(T)) and len(np.load(fname(T))) == M.ntypes:
        prev = (T, np.load(fname(T))); log(f"T = {T}: already done, m = {abs(prev[1][1]):.7f}"); continue
    R = None
    if prev is None:
        # (1) paramagnetic state at K with a small magnetization
        f = os.path.join(OUT, f"kc_{SET}_xi_lo.npy"); x = None
        if os.path.exists(f) and len(np.load(f)) == M.ntypes:
            x = np.load(f); log(f"T = {T}: start from the saved state near K_c ({os.path.basename(f)})")
        else:
            log(f"T = {T}: no saved state near K_c, walk in K from 0.15")
            for Kw in (0.15, 0.18, 0.20, 0.21, 0.215, 0.22):
                if Kw < K:
                    g = fixed(Kw, DELTA, x)
                    if g is None: break
                    x = g[0].xi
        ga = fixed(K, DELTA, x)
        if ga is None: log(f"T = {T}: FAILED at the first point"); sys.exit(1)
        if ga[1] > 0: log(f"T = {T}: h/m > 0, this temperature is above T_c of the approximation; choose a lower T1"); sys.exit(1)
        # (2) ladder in the fixed magnetization until the field changes sign (or nearly vanishes), then h = 0
        lad = os.path.join(OUT, f"branch_{SET}_ladder.npy"); pts = [(DELTA, ga[1])]; lo = (DELTA, ga[1], ga[0].xi); hi = None
        if os.path.exists(lad):
            d = np.load(lad, allow_pickle=True).item()
            if d["T"] == T and len(d["xi"]) == M.ntypes:
                pts = d["pts"]; lo = (pts[-1][0], pts[-1][1], d["xi"]); log(f"    ladder resumed at m = {lo[0]:.4f}")
        est = lambda: None if len(pts) < 2 or pts[-1][1] <= pts[-2][1] else pts[-1][0] ** 2 - pts[-1][1] * (pts[-1][0] ** 2 - pts[-2][0] ** 2) / (pts[-1][1] - pts[-2][1])
        fails = 0; m0 = None
        while hi is None:
            q = est()                                          # root of h/m, linear in m^2 through the last two points
            if q is not None and q > 0 and math.sqrt(q) < 1.03 * lo[0]:
                m0 = math.sqrt(q); break                       # the field has nearly vanished: go to h = 0
            m = min(0.9, lo[0] * (2.0 if lo[0] < 0.1 else 1.5 if lo[0] < 0.25 else 1.25)) if lo[0] > DELTA else 0.05
            if q is not None and q > 0: m = min(m, 1.06 * math.sqrt(q))        # do not overshoot the expected root
            m = lo[0] + (m - lo[0]) * 0.5 ** fails
            g = fixed(K, m, lo[2])
            if g is None:
                fails += 1
                if fails > 6: log(f"T = {T}: FAILED in the ladder at m = {m:.4f}"); sys.exit(1)
                continue
            fails = max(0, fails - 1)
            if g[1] > 0: hi = (m, g[1], g[0].xi)
            else:
                lo = (m, g[1], g[0].xi); pts.append((m, g[1])); np.save(lad, dict(T=T, pts=pts, xi=g[0].xi))
        if m0 is None:
            m0 = math.sqrt(lo[0] ** 2 + (hi[0] ** 2 - lo[0] ** 2) * lo[1] / (lo[1] - hi[1]))
            log(f"    field changes sign between m = {lo[0]:.4f} and {hi[0]:.4f}; estimate of the spontaneous magnetization {m0:.4f}")
        else:
            log(f"    field nearly vanishes at m = {lo[0]:.4f}; estimate of the spontaneous magnetization {m0:.4f}")
        near = lo if hi is None or abs(lo[1]) < abs(hi[1]) else hi
        R = solve_ok(M, K, h=0.0, xi0=rescaled(near[2], m0 / near[0]), max_passes=BUDGET, verbose=False); how = "entered from the critical point"
        if R is None or abs(R.m) < 1e-3:
            R = solve_ok(M, K, h=0.0, xi0=near[2], max_passes=BUDGET, verbose=False)
    else:
        # (3) continuation in temperature at h = 0
        Ta, xa = prev; todo = [T]; how = "continuation in T"
        while todo:
            Tn = todo[0]; ratio = math.sqrt(max(1.0 / Tn - KC[SET], 1e-9) / max(1.0 / Ta - KC[SET], 1e-9))
            x0 = rescaled(xa, min(max(ratio, 1.0), 1.5)) if abs(xa[1]) < 0.45 else xa          # near T_c: m ~ sqrt(K - K_c)
            r = solve_ok(M, 1.0 / Tn, h=0.0, xi0=x0, max_passes=BUDGET, verbose=False)
            if r is None and x0 is not xa: r = solve_ok(M, 1.0 / Tn, h=0.0, xi0=xa, max_passes=BUDGET, verbose=False)
            if r is None or abs(r.m) < 1e-3:
                if len(todo) > 4: break
                todo.insert(0, 0.5 * (Ta + Tn)); log(f"    step to T = {Tn:.4f} failed; trying T = {todo[0]:.4f} first"); continue
            Ta, xa = Tn, r.xi; todo.pop(0); R = r if Tn == T else None
    if R is None or abs(R.m) < 1e-3:
        log(f"T = {T}: NO ordered solution ({time.time() - t1:.0f} s)"); sys.exit(1)
    log(f"T = {T} (K = {K:.6f}): m = {abs(R.m):.7f}  beta f = {R.beta_f:.10f}  <ss> = {R.xi[2]:.6f}  max|R| = {R.residual:.0e}  CG {R.n_cg}  [{how}]  ({time.time() - t1:.0f} s)")
    np.save(fname(T), R.xi); prev = (T, R.xi)
log(f"total {time.time() - t0:.0f} s")
