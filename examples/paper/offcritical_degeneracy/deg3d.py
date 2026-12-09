"""Simple cubic lattice, block 2x2x3 in three orientations: where the solutions are lost.
(1) disordered solution (m fixed 1e-4) continued in K; (2) solution at fixed magnetisation m continued in K: K_loss(m);
(3) branch of the isotherm from the pure phase, followed in the field down to h = 0."""
import sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, box, Divergence
from cvm_bulk.isotherm import field_walk
M = CVM([box(2, 2, 3)], Lattice(3, "Oh"), symmetrize=True, engine="auto", verbose=False)
pt = M.type_of([(0, 0, 0), (0, 0, 1)])
print(f"block 2x2x3, three orientations: unknowns {M.n_unknowns}; entropy {M.entropy_formula()}", flush=True)
RES_OK, STEP0, STEP_MIN, KMAX = 1e-7, 0.004, 1e-5, 0.45
def loss(m, K0=0.15):
    K = K0; step = STEP0; xi = None; good = None
    while step >= STEP_MIN and K <= KMAX:
        try:
            r = M.solve(K, m_fixed=m, xi0=xi, verbose=False, max_passes=6000)
            ok = r.converged and r.residual < RES_OK
        except Divergence:
            ok = False
        if ok:
            good = (K, r); xi = r.xi; K += step
        else:
            K = good[0] if good else K0; step /= 2; K += step
    return good
t0 = time.time()
print("fixed magnetisation: last K with a solution, h/m and nearest-neighbour correlation there")
res = {}
for m in ((1e-4, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9) if "walk" not in sys.argv else ()):
    g = loss(m)
    if g is None: print(f"  m = {m}: no starting solution at K = 0.15"); continue
    res[m] = g[0]
    print(f"  m = {m:<6g}: K_loss = {g[0]:.5f}" + ("  (limit of the scan)" if g[0] >= KMAX - STEP0 else "") + f"   h/m = {g[1].h / m:+.5f}   xi_nn = {g[1].xi[pt]:.4f}   [{time.time() - t0:.0f} s]", flush=True)
if res: mtop = min(res, key=res.get); print(f"top of the region: K_g = {res[mtop]:.5f} at m = {mtop}")
print("branch from the pure phase (strong field -> h = 0)")
for K in (0.20, 0.21, 0.215, 0.22, 0.23, 0.24, 0.25, 0.26, 0.28, 0.30, 0.32, 0.35, 0.40):
    try:
        w = field_walk(M, K, verbose=False)
        print(f"  K = {K:.3f}: " + (f"reaches h = 0, m = {w.result.m:.6f}" if w.reached else f"ends at h = {w.h_end:.5f}, m = {w.result.m:.5f}") + f"   [{time.time() - t0:.0f} s]", flush=True)
    except Exception as e:
        print(f"  K = {K:.3f}: {type(e).__name__}: {str(e)[:80]}", flush=True)

def arrives(K):
    try:
        w = field_walk(M, K, verbose=False); return w.reached, w
    except Exception:
        return False, None
lo, hi = None, None
grid = [0.215 + 0.005 * i for i in range(0, 20)]
for K in grid:
    ok, w = arrives(K)
    if ok: hi = K; break
    lo = K
if hi is not None and lo is not None:
    while hi - lo > 2e-4:
        mid = 0.5 * (lo + hi); ok, w = arrives(mid)
        if ok: hi = mid
        else: lo = mid
    ok, w = arrives(hi)
    print(f"the branch from the pure phase reaches h = 0 for K >= {hi:.4f} (not at {lo:.4f}); there m = {w.result.m:.5f}, xi_nn = {w.result.xi[pt]:.4f}", flush=True)
