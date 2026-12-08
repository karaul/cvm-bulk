"""Triangular lattice, rhombus 4x4: spontaneous magnetization at beta = 0.35 (empty cell of the magnetization table)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sys, time
from cvm_bulk import CVM, Lattice, box, solve_along, exact
BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.35
TR = Lattice(2, "D6", kind="triangular")
for sym in (True, False):
    t = time.time(); m = CVM([box(4, 4)], TR, symmetrize=sym, engine="auto")
    print(f"rhombus 4x4, symmetrize={sym}: unknowns {m.n_unknowns}, s/k = {m.entropy_formula()}, tables {time.time()-t:.0f} s", flush=True)
    if m.n_unknowns == 14121: break
for start in ("isotherm", None):
    t = time.time()
    try:
        lv = solve_along(TR, BETA, basics=[box(4, 4)], symmetrize=sym, engine="auto", ordered=True, start=start, models=None, max_passes=20000, verbose=True)
    except Exception as e:
        print("start", start, "failed:", repr(e)[:200]); continue
    r = lv[-1][1]
    if r is not None:
        print(f"start={start}: beta = {BETA}: m = {abs(r.m):.8f} (exact {exact.magnetization_triangular(BETA):.8f}), beta f = {r.beta_f:.10f}, max|R| = {r.residual:.0e}, CG {r.n_cg}, {time.time()-t:.0f} s", flush=True)
        break
    print(f"start={start}: no solution ({time.time()-t:.0f} s)", flush=True)
