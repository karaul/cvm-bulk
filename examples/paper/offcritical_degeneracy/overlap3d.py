"""Overlap identity on the simple cubic lattice: the block 2x2x3 in three orientations against one orientation and the cube."""
import sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from cvm_bulk import CVM, Lattice, box, overlap, solve_ok, critical_point
Oh = Lattice(3, "Oh"); D4h = Lattice(3, "D4h")
bz = box(2, 2, 3); bx = box(3, 2, 2); by = box(2, 3, 2)
print("overlap of the block along z with the block along x:", [len(c) for c in overlap([bz], [bx])], "sites;", sorted(overlap([bz], [bx])[0]))
print("overlap of {z, x} with the block along y:", [len(c) for c in overlap([bz, bx], [by])])
M1 = CVM([bz], D4h, engine="auto", verbose=False); M3 = CVM([bz], Oh, symmetrize=True, engine="auto", verbose=False); Mc = CVM([box(2, 2, 2)], Oh, engine="auto", verbose=False)
print("unknowns: block, one orientation", M1.n_unknowns, "; three orientations", M3.n_unknowns, "; cube", Mc.n_unknowns)
print("entropy, one orientation:   ", M1.entropy_formula()); print("entropy, three orientations:", M3.entropy_formula()); print("entropy, cube:              ", Mc.entropy_formula())
for K in (0.15, 0.18, 0.20, 0.21):
    out = []
    for M in (M1, Mc, M3):
        r = solve_ok(M, K); out.append(None if r is None else r.beta_f)
    f1, fc, f3 = out
    if None in out: print(f"K = {K}: no solution for", [n for n, v in zip(("block", "cube", "three orientations"), out) if v is None]); continue
    print(f"K = {K}: beta f  block {f1:.10f}   cube {fc:.10f}   three orientations {f3:.10f}   3 f(block) - 2 f(cube) = {3 * f1 - 2 * fc:.10f}   remainder {f3 - (3 * f1 - 2 * fc):+.2e}"
          f"   [f3 - f1 = {f3 - f1:+.3e}, 2 (f1 - fc) = {2 * (f1 - fc):+.3e}]")
for name, M, start in (("cube", Mc, 0.15), ("block, one orientation", M1, 0.15), ("block, three orientations", M3, 0.15)):
    t0 = time.time(); bc, info = critical_point(M, start, step=0.005, tol=1e-8, verbose=False)
    print(f"{name}: K_c = " + (f"{bc:.6f}" if bc else f"not found: {info}") + f"  [{time.time() - t0:.0f} s]", flush=True)
