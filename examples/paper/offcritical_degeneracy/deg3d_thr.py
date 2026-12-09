"""Simple cubic lattice, block 2x2x3 in three orientations: threshold above which the branch that starts from the
pure phase reaches zero field (bisection in K; the trivial crossing at m = 0 is excluded)."""
import sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from cvm_bulk import CVM, Lattice, box
from cvm_bulk.isotherm import field_walk
M = CVM([box(2, 2, 3)], Lattice(3, "Oh"), symmetrize=True, engine="auto", verbose=False); pt = M.type_of([(0, 0, 0), (0, 0, 1)])
def arrives(K):
    try:
        w = field_walk(M, K, verbose=False); return bool(w.reached and abs(w.result.m) > 1e-3), w
    except Exception:
        return False, None
lo, hi = 0.230, 0.240
while hi - lo > 1e-4:
    mid = 0.5 * (lo + hi); ok, w = arrives(mid)
    if ok: hi = mid
    else: lo = mid
ok, w = arrives(hi); ok2, w2 = arrives(lo)
print(f"ordered solution at h = 0 for K >= {hi:.4f}: m = {w.result.m:.5f}, xi_nn = {w.result.xi[pt]:.4f}, beta f = {w.result.beta_f:.8f};  at K = {lo:.4f} the branch ends at h = {w2.h_end:.5f}, m = {w2.result.m:.4f}")
for K in (0.25, 0.2380952381, 0.2439024390):
    ok, w = arrives(K); print(f"K = {K:.6f} (T = {1/K:.2f}): m = {w.result.m:.7f}" if ok else f"K = {K}: no")
