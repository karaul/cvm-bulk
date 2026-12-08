"""Параллелограммы 2x5 и 2x6: порог beta, с которого ветвь от чистой фазы перестает доходить до h = 0
(метод Ньютона-Крылова; деление пополам до 1e-4), и поле обрыва при нескольких beta."""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
for n in [int(a) for a in sys.argv[1:]] or [5, 6]:
    t0 = time.time(); m = CVM([rect(2, n)], T, symmetrize=True, engine="auto", verbose=False)
    print(f"\n=== 2x{n}: {m.n_unknowns} unknowns, engine {m.engine}, method newton", flush=True)
    walk = lambda b: field_walk(m, b, verbose=False)
    lo = hi = None
    for b in (0.18, 0.19, 0.20, 0.21, 0.22):
        w = walk(b); print(f"  {b:.3f}  reaches h = 0: {'yes' if w.reached else 'no '}  m = {w.result.m:.6f}  field at the end {w.h_end:.6f}  [{time.time()-t0:.0f}s]", flush=True)
        if w.reached: lo = b
        elif hi is None: hi = b
        if hi is not None: break
    if lo is not None and hi is not None:
        while hi - lo > 1e-4 and time.time() - t0 < 200:
            mid = 0.5 * (lo + hi); w = walk(mid)
            if w.reached: lo = mid
            else: hi = mid
        w = walk(hi)
        print(f"  the branch stops reaching h = 0 between beta = {lo:.5f} and {hi:.5f}; at {hi:.5f} it ends at h = {w.h_end:.5f}, m = {w.result.m:.5f}  [{time.time()-t0:.0f}s]", flush=True)
    for b in (0.25, 0.30):
        if time.time() - t0 > 260: break
        w = walk(b); print(f"  {b:.3f}  reaches h = 0: {'yes' if w.reached else 'no '}  m = {w.result.m:.6f}  field at the end {w.h_end:.6f}  [{time.time()-t0:.0f}s]", flush=True)

