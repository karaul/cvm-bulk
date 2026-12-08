"""Table T1 (part): compact shapes against strips at equal number of sites, square lattice."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import sys, time
from cvm_bulk import CVM, Lattice, rect, cross, star, remove, critical_point, exact
SQ = Lattice(2, "D4"); KS = exact.BETA_C_2D
cases = [("2x2", [rect(2, 2)], False), ("K1 + 2x2", [star(2), rect(2, 2)], False),
         ("2x3 (one orientation)", [rect(2, 3)], False), ("2x3 (both)", [rect(2, 3)], True),
         ("2x4 (one orientation)", [rect(2, 4)], False), ("2x4 (both)", [rect(2, 4)], True),
         ("3x3 without one corner", [remove(rect(3, 3), [(0, 0)])], True),
         ("3x3", [rect(3, 3)], False),
         ("2x6 (one orientation)", [rect(2, 6)], False),
         ("cross 4x4 (12 sites)", [cross(4)], False),
         ("3x4 (both)", [rect(3, 4)], True)]
print("set                         sites  unknowns  K_c         (K*-K_c)/K* %   entropy formula")
for name, basics, sym in cases:
    t = time.time(); m = CVM(basics, SQ, symmetrize=sym, engine="auto")
    kc = critical_point(m, 0.30, verbose=False)[0]
    print(f"{name:27s} {max(len(b) for b in basics):3d}  {m.n_unknowns:8d}  " + (f"{kc:.6f}    {100*(KS-kc)/KS:6.3f}" if kc else "none              ")
          + f"         {m.entropy_formula()}   [{time.time()-t:.1f} s]", flush=True)
