"""Critical points of the sets with crosses and other non-rectangular clusters (rows for the table of critical points)."""
import sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from cvm_bulk import CVM, Lattice, rect, cross, remove, from_ascii, critical_point, exact
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4")
r34c = remove(rect(3, 4), [(0, 0), (0, 3), (2, 0), (2, 3)])
r35c = remove(rect(3, 5), [(0, 0), (0, 4), (2, 0), (2, 4)])
s44d = remove(rect(4, 4), [(0, 0), (3, 3)])
diamond = from_ascii("..o..\n.ooo.\nooooo\n.ooo.\n..o..")      # the 5x5 cross of the note: sites with |x| + |y| <= 2
SETS = [("3x4 without corners, both orientations", [r34c], True, SQ),
        ("cross 4x4 + 3x3", [cross(4), rect(3, 3)], True, SQ),
        ("3x5 without corners (both) + cross 4x4", [r35c, cross(4)], True, SQ),
        ("cross 5x5 + cross 4x4", [diamond, cross(4)], True, SQ),
        ("cross 5x5 + 3x4 + 4x3", [diamond, rect(3, 4)], True, SQ),
        ("4x4 without two opposite corners, both orientations", [s44d], True, SQ),
        ("4x4 without two opposite corners, one orientation (D2d)", [s44d], False, Lattice(2, "D2d")),
        ("4x4 without two opposite corners, one orientation (D4 types)", [s44d], False, SQ)]
only = sys.argv[1:]
for name, basics, sym, lat in SETS:
    if only and not any(o in name for o in only): continue
    t0 = time.time()
    try:
        M = CVM(basics, lat, symmetrize=sym, engine="auto", verbose=False)
        bc, info = critical_point(M, 0.40, step=0.005, tol=1e-9, verbose=False, method="full" if M.n_unknowns <= 4000 else "newton")
        print(f"{name}: sites {max(len(b) for b in basics)}, unknowns {M.n_unknowns}, (beta J)_c = " + (f"{bc:.6f}, deviation {100 * (KS - bc) / KS:.2f} %" if bc else f"not found {info}") + f"   [{time.time() - t0:.0f} s]", flush=True)
    except Exception as e:
        print(f"{name}: ERROR {type(e).__name__}: {e}   [{time.time() - t0:.0f} s]", flush=True)
