"""Table T1: the 4x4 square on the square lattice, critical point as the zero of the inverse susceptibility."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import time
from cvm_bulk import CVM, Lattice, rect, critical_point, exact
t = time.time(); m = CVM([rect(4, 4)], Lattice(2, "D4"), engine="auto")
print(f"4x4: unknowns {m.n_unknowns}, s/k = {m.entropy_formula()}, kernel {m.kernel.name}, tables {time.time()-t:.0f} s", flush=True)
st = {}
kc = critical_point(m, 0.38, step=0.01, verbose="all", stats=st)[0]
print(f"4x4: K_c = {kc:.6f}, deviation {100*(exact.BETA_C_2D-kc)/exact.BETA_C_2D:.3f} %, total {time.time()-t:.0f} s, stats { {k: v for k, v in st.items() if k != 'xi_lo'} }")
