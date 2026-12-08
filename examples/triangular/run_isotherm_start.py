"""Штатный ход вдоль изотермы (start="isotherm", cvm_bulk.field_walk) для ромба 4x4 на треугольной решетке."""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
m = CVM([box(4, 4)], T, symmetrize=True, engine="auto", verbose=False)
print(f"rhombus 4x4: {m.n_unknowns} unknowns, engine {m.engine}")
for beta in (0.28, 0.30):
    t0 = time.time(); r = m.solve(beta, m0=0.9, start="isotherm")
    print(f"beta {beta}: m = {r.m:.8f}, beta f = {r.beta_f:.10f}, max|R| = {r.residual:.0e}, start {r.info['start']}, "
          f"passes {r.info['isotherm_passes']}, {time.time() - t0:.0f}s; exact m {exact.magnetization_triangular(beta):.8f}")
    print("   (h, m): " + ", ".join(f"({h:.4f}, {mm:.6f})" for h, mm in r.info["isotherm"]), flush=True)
