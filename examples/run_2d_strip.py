"""Полоса 2xn на квадратной решетке (одна ориентация, типы по D4). Запуск: python3 run_2d_strip.py n [engine]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, rect, critical_point, exact

n = int(sys.argv[1]); engine = sys.argv[2] if len(sys.argv) > 2 else "auto"
t0 = time.time()
m = CVM([rect(2, n)], Lattice(2, "D4"), name=f"2x{n}", engine=engine)
tt = time.time() - t0
r = m.solve(0.30)
bc, info = critical_point(m, 0.38, step=0.01, tol=1e-8)
print(f"2x{n}: unknowns = {m.n_unknowns}; s/k = {m.entropy_formula()}; beta f(0.30) = {r.beta_f:.10f}; "
      + (f"(beta J)_c = {bc:.6f}  deviation {100 * (1 - bc / exact.BETA_C_2D):.2f}%" if bc else f"no critical point: {info}")
      + f"  [{m.engine}, tables {tt:.0f} s, total {time.time() - t0:.0f} s]", flush=True)
