"""tri(3) и 2x3: точный нуль обратной восприимчивости и упорядоченное решение при h = 0 (старт от решения шестиугольника)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
H = CVM([hexagon()], T, symmetrize=True, engine="auto", verbose=False)
for name, b in (("tri(3)", [tri(3)]), ("2x3", [rect(2, 3)])):
    m = CVM(b, T, symmetrize=True, engine="auto", verbose=False)
    bc, info = critical_point(m, 0.20, step=0.001, method="full", verbose=False)
    print(f"\n{name}: zero of h/m at beta = {bc:.6f}" if bc else f"\n{name}: {info}")
    print("  beta   ordered: m, beta f              | symmetric: beta f   | f_ord - f_sym")
    xs = m.solve(0.20, method="full").xi
    for beta in (0.21, 0.22, 0.225, 0.23, 0.24, 0.25, 0.27, 0.30):
        s = m.solve(beta, xi0=xs, method="full"); xs = s.xi
        r = None
        for h in (0.3, 0.1, 0.03, 0.0):
            r = solve_ok(H, beta, h=h, m0=0.9, xi0=None if r is None else r.xi)
        q = None
        for h in (0.3, 0.1, 0.03, 0.01, 0.0):
            try:
                q = m.solve(beta, h=h, xi0=m.start_from(H, r.xi) if q is None else q.xi, method="full")
            except Divergence:
                q = None; break
            if not (q.converged and q.residual < 1e-9):
                q = None; break
        print(f"  {beta:.3f}  " + (f"m = {q.m:.6f}, {q.beta_f:.8f}" if q else "no solution               ").ljust(30)
              + f" | {s.beta_f:.8f}        | " + (f"{q.beta_f - s.beta_f:+.2e}" if q else ""))

