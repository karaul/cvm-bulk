"""Обратная восприимчивость h/m (m = 1e-4) наборов tri(3) и 2x3 при проходе через область резкого роста <ss>."""
import sys
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
for name, b, grid in (("tri(3)", [tri(3)], [0.20, 0.21] + [round(0.220 + 0.001 * k, 4) for k in range(9)] + [0.2285, 0.229, 0.2292, 0.2294, 0.2296, 0.2298, 0.230, 0.232, 0.24, 0.26, 0.30]),
                      ("2x3", [rect(2, 3)], [0.20, 0.21] + [round(0.220 + 0.001 * k, 4) for k in range(17)] + [0.238, 0.24, 0.245, 0.26, 0.30])):
    m = CVM(b, T, symmetrize=True, engine="auto", verbose=False); nn = m.pair_types[0]
    xs = m.solve(grid[0], method="full").xi; xm = None
    print(f"\n{name}\n  beta     <ss>(m=0)   h/m at m = 1e-4")
    for beta in grid:
        s = m.solve(beta, xi0=xs, method="full"); xs = s.xi
        x0 = xs.copy() if xm is None else xm
        try:
            r = m.solve(beta, xi0=x0, m_fixed=1e-4, method="full"); ok = r.converged and r.residual < 1e-9
        except Divergence:
            ok = False
        if not ok:                                    # старт от симметричного решения при том же beta
            x0 = xs.copy(); x0[m.size % 2 == 1] = 1e-4 ** m.size[m.size % 2 == 1]
            try:
                r = m.solve(beta, xi0=x0, m_fixed=1e-4, method="full"); ok = r.converged and r.residual < 1e-9
            except Divergence:
                ok = False
        if ok: xm = r.xi
        print(f"  {beta:.4f}   {s.xi[nn]:.5f}     " + (f"{r.h / 1e-4:+.6f}   <ss> = {r.xi[nn]:.5f}" if ok else "no solution"))

