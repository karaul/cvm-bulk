"""Binodal (coexistence curve) as a loop over isotherms.

For each temperature below the critical point of the approximation, the branch of the isotherm that starts
from the dense phase is followed in the field down to h = 0 (`field_walk`: a hot point in a strong field, a
path in beta at that field, then a path in the field at the target beta). Its end at h = 0 is the binodal:
theta_A = (1 + m)/2 and, by symmetry, 1 - theta_A. The walks share their path in beta (it is cached in the
model), so each new isotherm costs only its path in the field.

The exact spontaneous magnetization of the square lattice (Onsager, Yang) is printed for comparison.

    python binodal_isotherms.py                  # 2x2, 2x3 and 2x4
    python binodal_isotherms.py 3x3              # any rectangle m x n
Runs in a few seconds with the compiled kernel.
"""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, critical_point, field_walk

names = sys.argv[1:] or ["2x2", "2x3", "2x4"]
ratios = [1.005, 1.01, 1.02, 1.05, 1.10, 1.15, 1.20, 1.30, 1.40, 1.50, 1.60]   # beta / beta_c of each isotherm


def m_exact(beta):
    """Spontaneous magnetization of the square-lattice Ising model (J = 1)."""
    s = math.sinh(2 * beta)
    return (1 - s ** -4) ** 0.125 if s > 1 else 0.0


for name in names:
    a, b = (int(x) for x in name.split("x"))
    model = CVM([rect(a, b)], Lattice(2, "D4"), engine="auto", verbose=False)
    beta_c, _ = critical_point(model, 0.35)
    print(f"\n{name}: beta_c J = {beta_c:.6f} (exact 0.440687)")
    print(f"{'beta/beta_c':>11} {'1/(beta J)':>10} {'theta_A':>9} {'1-theta_A':>9} {'m':>9} {'m exact':>9} {'walk pts':>8}")
    for ratio in ratios:
        beta = ratio * beta_c
        w = field_walk(model, beta)                  # one isotherm: branch from the dense phase to h = 0
        if not w.reached:
            print(f"{ratio:11.3f}  branch did not reach h = 0: {w.note}")
            continue
        m = w.result.m
        print(f"{ratio:11.3f} {1 / beta:10.5f} {(1 + m) / 2:9.5f} {(1 - m) / 2:9.5f} {m:9.6f} {m_exact(beta):9.6f} {len(w.points):8d}")
