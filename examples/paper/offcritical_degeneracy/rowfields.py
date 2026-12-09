"""Effective fields of pairs of sites in one row of the strip 2xn against their separation r."""
import math, sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_along, fwht
mode, K, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
SQ = Lattice(2, "D4"); traj = [[rect(2, k)] for k in range(2, N + 1)]
models = [CVM(b, SQ, engine="auto", verbose=False) for b in traj]
out = solve_along(SQ, K, trajectory=traj, models=models, ordered=(mode == "ord"), m0=0.9, engine="auto", verbose=False, res_ok=1e-6)
mu = math.log(1 / math.tanh(K)) - 2 * K
target = math.exp(-mu) if mu > 0 else math.exp(-2 * abs(mu))
print(f"{mode} K = {K}: exp(-1/xi) = {target:.4f}")
for M, r in out:
    n = len(M.basics[0]) // 2
    if r is None: print(f"n = {n}: no solution"); break
    if n not in (6, 8, 9, 10, N): continue
    cells = [(0, c) for c in range(n)] + [(1, c) for c in range(n)]
    th = M.cluster_theta(cells, r.xi); eta = fwht(np.log(th)) / len(th)
    for start, label in ((0, "from the end"), ((n - 1) // 2, "from the middle")):
        vals = []
        for rr in range(1, n - start):
            vals.append(float(eta[(1 << start) | (1 << (start + rr))]))
        print(f"n = {n:2d}, pair (0,{start})-(0,{start}+r), {label}: " + " ".join(f"{v:.3e}" for v in vals))
        print(f"            ratios eta(r+1)/eta(r), r = 2..: " + " ".join(f"{vals[i + 1] / vals[i]:.3f}" for i in range(1, len(vals) - 1)))
