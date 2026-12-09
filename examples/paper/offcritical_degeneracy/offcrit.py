"""Strips 2xn away from the critical point: deviation of the nearest-neighbour correlation (and of the magnetisation
below T_c) from the exact values, for the analysis of the rate of convergence.
Usage: python3 offcrit.py para|ord K N"""
import json, math, os, sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np
from scipy.special import ellipk
from cvm_bulk import CVM, Lattice, rect, solve_along, exact
def xi_nn_exact(K):
    kap = 2 * math.sinh(2 * K) / math.cosh(2 * K) ** 2
    e = -1 / math.tanh(2 * K) * (1 + (2 / math.pi) * (2 * math.tanh(2 * K) ** 2 - 1) * ellipk(kap * kap))
    return -e / 2
mode, K, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
SQ = Lattice(2, "D4"); traj = [[rect(2, k)] for k in range(2, N + 1)]
t0 = time.time(); models = [CVM(b, SQ, engine="auto", verbose=False) for b in traj]
print(f"{mode} K = {K}: tables {time.time() - t0:.0f} s; exact xi_nn = {xi_nn_exact(K):.12f}" + (f", exact m = {exact.magnetization_2d(K):.12f}" if mode == "ord" else ""), flush=True)
out = solve_along(SQ, K, trajectory=traj, models=models, ordered=(mode == "ord"), m0=0.9, engine="auto", verbose=False, res_ok=float(sys.argv[4]) if len(sys.argv) > 4 else 1e-9)
rows = []
for M, r in out:
    n = len(M.basics[0]) // 2
    if r is None: print(f"n = {n}: no solution", flush=True); break
    t1 = time.time()
    try:
        r2 = M.solve(K, xi0=r.xi, m0=0.9 if mode == "ord" else 0.0, tol=1e-13, verbose=False)
        if r2.residual <= r.residual: r = r2
    except Exception as e:
        pass
    x = float(r.xi[M.type_of([(0, 0), (0, 1)])]); d = x - xi_nn_exact(K)
    row = dict(n=n, unknowns=int(M.n_unknowns), xi_nn=x, d_nn=d, m=float(abs(r.m)), beta_f=float(r.beta_f), residual=float(r.residual))
    if mode == "ord": row["d_m"] = row["m"] - exact.magnetization_2d(K)
    rows.append(row)
    print(f"n = {n:2d}: xi_nn - exact = {d:+.6e}" + (f"   m - exact = {row['d_m']:+.6e}" if mode == "ord" else "") + f"   beta f = {r.beta_f:.12f}   max|R| = {r.residual:.0e}   [{time.time() - t0:.0f} s]", flush=True)
json.dump(dict(mode=mode, K=K, rows=rows), open(f"offcrit_{mode}_{K:.2f}.json", "w"))
