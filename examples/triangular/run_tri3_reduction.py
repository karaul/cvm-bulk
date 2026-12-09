import sys, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
from cvm_bulk.lattice import apply
D6 = Lattice(2, "D6", kind="triangular")
ref = normalize(tri(3))
D3 = [op for op in D6.ops if normalize(apply(op, c) for c in tri(3)) == ref]
T = Lattice(2, group=D3, kind="triangular")
M = CVM([tri(3)], T, engine="auto", verbose=False)
print("tri(3):", sorted(tri(3)), "unknowns", M.n_unknowns)
S = lambda th: float(-(th * np.log(th)).sum())
ups = [[(0,0),(1,0),(1,1)], [(1,0),(2,0),(2,1)], [(1,1),(2,1),(2,2)]]
down = [(1,0),(1,1),(2,1)]
bonds = [[(1,0),(1,1)], [(1,0),(2,1)], [(1,1),(2,1)]]
for beta in (0.22, 0.26, 0.30, 0.35):
    w = field_walk(M, beta, verbose=False); r = w.result
    if not w.reached: print(beta, "branch does not reach h=0"); continue
    xi = r.xi
    S6 = S(M.cluster_theta(sorted(tri(3)), xi))
    Sup = [S(M.cluster_theta(u, xi)) for u in ups]; Sd = S(M.cluster_theta(down, xi)); Sb = [S(M.cluster_theta(b, xi)) for b in bonds]
    a = plaquette.solution(beta, h=0.0, m0=0.9 if beta > plaquette.beta_c(6) else 0.0, z=6)
    print(f"beta {beta}: m = {r.m:.10f}  algebraic triangle m = {a['m']:.10f}  S6 - (3Sup + Sdown - 3Sbond) = {S6 - (sum(Sup) + Sd - sum(Sb)):.2e}"
          f"   Sup - Sdown = {Sup[0]-Sd:.2e}   beta f = {r.beta_f:.10f}")
