"""A rectangle a x b in BOTH orientations on the square lattice: the point where the susceptibility of the
disordered state diverges, the end of the disordered solution, and the ordered solution that branches off,
followed upwards in K = beta J until it ends.

For 2 x 3 this is the approximation A5 of Kikuchi and Brush (1967).  The susceptibility diverges at a regular
point, but the ordered solution exists in a narrow interval above it only: the branch reaches a turning point
(dm/dK -> infinity) and there is no ordered solution beyond.
Usage: python run_both_orientations.py a b [engine]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import math
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, critical_point, exact

A, B = int(sys.argv[1]), int(sys.argv[2]); ENGINE = sys.argv[3] if len(sys.argv) > 3 else "auto"
M = CVM([rect(A, B)], Lattice(2, "D4"), symmetrize=True, engine=ENGINE, verbose=False)
ODD = np.asarray(M.size) % 2 == 1; NN = M.type_of([(0, 0), (0, 1)])
print(f"{A}x{B} in both orientations: unknowns {M.n_unknowns}, entropy per site {M.entropy_formula()}", flush=True)
kc, _ = critical_point(M, 0.38, tol=1e-10, verbose=False)
print(f"susceptibility of the disordered state diverges at K_c = {kc:.9f}, H = exp(2 K_c) = {math.exp(2 * kc):.6f}", flush=True)


def resc(x, f):
    y = np.array(x, float); y[ODD] *= f; return y


# disordered solution above K_c (held at m = 1e-6)
x = None; K = 0.40; step = 0.005; last = None
while K < 0.60 and step > 1e-8:
    r = solve_ok(M, K + step, m_fixed=1e-6, xi0=x, verbose=False)
    if r is None: step *= 0.5; continue
    K += step; x = r.xi; last = (K, r.h / 1e-6)
print(f"disordered solution: last point K = {last[0]:.7f}, h/m = {last[1]:+.2e}" + ("  (the solution ends)" if step <= 1e-8 else ""), flush=True)
# ordered solution slightly above K_c: zero of the field at fixed magnetization, then h = 0
K = kc + 5e-5; x = solve_ok(M, K, m_fixed=1e-4, verbose=False).xi; m = 0.01
x = solve_ok(M, K, m_fixed=m, xi0=resc(x, m / 1e-4), verbose=False).xi
while True:
    r = solve_ok(M, K, m_fixed=m * 1.05, xi0=resc(x, 1.05), verbose=False); m *= 1.05; x = r.xi
    if r.h > 0: break
r = solve_ok(M, K, h=0.0, xi0=x, verbose=False); x = r.xi
print(f"ordered solution followed upwards in K:\n   K = {K:.8f} (K_c + 5e-05): m = {abs(r.m):.6f}", flush=True)
step = 1e-4; prev = None; nxt = K; mmax = (abs(x[1]), K); n = 0
while step > 2e-9 and K < 0.60:
    q = None
    if prev is not None:
        g = x + (x - prev[1]) * (step / (K - prev[0])); g[0] = 1.0; q = solve_ok(M, K + step, h=0.0, xi0=g, verbose=False)
    if q is None: q = solve_ok(M, K + step, h=0.0, xi0=x, verbose=False)
    if q is None or abs(q.m) < 1e-3 or abs(abs(q.m) - abs(x[1])) > 0.01:
        step *= 0.5; continue
    prev = (K, x); K += step; x = q.xi; n += 1
    if abs(x[1]) > mmax[0]: mmax = (abs(x[1]), K)
    if K >= nxt or step < 1e-6 and n % 4 == 0:
        print(f"   K = {K:.8f}: m = {abs(q.m):.6f} (exact {exact.magnetization_2d(K):.6f}), <ss> = {q.xi[NN]:.6f}, dm/dK = {(abs(x[1]) - abs(prev[1][1])) / (K - prev[0]):9.1f}", flush=True)
        nxt = K + (5e-4 if B * A > 6 else 5e-5)
    if step < 1e-4: step = min(step, 1e-4)
print(f"end of the ordered solution: K = {K:.7f} = K_c + {K - kc:.3e}, m = {abs(x[1]):.4f}; largest m on the branch {mmax[0]:.4f} at K = {mmax[1]:.6f}")
