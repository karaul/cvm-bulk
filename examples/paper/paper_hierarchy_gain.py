"""Reduction 2x(n+1) -> 2xn: the functional of the larger approximation on the maximum-entropy extension of the smaller
solution.  delta_n = 2 S[1xn] - S[1x(n-1)] - S[1x(n+1)] of the row of the extension = I(end ; end | sites between)."""
import math, sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok
SQ = Lattice(2, "D4")
def ent(p):
    p = np.asarray(p).ravel(); p = p[p > 0]; return float(-(p * np.log(p)).sum())
def marg(t, keep, n):
    """marginal of an array over 2^n configurations (bit k = site k) on the sites keep (new bit j = keep[j])"""
    out = np.zeros(1 << len(keep))
    for c in range(1 << n):
        d = 0
        for j, k in enumerate(keep): d |= ((c >> k) & 1) << j
        out[d] += t[c]
    return out
def delta(n, K, h=0.0):
    M = CVM([rect(2, n)], SQ, verbose=False)
    r = solve_ok(M, K, h=h, res_ok=1e-9)
    cells = [(0, c) for c in range(n)] + [(1, c) for c in range(n)]          # bits 0..n-1 top row, n..2n-1 bottom row
    th = M.cluster_theta(cells, r.xi)
    N = n + 1                                                                 # extension to 2x(n+1): sites top 0..n, bottom N..2N-1
    A = [c for c in range(n)] + [N + c for c in range(n)]                      # first n columns
    B = [c + 1 for c in range(n)] + [N + c + 1 for c in range(n)]              # last n columns
    Cs = [c for c in range(1, n)] + [N + c for c in range(1, n)]               # n-1 columns between
    thC = marg(th, [c + 1 for c in range(n - 1)] + [n + c + 1 for c in range(n - 1)], 2 * n)   # marginal of theta_A on the last n-1 columns
    ext = np.zeros(1 << (2 * N))
    for c in range(1 << (2 * N)):
        a = sum(((c >> k) & 1) << j for j, k in enumerate(A)); b = sum(((c >> k) & 1) << j for j, k in enumerate(B))
        cc = sum(((c >> k) & 1) << j for j, k in enumerate(Cs))
        ext[c] = th[a] * th[b] / thC[cc]
    assert abs(ext.sum() - 1) < 1e-12
    row = marg(ext, list(range(N)), 2 * N)                                    # top row of the extension, n+1 sites
    S_np1 = ent(row); S_n = ent(marg(row, list(range(n)), N)); S_nm1 = ent(marg(row, list(range(1, n)), N)) if n > 1 else 0.0
    d = 2 * S_n - S_nm1 - S_np1
    return d, r
print("  K     n   delta_n = I(ends | between)   tanh^8(K)/2     beta f_n - beta f_(n+1)")
for K in (0.05, 0.10, 0.20, 0.30, 0.40):
    for n in (2, 3):
        d, r = delta(n, K)
        M2 = CVM([rect(2, n + 1)], SQ, verbose=False); r2 = solve_ok(M2, K, res_ok=1e-9)
        gain = r.beta_f - r2.beta_f
        est = math.tanh(K) ** 8 / 2 if n == 2 else float("nan")
        print(f" {K:.2f}   {n}   {d:.4e}                 {est:.4e}       {gain:.4e}   ratio gain/delta {gain / d:.3f}")
d, r = delta(2, 0.30, h=0.1)
print("K = 0.30, h = 0.1 (beta h = 0.03), n = 2: delta =", f"{d:.3e}")
