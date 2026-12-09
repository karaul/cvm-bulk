"""As edge.py, with the connected part below T_c: the leading odd eigenvector of the transfer matrix (asymptotically
degenerate with the even one) is projected out of S v0, so that C_c(r) = <s(0)s(r)> - (boundary magnetisation)^2."""
import math, sys
import numpy as np
def setup(K, W):
    n = 1 << W; idx = np.arange(n)
    spins = [1 - 2 * ((idx >> b) & 1) for b in range(W)]
    e1 = np.zeros(n)
    for b in range(W - 1): e1 += spins[b] * spins[b + 1]
    d = np.exp(0.5 * K * e1); a, c = math.exp(K), math.exp(-K)
    def V2(v):
        v = v.reshape([2] * W)
        for ax in range(W):
            v0 = np.take(v, 0, axis=ax); v1 = np.take(v, 1, axis=ax)
            v = np.stack([a * v0 + c * v1, c * v0 + a * v1], axis=ax)
        return v.reshape(n)
    return n, spins, (lambda v: d * V2(d * v))
def lead(T, v, tol=1e-15, proj=None):
    lam = 0
    for it in range(20000):
        w = T(v)
        if proj is not None: w = proj(w)
        l2 = np.linalg.norm(w); w /= l2
        if abs(l2 - lam) < tol * l2 and it > 50: return l2, w
        lam = l2; v = w
    return lam, v
def edge_corr(K, W, rmax, connected):
    n, spins, T = setup(K, W)
    flip = (n - 1) - np.arange(n)                                # all spins reversed
    even = lambda v: 0.5 * (v + v[flip]); odd = lambda v: 0.5 * (v - v[flip])
    lam0, v0 = lead(T, np.ones(n) / math.sqrt(n), proj=even)
    s = spins[W - 1].astype(float); u = s * v0; m1sq = 0.0
    if connected:
        rng = np.random.default_rng(1); lam1, v1 = lead(T, odd(rng.standard_normal(n)), proj=odd)
        a = float(np.dot(v1, u)); m1sq = a * a; u = u - a * v1
        gap = lam1 / lam0
    base = u.copy(); out = []
    for r in range(1, rmax + 1):
        u = T(u) / lam0
        out.append(float(np.dot(base, u)))
    return out, m1sq
if __name__ == "__main__":
    K = float(sys.argv[1]); Ws = [int(x) for x in sys.argv[2].split(",")]; rmax = int(sys.argv[3])
    mu = math.log(1 / math.tanh(K)) - 2 * K; conn = mu < 0
    print(f"K = {K}: mu = {mu:.5f}, exp(-|mu|) = {math.exp(-abs(mu)):.4f}, exp(-2|mu|) = {math.exp(-2 * abs(mu)):.4f}, tanh^2 K = {math.tanh(K) ** 2:.5f}")
    for W in Ws:
        C, m1sq = edge_corr(K, W, rmax, conn)
        if conn: print(f"W = {W}: square of the boundary magnetisation {m1sq:.6f} (exact: see McCoy-Wu)")
        print(f"W = {W}: C(r), r = 1.. : " + " ".join(f"{x:.4e}" for x in C))
        rat = [C[i + 1] / C[i] for i in range(len(C) - 1)]
        print("        ratios C(r+1)/C(r), r = 1..: " + " ".join(f"{x:.4f}" for x in rat))
        q = [math.log(rat[i] / math.exp(-abs(mu))) / math.log((i + 1) / (i + 2)) for i in range(len(rat))]
        print("        local q, r = 1..: " + " ".join(f"{x:.3f}" for x in q))
