"""Check: on a lattice with D4 symmetry about a site 0 (3x3 free spins, all outer neighbours fixed +1, no field on
the centre) the straight and the bent three-site correlations through the centre coincide at h = 0 on the centre."""
import itertools, math
import numpy as np
def run(K, hc=0.0):
    Z = 0; acc = dict(straight=0.0, bent=0.0, m0=0.0)
    for s in itertools.product((1, -1), repeat=9):
        g = np.array(s).reshape(3, 3)
        E = 0.0
        for i in range(3):
            for j in range(3):
                if i + 1 < 3: E += g[i, j] * g[i + 1, j]
                if j + 1 < 3: E += g[i, j] * g[i, j + 1]
                E += g[i, j] * ((i == 0) + (i == 2) + (j == 0) + (j == 2))      # fixed + boundary
        w = math.exp(K * E + hc * g[1, 1]); Z += w
        acc["straight"] += w * g[1, 0] * g[1, 1] * g[1, 2]
        acc["bent"] += w * g[1, 0] * g[1, 1] * g[0, 1]
        acc["m0"] += w * g[1, 1]
    return {k: v / Z for k, v in acc.items()}
for K in (0.2, 0.44, 0.7):
    r = run(K); print(f"K = {K}: straight {r['straight']:.12f}  bent {r['bent']:.12f}  difference {r['straight'] - r['bent']:.1e}")
r = run(0.44, hc=0.1); print(f"K = 0.44, field 0.1 on the centre: straight {r['straight']:.8f}  bent {r['bent']:.8f}  difference {r['straight'] - r['bent']:.1e}")

def run2(K):
    Z = 0; st = 0.0; mnb = 0.0; t3 = 0.0
    for s in itertools.product((1, -1), repeat=9):
        g = np.array(s).reshape(3, 3); E = 0.0
        for i in range(3):
            for j in range(3):
                if i + 1 < 3: E += g[i, j] * g[i + 1, j]
                if j + 1 < 3: E += g[i, j] * g[i, j + 1]
                E += g[i, j] * ((i == 0) + (i == 2) + (j == 0) + (j == 2))
        w = math.exp(K * E); Z += w
        st += w * g[1, 0] * g[1, 1] * g[1, 2]; mnb += w * g[1, 0]; t3 += w * g[1, 0] * g[0, 1] * g[1, 2]
    return st / Z, mnb / Z, t3 / Z
for K in (0.2, 0.44, 0.7):
    st, mnb, t3 = run2(K)
    print(f"K = {K}: <s_j s_0 s_k> = {st:.12f}   tanh(4K)/2 (m_nb + t3) = {math.tanh(4 * K) / 2 * (mnb + t3):.12f}")
