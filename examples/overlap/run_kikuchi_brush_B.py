"""The B_2L series of Kikuchi and Brush (J. Chem. Phys. 47, 195 (1967)) with the general solver.

Basic cluster of B_2L: a zigzag of L V's, i.e. a staircase path of 2L + 1 sites (one site wide) along one
diagonal of the square lattice, in its two phases (first step to the right or upwards); nothing along the other
diagonal.  The entropy 2 S[W] - 2 S[N] - S[E] + S[O] of the paper (W: 2L + 1 sites, N: 2L sites, E, O: L + 1 and L
sites of one diagonal row) is what the Moebius rule gives for this set.  Published values: H = exp(2 K_c) = 2.28078
for B_2 (identical to the square 2x2) and 2.32969 for B_4.
For every L: critical point, error of beta f at beta J = 0.30, magnetization at the exact critical point.
Usage: python3 run_kikuchi_brush_B.py [Lmax] [engine]"""
import os, sys, time, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, solve_ok, exact, to_ascii

LMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 6
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
KS = exact.BETA_C_2D; FX30 = -0.7905590710; DELTA = 1e-4
LAT = Lattice(2, "D2d")                       # symmetry of the set: reflections in the two diagonals


def zigzag(L):
    cells = [(0, 0)]
    for i in range(2 * L):
        y, x = cells[-1]; cells.append((y, x + 1) if i % 2 == 0 else (y + 1, x))
    return cells


def kc(model):
    f = lambda K, x0: solve_ok(model, K, m_fixed=DELTA, xi0=x0, verbose=False, max_passes=20000)
    K, lo, x = 0.40, None, None
    while K < 0.4405:
        r = f(K, x)
        if r is None: return None
        if r.h < 0: hi = (K, r.h / DELTA); break
        lo, x = (K, r.h / DELTA), r.xi; K = round(K + 0.01, 6)
    else: return None
    if lo is None: return None
    while hi[0] - lo[0] > 1e-5:
        mid = 0.5 * (lo[0] + hi[0]); r = f(mid, x)
        if r is None: return None
        if r.h > 0: lo, x = (mid, r.h / DELTA), r.xi
        else: hi = (mid, r.h / DELTA)
    return lo[0] + (hi[0] - lo[0]) * lo[1] / (lo[1] - hi[1])


print(to_ascii(zigzag(3), "   "))
print("  L sites unknowns  K_c        H = exp(2K_c)  1/(K*-K_c)  err bf(0.30)*1e6    m(K*)      time")
rows = []; prev = None
for L in range(1, LMAX + 1):
    t = time.time(); m = CVM([zigzag(L)], LAT, symmetrize=True, engine=ENGINE, verbose=False)
    if L <= 2: print("       s/k =", m.entropy_formula(), " basic clusters:", len(m.basics))
    k = kc(m); r30 = solve_ok(m, 0.30, verbose=False); r = None
    if prev is not None:
        try: r = solve_ok(m, KS, xi0=m.start_from(*prev), verbose=False, max_passes=20000)
        except Exception: r = None
    if r is None or abs(r.m) < 1e-3: r = solve_ok(m, KS, m0=0.8, verbose=False, max_passes=20000)
    mm = None if r is None or abs(r.m) < 1e-3 else abs(r.m)
    if mm is not None: prev = (m, r.xi)
    rows.append(dict(L=L, sites=2 * L + 1, unknowns=m.n_unknowns, kc=k, err30=None if r30 is None else (r30.beta_f - FX30) * 1e6, m=mm))
    print(f" {L:2d}  {2 * L + 1:3d}  {m.n_unknowns:7d}   " + (f"{k:.7f}  {math.exp(2 * k):.5f}      {1 / (KS - k):8.3f}" if k else "none")
          + f"   {'none' if r30 is None else format((r30.beta_f - FX30) * 1e6, '+10.4f')}      {'none' if mm is None else format(mm, '.7f')}   {time.time() - t:.0f} s", flush=True)
    json.dump(rows, open("out_kikuchi_brush_B.json", "w"), indent=1)
