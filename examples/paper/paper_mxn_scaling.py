"""Two-variable series: rectangles m x n (one orientation, types by D4) on the square lattice.
For every cluster: critical point (zero of the inverse susceptibility at m = 1e-4: scan, bisection to 1e-5,
then linear interpolation inside the bracket), error of beta f at beta J = 0.30, and, at the EXACT critical
point K*, the ordered solution: magnetization and the nearest-neighbour and diagonal pair correlations.
The entropy of the m x n approximation is the mixed second difference
    s = S[m x n] - S[m x (n-1)] - S[(m-1) x n] + S[(m-1) x (n-1)].
For 4x5 (233185 unknowns) the start transferred from the smaller cluster does not converge; its ordered solution
at K* is obtained by paper_2d_branch.py, which enters the ordered branch from the paramagnetic state.
Usage: python paper_mxn_scaling.py [engine] [outdir] [list like 3x2,3x3,...]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import json, math, time
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, exact

ENGINE = sys.argv[1] if len(sys.argv) > 1 else "auto"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
LIST = sys.argv[3] if len(sys.argv) > 3 else "2x2,3x2,3x3,3x4,3x5,4x2,4x3,4x4,3x6,4x5"
SQ = Lattice(2, "D4"); KS = exact.BETA_C_2D; DELTA = 1e-4
NN, DG = math.sqrt(2) / 2, 2 / math.pi
FX30 = -0.7905590710
os.makedirs(OUT, exist_ok=True); JS = os.path.join(OUT, "out_mxn_scaling.json")
rows = json.load(open(JS)) if os.path.exists(JS) else {}
sol = {}                                   # ordered solutions at K* of the clusters solved in this session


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


def parent(a, b):
    for p in ((a, b - 1), (a - 1, b), (2, 2)):
        if p in sol: return p
    return None


print("  m x n  unknowns   K_c         1/(K*-K_c)  err bf(0.30)*1e6   m(K*)       xi_nn-exact   xi_diag-exact   time")
for item in LIST.split(","):
    a, b = (int(x) for x in item.split("x")); key = f"{a}x{b}"; t = time.time()
    model = CVM([rect(a, b)], SQ, engine=ENGINE, verbose=False)
    row = rows.get(key, {})
    if "kc" not in row:
        row["kc"] = kc(model)
        r30 = solve_ok(model, 0.30, verbose=False); row["err30"] = None if r30 is None else (r30.beta_f - FX30) * 1e6
    p = parent(a, b); r = None
    if p is not None:
        try: r = solve_ok(model, KS, xi0=model.start_from(*sol[p]), verbose=False, max_passes=20000)
        except Exception as e: r = None
    if r is None or abs(r.m) < 1e-3:
        r = solve_ok(model, KS, m0=0.8, verbose=False, max_passes=20000)
    if r is not None and abs(r.m) > 1e-3:
        sol[(a, b)] = (model, r.xi)
        row.update(m=abs(r.m), d_nn=float(r.xi[model.type_of([(0, 0), (0, 1)])]) - NN,
                   d_diag=float(r.xi[model.type_of([(0, 0), (1, 1)])]) - DG, residual=r.residual, beta_f_star=r.beta_f)
    row.update(unknowns=model.n_unknowns, sites=a * b, seconds=round(time.time() - t, 1), kernel=model.kernel.name)
    rows[key] = row; json.dump(rows, open(JS, "w"), indent=1)
    g = lambda k, f: "none" if row.get(k) is None else format(row[k], f)
    print(f"  {key:5s}  {model.n_unknowns:7d}   {g('kc', '.7f')}   {'none' if row['kc'] is None else format(1 / (KS - row['kc']), '8.3f')}    "
          f"{g('err30', '+10.4f')}       {g('m', '.7f')}   {g('d_nn', '+.6e')}  {g('d_diag', '+.6e')}   {row['seconds']:.0f} s", flush=True)
