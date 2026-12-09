"""Figure of the paper: spontaneous magnetisation of the strips 2xn (one orientation) on a dense grid of beta J.
Ordered branch: first point near beta J = 0.47 (cold start, for the long strips the chain 2x2 -> ... -> 2xn),
then continuation in beta J down to the critical point of the strip and up.
Output: out_fig_mcurves.json.  Run: python3 paper_fig_mcurves.py [n ...]"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, solve_along, exact
SQ = Lattice(2, "D4")
KC = {2: 0.412258, 3: 0.420842, 4: 0.425464, 5: 0.428341, 6: 0.430297, 7: 0.431712, 8: 0.432783}
NS = [int(a) for a in sys.argv[1:]] or [2, 3, 4, 5, 6, 7, 8]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_fig_mcurves.json")
data = json.load(open(OUT)) if os.path.exists(OUT) else {}
T_GRID = [2e-5, 5e-5, 1e-4, 2e-4, 3.5e-4, 5e-4, 7.5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6.5e-3, 8e-3, 1e-2, 1.25e-2, 1.5e-2, 2e-2, 2.5e-2,
          3e-2, 3.5e-2, 4e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 0.10, 0.11, 0.12]
for n in NS:
    if str(n) in data: continue
    t0 = time.time(); M = CVM([rect(2, n)], SQ, engine="auto", verbose=False)
    betas = [KC[n] + t for t in T_GRID if KC[n] + t <= 0.5301]
    start = min(range(len(betas)), key=lambda i: abs(betas[i] - 0.47))
    r0 = solve_ok(M, betas[start], m0=0.9)
    if r0 is None:                                   # large strips: start through the chain 2x2 -> ... -> 2xn
        out = solve_along(SQ, betas[start], basics=[rect(2, n)], m0=0.9, engine="auto", verbose=False)
        r0 = out[-1][1]
    if r0 is None: print(n, "no start"); continue
    pts = {start: (r0.m, r0.residual)}
    for rng in (range(start - 1, -1, -1), range(start + 1, len(betas))):
        xi = r0.xi
        for i in rng:
            r = solve_ok(M, betas[i], m0=0.9, xi0=xi, res_ok=1e-7)
            if r is None or r.m < 1e-6:
                print(f"n={n} beta={betas[i]:.6f} lost", flush=True); break
            pts[i] = (r.m, r.residual); xi = r.xi
    data[str(n)] = {"Kc": KC[n], "unknowns": int(M.n_unknowns), "points": [[betas[i], pts[i][0], pts[i][1]] for i in sorted(pts)]}
    json.dump(data, open(OUT, "w"))
    print(f"n={n}: {len(pts)} points, {time.time()-t0:.1f}s, m range {min(p[0] for p in pts.values()):.4f}..{max(p[0] for p in pts.values()):.4f}", flush=True)
