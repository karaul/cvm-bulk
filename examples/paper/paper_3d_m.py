"""Spontaneous magnetization of a 3D cluster set at given temperatures T = 1/K (Table T5) and the ordered branch.
Start: the cube 2x2x2 solution carried to the large cluster through effective fields (CVM.start_from);
if that fails - continuation from the neighbouring temperature; if that fails - walk along the isotherm
from the pure phase (field_walk).  Solutions are saved; finished temperatures are not recomputed.
Usage: python paper_3d_m.py SET [engine] [outdir] T1 T2 ..."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import os, sys, time
import numpy as np
from cvm_bulk import CVM, Lattice, box, star, solve_ok, field_walk

SET = sys.argv[1] if len(sys.argv) > 1 else "tetra4"
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
TEMPS = [float(x) for x in sys.argv[4:]] or [4.2, 4.1, 4.0]
BUDGET = 10000
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, f"m_{SET}.log")
REF18 = {4.0: 0.7509518, 4.2: 0.6572405, 4.3: 0.5891016, 4.4: 0.4905665, 3.7: 0.8399256, 3.4: 0.8972562}   # 18-site, cvm3d_note


def cubes(shifts):
    return sorted({(a + i, b + j, c + k) for a, b, c in shifts for i in (0, 1) for j in (0, 1) for k in (0, 1)})


SETS = {"tetra4": [cubes([(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)])],
        "corner3": [cubes([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])],
        "starcube": [star(3), box(2, 2, 2)]}


def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


lat = Lattice(3, "Oh")
cube = CVM([box(2, 2, 2)], lat, engine=ENGINE)
t0 = time.time(); big = CVM(SETS[SET], lat, name=SET, symmetrize=True, engine=ENGINE)
log(f"=== {SET}: unknowns {big.n_unknowns}, kernel {big.kernel.name}, tables {time.time() - t0:.0f} s")
prev = None
for T in TEMPS:
    K = 1.0 / T; f = os.path.join(OUT, f"m_{SET}_T{T:.2f}.npy"); R = None; how = ""
    if os.path.exists(f):
        x = np.load(f)
        if len(x) == big.ntypes:
            prev = x; log(f"T = {T}: already done, m = {abs(x[1]):.7f}"); continue
    t1 = time.time(); r = None
    for h in (0.3, 0.1, 0.03, 0.0):                                  # cube: down in the field to h = 0
        r = solve_ok(cube, K, h=h, xi0=None if r is None else r.xi, m0=0.8, verbose=False)
    if r is not None and abs(r.m) > 1e-3:
        x0 = big.start_from(cube, r.xi)
        log(f"T = {T}: cube m = {abs(r.m):.7f}; start m = {x0[1]:.7f}, admixture {big.start_mix:.1e}")
        R = solve_ok(big, K, h=0.0, xi0=x0, max_passes=BUDGET); how = "from the cube"
    if R is None and prev is not None:
        log(f"T = {T}: start from the cube failed ({time.time() - t1:.0f} s); continuation from the previous temperature")
        R = solve_ok(big, K, h=0.0, xi0=prev, max_passes=BUDGET); how = "continuation in T"
    if R is None:
        log(f"T = {T}: trying the walk along the isotherm ({time.time() - t1:.0f} s so far)")
        w = field_walk(big, K, h=0.0, sign=1)
        R = w.result if w.reached else None; how = "isotherm walk"
        if R is None: log(f"T = {T}: isotherm walk stopped at h = {w.h_end:.4g}: {w.note}")
    if R is None or abs(R.m) < 1e-3:
        log(f"T = {T}: NO ordered solution ({time.time() - t1:.0f} s)"); continue
    ref = REF18.get(T)
    log(f"T = {T} (K = {K:.6f}): m = {abs(R.m):.7f}" + (f"  (18-site {ref:.7f})" if ref else "") + f"  beta f = {R.beta_f:.10f}  <ss> = {R.xi[2]:.6f}  "
        f"max|R| = {R.residual:.0e}  CG {R.n_cg}  [{how}]  ({time.time() - t1:.0f} s)")
    np.save(f, R.xi); prev = R.xi
log(f"total {time.time() - t0:.0f} s")
