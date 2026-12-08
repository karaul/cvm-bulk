"""Critical point of a 3D cluster set as the zero of the inverse susceptibility h/m, by bisection (Table T4).
Walk in K at a small fixed magnetization with continuation, then bisection to the given width.
Every point is appended to a log and the state is saved, so an interrupted run continues where it stopped.
Usage: python paper_3d_kc.py SET [engine] [outdir] [width]
  SET: tetra4  - four cubes 2x2x2 in alternating octants around a common centre (23 sites)
       corner3 - a cube with three cubes on its three faces that meet at a vertex (20 sites)
       starcube - star + cube (quick test, K_c = 0.218638)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import os, sys, time, json
import numpy as np
from cvm_bulk import CVM, Lattice, box, star, solve_ok, exact

SET = sys.argv[1] if len(sys.argv) > 1 else "tetra4"
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
OUT = sys.argv[3] if len(sys.argv) > 3 else "."
WIDTH = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-6
DELTA, BUDGET = 1e-4, 8000
K_MC = 0.221654626                      # Monte Carlo, arXiv:1806.03558
os.makedirs(OUT, exist_ok=True)
LOG, CK = os.path.join(OUT, f"kc_{SET}.log"), os.path.join(OUT, f"kc_{SET}.npy")


def cubes(shifts):
    return sorted({(a + i, b + j, c + k) for a, b, c in shifts for i in (0, 1) for j in (0, 1) for k in (0, 1)})


SETS = {"tetra4": ([cubes([(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)])], True),
        "corner3": ([cubes([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])], True),
        "starcube": ([star(3), box(2, 2, 2)], True)}


def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(s + "\n")


basics, sym = SETS[SET]
t0 = time.time()
m = CVM(basics, Lattice(3, "Oh"), name=SET, symmetrize=sym, engine=ENGINE)
log(f"=== {SET}: {max(len(b) for b in basics)} sites, orientations {len(m.basics)}, unknowns {m.n_unknowns}, "
    f"kernel {m.kernel.name}, tables {time.time() - t0:.0f} s")
log("    s/k = " + m.entropy_formula())

SCAN = [0.15, 0.18, 0.20, 0.21, 0.215, 0.2200, 0.2205, 0.2210, 0.2215, 0.2220, 0.2250]   # the points of cvm3d_note
st = dict(i=0, extra=[], lo=None, hi=None, xi_lo=None, pts=[])
if os.path.exists(CK):
    d = np.load(CK, allow_pickle=True).item()
    if d.get("ntypes") == m.ntypes:
        st = d["st"]; log(f"    resumed: lo = {st['lo']}, hi = {st['hi']}, scan index {st['i']}")
save = lambda: np.save(CK, dict(ntypes=m.ntypes, st=st))


def point(K, xi0):
    t1 = time.time()
    r = solve_ok(m, K, m_fixed=DELTA, xi0=xi0, max_passes=BUDGET, verbose=False)
    if r is None:
        log(f"    K = {K:.7f}: no solution ({time.time() - t1:.0f} s)"); return None
    hm = r.h / DELTA
    log(f"    K = {K:.7f}: h/m = {hm:+.4e}  CG {r.n_cg}  max|R| = {r.residual:.0e}  ({time.time() - t1:.0f} s)")
    st["pts"].append((K, hm)); return r, hm


# 1) walk up in K (continuation) until h/m changes sign; a failed point is replaced by the midpoint to the last good one
while st["hi"] is None:
    if st["extra"]: K = st["extra"][-1]
    elif st["i"] < len(SCAN): K = SCAN[st["i"]]
    else: log("    RESULT: no sign change up to K = 0.225"); sys.exit(1)
    got = point(K, st["xi_lo"])
    if got is None:
        if st["lo"] is None or K - st["lo"][0] < 1e-4:
            log("    RESULT: branch lost, no critical point found"); sys.exit(1)
        st["extra"].append(round(0.5 * (K + st["lo"][0]), 7)); save(); continue
    r, hm = got
    if st["extra"] and K == st["extra"][-1]: st["extra"].pop()
    elif not st["extra"]: st["i"] += 1
    if hm < 0:
        if st["lo"] is None:
            log("    RESULT: h/m < 0 already at the first point"); sys.exit(1)
        st["hi"] = (K, hm)
    else:
        st["lo"], st["xi_lo"] = (K, hm), r.xi
    save()
# 2) bisection (regula falsi estimate is printed too)
while st["hi"][0] - st["lo"][0] > WIDTH:
    (a, fa), (b, fb) = st["lo"], st["hi"]
    K = 0.5 * (a + b)
    got = point(K, st["xi_lo"])
    if got is None:
        log("    bisection point failed; stop with the current bracket"); break
    r, hm = got
    if hm < 0: st["hi"] = (K, hm)
    else: st["lo"], st["xi_lo"] = (K, hm), r.xi
    save()
(a, fa), (b, fb) = st["lo"], st["hi"]
Kc = a + (b - a) * fa / (fa - fb)
log(f"    RESULT {SET}: K_c = {Kc:.7f}  (bracket [{a:.7f}, {b:.7f}]);  deviation from Monte Carlo {K_MC}: {100 * (1 - Kc / K_MC):.3f} %")
log("    inverse susceptibility h/m against K (for the figure):")
for K, hm in sorted(st["pts"]):
    log(f"      {K:.7f}  {hm:+.6e}")
np.save(os.path.join(OUT, f"kc_{SET}_xi_lo.npy"), st["xi_lo"])
log(f"    total time of this session {time.time() - t0:.0f} s")
