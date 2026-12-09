"""Top of the region of degeneracy, T_g only, for large clusters: loss of the solution at a fixed magnetisation
(path (i) of the paper, the method of ../../run_degeneracy_strips.py) at a few densities around the top.

At a fixed magnetisation m (theta_A = (1 + m)/2) the solution is continued in beta J upwards by Newton-Krylov from
R0 * K_c; a failed step is halved down to STEP_MIN.  beta_loss(m) is the last value at which a solution with
positive probabilities and a residual below RES_OK is obtained; beta_g = min over m.

Usage: python3 tg_fixed_density.py 9|4x4 m=0.2,0.3,0.4,0.5 [r0=1.04] [step_min=5e-5] [out=file.json] [refine=1] [redo=1]
The file is written after every density.  A second call adds new densities to the same file and skips those already
there (redo=1 computes them again), so an interrupted run is continued by the same command.
refine=1: after the list, neighbours at m -+ 0.05 are added until the lowest loss has both (grid 0.025 in theta_A).
"""
import json, os, sys, time
sys.path.insert(0, os.environ.get("CVM_BULK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, Divergence

CASE = sys.argv[1].lower(); opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
KCS = {4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764, 8: 0.432782523, 9: 0.433621764, 10: 0.434297776}
if CASE == "4x4":
    LABEL, CELLS, KC = "4x4", rect(4, 4), 0.431277
else:
    LABEL, CELLS, KC = f"2x{int(CASE)}", rect(2, int(CASE)), KCS[int(CASE)]
MS = [float(x) for x in opts["m"].split(",")]; R0 = float(opts.get("r0", 1.04))
RES_OK = 1e-7; STEP0 = 0.004; STEP_MIN = float(opts.get("step_min", 5e-5)); R_MAX = 1.60; MAX_PASSES = 6000
OUT = opts.get("out", os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tg_{LABEL}.json"))
t_all = time.time()
model = CVM([CELLS], Lattice(2, "D4"), name=LABEL, engine="auto", verbose=False); pt = model.type_of([(0, 0), (0, 1)])
print(f"{LABEL}: K_c = {KC:.6f}, unknowns {model.n_unknowns}; start at {R0} K_c, smallest step {STEP_MIN} in beta J "
      f"({STEP_MIN / KC:.1e} in beta/beta_c)   [tables {time.time() - t_all:.0f} s]", flush=True)
print("     m    theta_A   beta_loss   ratio to K_c   min theta   1 - xi_nn   h/J        CG passes in the last solutions", flush=True)


def boundary(m):
    b = R0 * KC; step = STEP0; xi = None; good = None; hist = []
    while step >= STEP_MIN and b <= R_MAX * KC:
        try:
            r = model.solve(b, m_fixed=m, xi0=xi, verbose=False, max_passes=MAX_PASSES)
            th = model.cluster_theta(CELLS, r.xi); ok = r.residual < RES_OK and th.min() > 0
        except Divergence:
            ok = False
        if ok:
            good = {"beta": b, "min_theta": float(th.min()), "q": float(1 - r.xi[pt]), "h": float(r.h), "cg": int(r.n_cg),
                    "residual": float(r.residual)}
            hist.append(good); xi = r.xi; b += step
        else:
            if good is None:
                return None
            step *= 0.5; b = good["beta"] + step
    if good is None:
        return None
    return {**good, "lost": b <= R_MAX * KC, "cg_before": [h["cg"] for h in hist[-6:]], "min_theta_before": [h["min_theta"] for h in hist[-6:]],
            "beta_before": [h["beta"] for h in hist[-6:]]}


data = json.load(open(OUT)) if os.path.exists(OUT) else {"case": LABEL, "Kc": KC, "unknowns": int(model.n_unknowns), "res_ok": RES_OK,
                                                          "step_min": STEP_MIN, "r0": R0, "rows": []}
def show(r, tail=""):
    print(f"   {r['m']:.2f}   {(1 + r['m']) / 2:.3f}     {r['beta']:.5f}     {r['beta'] / KC:.4f}         {r['min_theta']:.1e}     {r['q']:.4f}     "
          f"{r['h']:+.5f}   {r['cg_before']}{'' if r['lost'] else '  (not lost)'}   {tail}", flush=True)


def run(m):
    old = [x for x in data["rows"] if abs(x["m"] - m) < 1e-9]
    if old and "redo" not in opts:
        show(old[0], "[already in the file]"); return
    t1 = time.time(); r = boundary(m)
    if r is None:
        print(f"   {m:.2f}   no solution at the start", flush=True); return
    r["m"] = m; r["seconds"] = time.time() - t1; data["rows"] = [x for x in data["rows"] if abs(x["m"] - m) > 1e-9] + [r]
    data["rows"].sort(key=lambda x: x["m"]); json.dump(data, open(OUT, "w"), indent=1); show(r, f"[{time.time() - t1:.0f} s]")


for m in MS:
    run(m)
for _ in range(6):                    # refine=1: until the lowest loss has both neighbours at -+ 0.05 in m
    if "refine" not in opts or not any(r["lost"] for r in data["rows"]):
        break
    mt = min((r for r in data["rows"] if r["lost"]), key=lambda r: r["beta"])["m"]
    todo = [m for m in (round(mt - 0.05, 2), round(mt + 0.05, 2)) if 0.0 <= m <= 0.95 and not any(abs(x["m"] - m) < 1e-9 for x in data["rows"])]
    if not todo:
        break
    for m in todo:
        run(m)
lost = [r for r in data["rows"] if r["lost"]]
if lost:
    top = min(lost, key=lambda r: r["beta"]); data["top"] = top; json.dump(data, open(OUT, "w"), indent=1)
    print(f"{LABEL}: lowest loss on the grid: beta_g = {top['beta']:.5f} at m = {top['m']:.2f} (theta_A = {(1 + top['m']) / 2:.3f}), "
          f"beta_g/beta_c = {top['beta'] / KC:.4f}; smallest probability there {top['min_theta']:.1e}; {time.time() - t_all:.0f} s in all", flush=True)
