"""Binodal and region of degeneracy of the strips 2xn and of compact sets by scanning isotherms.

For each temperature (beta J = ratio * K_c(n)):
  binodal:  the branch of the isotherm from the pure phase is followed in the field down to h = 0 (field_walk);
            theta_b = (1 - m)/2 and (1 + m)/2;
  region:   from the point of the binodal of small density the branch is followed in density upwards (Newton with
            the assembled Jacobian, tangent predictor, step halved on failure down to DTH_MIN); theta_f is the
            density at which it ends (turning point). By symmetry the branch from large densities ends at 1 - theta_f.
The temperature from which the branch no longer passes through is found by bisection in beta (beta_g).

Usage: python3 scan_isotherms.py n|k1s|3x3|cross4 [dth=0.005] [rmax=1.60] [eig=1] [guess=ratio] [bis=2e-4] [offs=...] [jump=0.25]
       python3 scan_isotherms.py case extend=1 [h0=0.2] [rmax=1.60]     (binodal of an existing file to lower temperatures)
Output: scan_2x{n}.json, scan_K1s.json (five-site cross + square 2x2), scan_3x3.json, scan_cross4.json (4x4 without corners)
"""
import json, os, sys, time
sys.path.insert(0, os.environ.get("CVM_BULK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
import numpy as np
from scipy.linalg import lu_factor, lu_solve, eigvalsh
from cvm_bulk import CVM, Lattice, rect, star, cross
from cvm_bulk.isotherm import field_walk

CASE = sys.argv[1].lower(); opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
KCS = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764, 8: 0.432782523}
TOPS = {2: 1.3324, 3: 1.3124, 4: 1.2407, 5: 1.1890, 6: 1.1610, 7: 1.1444, 8: 1.1295}          # table of the paper: first guess of the threshold
COMPACT = {"k1s": ("K1s", [star(2), rect(2, 2)], 0.419035, 1.2614), "3x3": ("3x3", [rect(3, 3)], 0.426203, 1.2180),
           "cross4": ("cross4", [cross(4)], 0.429561, 1.1240)}
if CASE in COMPACT:
    LABEL, BASICS, KC, TOP = COMPACT[CASE]
else:
    n = int(CASE); LABEL, BASICS, KC, TOP = f"2x{n}", [rect(2, n)], KCS[n], TOPS[n]
DTH = float(opts.get("dth", 0.005)); DTH_MIN = 1e-6
RMAX = float(opts.get("rmax", 1.60)); EIG = int(opts.get("eig", 1)); TOL = 1e-10; MAXIT = 30
OUT = f"scan_{LABEL}.json"
JUMP = float(opts.get("jump", 0.25))      # largest correction of the corrector in units of the step of the predictor
TRACE = [float(x) for x in opts["trace"].split(",")] if "trace" in opts else []
TWIN = [float(x) for x in opts.get("window", "0,1").split(",")]
M = CVM(BASICS, Lattice(2, "D4"), engine="auto", verbose=False); T = M.ntypes; PT = M.pair_types[0]
t_begin = time.time()


def jac_full(th):
    J = np.empty((T, T)); e = np.zeros(T)
    for k in range(T):
        e[k] = 1.0; J[:, k] = M.kernel.jvp(th, e); e[k] = 0.0
    return J


def newton(beta, m, xi0):
    xi = np.array(xi0, float); xi[0] = 1.0; xi[1] = m; bare = M.bare(beta, 0.0)
    ev = M.kernel.forward(xi, bare)
    if ev is None:
        return None
    prev = np.inf
    for it in range(MAXIT + 1):
        th, G, F, mn = ev; res = float(np.abs(G[2:]).max()); Jf = jac_full(th); J = Jf[2:, 2:]
        if res < TOL or (it >= 2 and res < 1e-7 and res > 0.5 * prev):
            lu = lu_factor(J)
            return {"xi": xi, "h": float(G[1] / beta), "min_theta": float(mn), "q": float(1 - xi[PT]),
                    "tangent": lu_solve(lu, -Jf[2:, 1]),
                    "eig_min": float(eigvalsh(J, subset_by_index=[0, 0])[0]) if EIG else float("nan"), "its": it}
        prev = res
        if it == MAXIT:
            return None
        d = lu_solve(lu_factor(J), -G[2:]); lam = 1.0
        while True:
            tr = xi.copy(); tr[2:] += lam * d; ev = M.kernel.forward(tr, bare)
            if ev is not None:
                break
            lam *= 0.5
            if lam < 1e-10:
                return None
        xi = tr
    return None


def start(beta):
    """Start of the branch: the coexisting phase of small density (point of the binodal, h = 0), reached along the
    isotherm from the pure phase in a field."""
    w = field_walk(M, beta, sign=-1, verbose=False)
    if not w.reached:
        return None
    return newton(beta, float(w.result.m), w.result.xi)


def branch(beta):
    s = start(beta)
    if s is None:
        return None
    th = (1 + s["xi"][1]) / 2; th_b = th; step = DTH; eigmin = (s["eig_min"], th); npts = 1; hmax = (0.0, th)
    trace = [(th, s["h"], s["eig_min"], s["min_theta"])]
    while th < 1 - th_b - 1e-12 and step >= DTH_MIN:
        st = min(step, 1 - th_b - th); guess = s["xi"].copy(); guess[2:] += 2 * st * s["tangent"]
        s2 = newton(beta, 2 * (th + st) - 1, guess)
        # the branch must change continuously: the correction must be small against the step of the predictor
        # (factor JUMP), otherwise this is a jump to another branch, for instance across a narrow fold.
        # Only the unknowns (types 2..T) are compared: the magnetisation is given.
        if s2 is None or np.linalg.norm(s2["xi"][2:] - guess[2:]) > JUMP * np.linalg.norm(guess[2:] - s["xi"][2:]) + 1e-6:
            step *= 0.5; continue
        th += st; s = s2; step = min(step * 1.5, DTH); npts += 1; trace.append((th, s["h"], s["eig_min"], s["min_theta"]))
        if s["eig_min"] < eigmin[0]:
            eigmin = (s["eig_min"], th)
        if abs(s["h"]) > abs(hmax[0]):
            hmax = (s["h"], th)
    return {"theta_b": th_b, "h_max": hmax[0], "h_max_theta": hmax[1], "theta_end": th, "through": bool(th >= 1 - th_b - 1e-9), "h_end": s["h"], "min_theta_end": s["min_theta"],
            "q_end": s["q"], "eig_end": s["eig_min"], "trace": trace if TRACE else None, "eig_min": eigmin[0], "eig_min_theta": eigmin[1], "points": npts}


out = {"case": LABEL, "Kc": KC, "unknowns": int(T - 2), "dth": DTH, "binodal": [], "branches": [], "threshold": None}


def save():
    out["seconds"] = time.time() - t_begin
    json.dump(out, open(OUT, "w"), indent=1)


def do_branch(ratio, tag=""):
    t0 = time.time(); r = branch(ratio * KC)
    if r is None:
        print(f"  ratio {ratio:.4f}: start failed", flush=True); return None
    r["ratio"] = ratio; r["seconds"] = time.time() - t0; out["branches"].append(r); save()
    print(f"  branch {ratio:.4f} (T = {1 / (ratio * KC):.4f}): " + ("passes through" if r["through"] else
          f"ends at theta_A = {r['theta_end']:.5f}, h = {r['h_end']:+.6f}") + f", min theta {r['min_theta_end']:.1e}, "
          f"eig {r['eig_min']:.1e} (at the end {r['eig_end']:.1e}), {r['points']} points, {r['seconds']:.0f} s {tag}", flush=True)
    return r


print(f"{LABEL}: K_c = {KC:.6f}, unknowns {T - 2}", flush=True)
if "extend" in opts:        # continue the binodal of an existing file to lower temperatures with a weaker starting field h0
    out = json.load(open(OUT)); h0 = float(opts.get("h0", 0.2)); last = max(r["ratio"] for r in out["binodal"])
    for ratio in [round(x, 2) for x in np.arange(1.10, RMAX + 1e-9, 0.02) if x > last + 1e-9]:
        w = field_walk(M, ratio * KC, sign=-1, h0=h0, verbose=False)
        if w.reached:
            out["binodal"].append({"ratio": ratio, "m": float(-w.result.m), "residual": float(w.result.residual), "h0": h0})
            print(f"   {ratio:.4f} (T = {1 / (ratio * KC):.4f}): m = {-w.result.m:.8f}, theta = {(1 + w.result.m) / 2:.6f}  [h0 = {h0}]", flush=True)
        else:
            print(f"   {ratio:.4f}: not reached ({w.note})", flush=True)
    json.dump(out, open(OUT, "w"), indent=1); sys.exit()
if TRACE:                                   # points of the branch at the given temperatures, no file is written
    for ratio in TRACE:
        r = branch(ratio * KC); a = np.array(r["trace"])
        print(f"\n  beta/K_c = {ratio:.4f}: " + ("passes through" if r["through"] else f"ends at theta_A = {r['theta_end']:.6f}") + f", {len(a)} points")
        print("   theta_A     h/J          smallest eigenvalue   smallest probability")
        keep = [i for i in range(len(a)) if TWIN[0] <= a[i, 0] <= TWIN[1]]; keep = keep[::max(1, len(keep) // 40)] + keep[-6:]
        for i in sorted(set(keep)):
            print(f"   {a[i, 0]:.6f}   {a[i, 1]:+.6f}    {a[i, 2]:.3e}             {a[i, 3]:.2e}")
    sys.exit()
# 1) threshold beta_g by bisection
g = float(opts.get("guess", TOP))
lo, hi = g - 0.006, g + 0.006
rl = do_branch(lo, "[bracket]")
while rl is None or not rl["through"]:
    lo -= 0.02; rl = do_branch(lo, "[bracket]")
rh = do_branch(hi, "[bracket]")
while rh is None or rh["through"]:
    hi += 0.02; rh = do_branch(hi, "[bracket]")
BIS = float(opts.get("bis", 2e-4))
while hi - lo > BIS:
    mid = 0.5 * (lo + hi); r = do_branch(mid, "[bisection]")
    if r is not None and r["through"]:
        lo = mid
    else:
        hi = mid; rh = r
out["threshold"] = {"lo": lo, "hi": hi, "theta_end": rh["theta_end"], "min_theta_end": rh["min_theta_end"], "eig_min": rh["eig_min"]}
save(); print(f"  threshold: beta_g/beta_c between {lo:.4f} and {hi:.4f}; at the upper value the branch ends at theta_A = {rh['theta_end']:.4f}", flush=True)
# 2) branches below the threshold temperature
offs = [float(x) for x in opts.get("offs", "0.002,0.005,0.01,0.02,0.03,0.05,0.075,0.10,0.15,0.20,0.25,0.30,0.40,0.50").split(",")]
for o in offs:
    r = hi + o
    if r <= RMAX + 1e-9:
        do_branch(r)
# 3) binodal
print("  binodal:", flush=True)
for ratio in [1.0005, 1.002, 1.005, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08] + [round(x, 2) for x in np.arange(1.10, RMAX + 1e-9, 0.02)]:
    t0 = time.time()
    try:
        w = field_walk(M, ratio * KC, verbose=False)
    except Exception as e:
        print(f"   {ratio:.4f}: {type(e).__name__}: {e}", flush=True); continue
    if w.reached:
        out["binodal"].append({"ratio": ratio, "m": float(w.result.m), "residual": float(w.result.residual)}); save()
        print(f"   {ratio:.4f} (T = {1 / (ratio * KC):.4f}): m = {w.result.m:.8f}, theta = {(1 - w.result.m) / 2:.6f}  [{time.time() - t0:.0f} s]", flush=True)
    else:
        print(f"   {ratio:.4f}: not reached ({w.note})", flush=True)
save(); print(f"done in {time.time() - t_begin:.0f} s", flush=True)
