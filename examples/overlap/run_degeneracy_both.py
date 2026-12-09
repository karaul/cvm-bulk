"""Region where the solution at a given magnetization is lost (the region of degeneracy of Votyakov and Tovbin,
Russ. J. Phys. Chem. A 97, 947 (2023)) for a rectangle a x b in ONE or in BOTH orientations, or for the angle of
three sites in all orientations (the approximation A3 of Kikuchi and Brush).

Part 1, as in run_degeneracy_strips.py: at fixed magnetization m (density theta_A = (1 + m)/2) the solution is
continued in beta J upwards, the step is halved on failure; beta_loss(m) is the last value with a solution with
positive probabilities and residual below RES_OK; beta_g = min over m.  The continuation starts far above the
critical temperature (b0), because for the sets in both orientations the solution is lost before the critical point.
Part 2: the branch of the isotherm that starts from the pure phase in a strong field (isotherm.field_walk) is
followed down to h = 0 on a grid of beta J; the edges of the intervals where it does not arrive are refined.
For the regular sets the region lies inside the binodal (beta_g / K_c = 1.33 ... 1.12) and the branch from the pure
phase always reaches h = 0.  For an elongated cluster in both orientations the region is displaced upwards and
cuts the coexistence curve: there is an interval of temperatures without an ordered solution at h = 0.
bmax limits beta J from above (for 12 sites the walk along the isotherm becomes slow at low temperature).
Usage: python run_degeneracy_both.py a b one|both [dm=0.05] [b0=0.30] [bmax=0.72] [engine=auto]     (a = angle: the angle of three sites)"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, Divergence, critical_point, exact
from cvm_bulk.isotherm import field_walk

A, B, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
opts = dict(a.split("=", 1) for a in sys.argv[4:] if "=" in a)
DM = float(opts.get("dm", 0.05)); ENGINE = opts.get("engine", "auto"); B0 = float(opts.get("b0", 0.30))
RES_OK = 1e-7; STEP0 = 0.004; STEP_MIN = 2e-5; B_MAX = float(opts.get("bmax", 0.72)); MAX_PASSES = 8000
cells = [(0, 0), (1, 0), (0, 1)] if A == "angle" else rect(int(A), int(B))
name = "angle of three sites" if A == "angle" else f"{A}x{B}"
M = CVM([cells], Lattice(2, "D4"), symmetrize=(MODE == "both"), engine=ENGINE, verbose=False)
pt = M.type_of([(0, 0), (0, 1)])
kc, info = critical_point(M, min(0.38, B0), tol=1e-9, verbose=False)
print(f"{name}, {MODE} orientation(s): unknowns {M.n_unknowns}, entropy per site {M.entropy_formula()}")
print("susceptibility of the disordered state diverges at K_c = " + (f"{kc:.6f}" if kc else "none (the disordered solution is lost first)"), flush=True)
ref = kc or exact.BETA_C_2D; refname = "K_c" if kc else "exact K_c"


def boundary(m):
    b = B0; step = STEP0; xi = None; good = None
    while step >= STEP_MIN and b <= B_MAX:
        try:
            r = M.solve(b, m_fixed=m, xi0=xi, verbose=False, max_passes=MAX_PASSES)
            th = M.cluster_theta(cells, r.xi); ok = r.residual < RES_OK and th.min() > 0
        except Divergence:
            ok = False
        if ok:
            good = dict(beta=b, min_theta=float(th.min()), q=float(1 - r.xi[pt]), h=float(r.h)); xi = r.xi; b += step
        else:
            if good is None: return None
            step *= 0.5; b = good["beta"] + step
    return None if good is None else {**good, "lost": b <= B_MAX}


print(f"1. Loss of the solution at fixed magnetization\n     m    theta_A   beta_loss   ratio to {refname}   min theta   1 - xi_nn   h/J at the loss", flush=True)
rows = []; t0 = time.time()
for m in np.arange(0.0, 0.951, DM):
    g = boundary(max(m, 1e-6))
    if g is None: print(f"  {m:5.2f}   {(1+m)/2:5.3f}   no solution at beta J = {B0}"); continue
    rows.append((m, g))
    print(f"  {m:5.2f}   {(1+m)/2:5.3f}   " + (f"{g['beta']:.5f}     {g['beta']/ref:.4f}   " if g["lost"] else f"not lost up to {B_MAX:.2f}  ")
          + f"       {g['min_theta']:.1e}    {g['q']:.4f}    {g['h']:+.5f}", flush=True)
lost = [(m, g) for m, g in rows if g["lost"]]
if lost:
    m, g = min(lost, key=lambda t: t[1]["beta"])
    print(f"   top of the region: beta_g = {g['beta']:.5f} at m = {m:.2f} (theta_A = {(1+m)/2:.3f});  beta_g / {refname} = {g['beta']/ref:.4f}   [{time.time()-t0:.0f} s]", flush=True)
else:
    print(f"   the solution is not lost on this grid up to beta J = {B_MAX}")


def arrives(K):
    """(reached h = 0, m there, field of the last point) for the branch from the pure phase"""
    w = field_walk(M, K, h=0.0, sign=1, verbose=False, cache=False); r = w.result
    return (bool(w.reached), float(r.m) if r is not None else float("nan"), float(w.h_end))


print("2. Branch of the isotherm from the pure phase, followed down to h = 0", flush=True)
grid = [round(k, 4) for k in np.arange(max(B0, 0.30), B_MAX + 1e-9, 0.02)]; res = [arrives(k) for k in grid]
edges = []
for (ka, ra), (kb, rb) in zip(zip(grid, res), zip(grid[1:], res[1:])):
    if ra[0] != rb[0]:
        a, b_, fa = ka, kb, ra[0]
        while b_ - a > 1e-4:
            c = 0.5 * (a + b_); rc = arrives(c)
            if rc[0] == fa: a = c
            else: b_ = c
        k_in = a if fa else b_; r_in = arrives(k_in); k_out = b_ if fa else a; r_out = arrives(k_out)
        edges.append(k_in)
        print(f"   {'arrives up to' if fa else 'arrives from '} beta J = {k_in:.4f} (m = {abs(r_in[1]):.4f}, exact {exact.magnetization_2d(k_in):.4f}); "
              f"at {k_out:.4f} it ends at h = {r_out[2]:+.5f}, m = {r_out[1]:.4f}", flush=True)
if not edges:
    print("   arrives at h = 0 at every beta J of the grid" if all(r[0] for r in res) else "   does not arrive at h = 0 at any beta J of the grid")
for k, r in list(zip(grid, res))[-3:]:
    if r[0]: print(f"   beta J = {k:.2f}: m = {abs(r[1]):.6f} (exact {exact.magnetization_2d(k):.6f})")
