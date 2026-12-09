"""Isotherm inside the binodal by pseudo-arclength continuation, for strips 2xn and compact sets.

The same method as ../offcritical_degeneracy/branches2.py (strips only): the curve of solutions of all equations except
the one that fixes the field, in the space (correlation functions, field).  The branch starts in the pure phase of
large density in the field h = 0.02 J and is followed through its turning points towards the other phase.

Usage: python3 arc_isotherm.py n|k1s|3x3|cross4 ratio [tol]        (beta J = ratio * K_c)
Output: arc_{case}_{ratio}.npy; columns: m, h/J, smallest probability, components of the tangent in m and in the field.
"""
import os, sys, time
sys.path.insert(0, os.environ.get("CVM_BULK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, star, cross
from cvm_bulk.isotherm import field_walk

KCS = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764}
COMPACT = {"k1s": ("K1s", [star(2), rect(2, 2)], 0.419035), "3x3": ("3x3", [rect(3, 3)], 0.426203),
           "cross4": ("cross4", [cross(4)], 0.429561)}
CASE = sys.argv[1].lower(); ratio = float(sys.argv[2]); TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-10
LABEL, BASICS, KC = COMPACT[CASE] if CASE in COMPACT else (f"2x{int(CASE)}", [rect(2, int(CASE))], KCS[int(CASE)])
K = ratio * KC; HS = 0.01
M = CVM(BASICS, Lattice(2, "D4"), engine="auto", verbose=False); N = M.n_unknowns; kern = M.kernel


def G_of(y):
    xi = np.concatenate([[1.0], y[:N]]); out = kern.forward(xi, M.bare(K, y[N] * HS))
    if out is None:
        return None
    return out[1][1:], out[0], out[3]


def jac(theta):
    A = np.empty((N, N + 1)); e = np.zeros(N + 1)
    for k in range(N):
        e[k + 1] = 1.0; A[:, k] = kern.jvp(theta, e)[1:]; e[k + 1] = 0.0
    A[:, N] = 0.0; A[0, N] = -K * HS
    return A


def tangent(A, tprev):
    B = np.vstack([A, tprev]); rhs = np.zeros(N + 1); rhs[N] = 1.0
    t = np.linalg.solve(B, rhs); return t / np.linalg.norm(t)


def corrector(yp, t):
    y = yp.copy()
    for it in range(14):
        g = G_of(y)
        if g is None:
            return None
        if np.max(np.abs(g[0])) < TOL:
            return y, g, it
        A = jac(g[1]); B = np.vstack([A, t]); rhs = -np.concatenate([g[0], [t @ (y - yp)]])
        try:
            dy = np.linalg.solve(B, rhs)
        except np.linalg.LinAlgError:
            return None
        lam = 1.0
        while lam > 1e-3 and G_of(y + lam * dy) is None:
            lam /= 2
        if lam <= 1e-3:
            return None
        y = y + lam * dy
    return None


w = field_walk(M, K, h=0.02, verbose=False); r = w.result                      # pure phase in a field: start of the branch
y0 = np.concatenate([np.array(r.xi)[1:], [r.h / HS]])
r1 = M.solve(K, h=r.h - 1e-4, xi0=r.xi, m0=float(r.m), verbose=False); y1 = np.concatenate([np.array(r1.xi)[1:], [r1.h / HS]])
t = (y1 - y0) / np.linalg.norm(y1 - y0); y = y1; g = G_of(y)
rec = [(y[0], y[N] * HS, g[2], t[0], t[N])]; ds = 1e-3; DSMAX = 0.05 * np.sqrt(N); t0 = time.time(); fails = 0; note = "reached the other phase"
for step in range(20000):
    A = jac(g[1]); t = tangent(A, t)
    d = min(ds, 0.02 / max(abs(t[0]), 1e-12), 0.5 / max(abs(t[N]), 1e-12))
    out = corrector(y + d * t, t)
    if out is not None and (np.linalg.norm(out[0] - y) > 2.5 * d or abs(out[0][0] - y[0]) > 0.03 or abs(out[0][N] - y[N]) > 1.0):
        out = None                                   # the corrector jumped along the curve: not a continuation step
    if out is None:
        ds = d / 2; fails += 1
        if ds < 1e-9:
            note = f"stopped at theta_A = {(1 + y[0]) / 2:.5f}, h = {y[N] * HS:+.6f}: step below 1e-9"; break
        continue
    y, g, it = out; rec.append((y[0], y[N] * HS, g[2], t[0], t[N])); ds = min(DSMAX, d * (1.5 if it <= 4 else 1.0))
    if y[0] < -0.97:
        break
rec = np.array(rec); ms, hh = rec[:, 0], rec[:, 1]
print(f"{LABEL}, beta J = {K:.6f} = {ratio} K_c, {N} unknowns: {len(rec)} points, {fails} step reductions, {time.time() - t0:.0f} s; "
      f"m from {ms[0]:+.3f} to {ms[-1]:+.3f}; smallest probability along the curve {rec[:, 2].min():.1e}; {note}")
tm = [i for i in range(1, len(ms) - 1) if (ms[i] - ms[i - 1]) * (ms[i + 1] - ms[i]) < 0]
th = [i for i in range(1, len(hh) - 1) if (hh[i] - hh[i - 1]) * (hh[i + 1] - hh[i]) < 0]
k = len(rec) - 1
print(f"  end of the curve: theta_A = {(1 + ms[k]) / 2:.5f}, h = {hh[k]:+.6f}, smallest probability {rec[k, 2]:.1e}; twenty points earlier: "
      f"theta_A = {(1 + ms[max(k - 20, 0)]) / 2:.5f}, smallest probability {rec[max(k - 20, 0), 2]:.1e}")
print("  turning points in density: " + ("; ".join(f"theta_A = {(1 + ms[i]) / 2:.4f} (h = {hh[i]:+.5f}, smallest probability {rec[i, 2]:.1e})" for i in tm) or "none"))
print("  extrema of the field:      " + ("; ".join(f"theta_A = {(1 + ms[i]) / 2:.4f} (h = {hh[i]:+.5f})" for i in th) or "none"))
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"arc_{LABEL}_{ratio:.3f}.npy"), rec)
