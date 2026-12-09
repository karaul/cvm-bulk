"""Isotherm of the strip 2xn inside the binodal by pseudo-arclength continuation: the curve of solutions of all
equations except the one that fixes the field, in the space (correlation functions, field).  The branch starts in
the pure phase and is followed through its turning points to the other phase.
Usage: python3 branches2.py n ratio      (beta J = ratio * K_c(n))"""
import sys, time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect
KC = {2: 0.412258, 3: 0.420842, 4: 0.425464, 5: 0.428341, 6: 0.430297, 7: 0.431712}
n = int(sys.argv[1]); ratio = float(sys.argv[2]); K = ratio * KC[n]; HS = 0.01; TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-10
M = CVM([rect(2, n)], Lattice(2, "D4"), engine="auto", verbose=False); N = M.n_unknowns; kern = M.kernel
def G_of(y):
    xi = np.concatenate([[1.0], y[:N]]); out = kern.forward(xi, M.bare(K, y[N] * HS))
    if out is None: return None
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
        if g is None: return None
        res = np.max(np.abs(g[0]))
        if res < TOL: return y, g, it
        A = jac(g[1]); B = np.vstack([A, t]); rhs = -np.concatenate([g[0], [t @ (y - yp)]])
        try: dy = np.linalg.solve(B, rhs)
        except np.linalg.LinAlgError: return None
        lam = 1.0
        while lam > 1e-3 and G_of(y + lam * dy) is None: lam /= 2
        if lam <= 1e-3: return None
        y = y + lam * dy
    return None
from cvm_bulk.isotherm import field_walk
w = field_walk(M, K, h=0.02, verbose=False); r = w.result                      # pure phase in a field: start of the branch
y0 = np.concatenate([np.array(r.xi)[1:], [r.h / HS]])
r1 = M.solve(K, h=r.h - 1e-4, xi0=r.xi, m0=float(r.m), verbose=False); y1 = np.concatenate([np.array(r1.xi)[1:], [r1.h / HS]])
t = (y1 - y0) / np.linalg.norm(y1 - y0); y = y1; g = G_of(y)
rec = [(y[0], y[N] * HS, g[2], t[0], t[N])]; ds = 1e-3; DSMAX = 0.05 * np.sqrt(N); t0 = time.time(); fails = 0
for step in range(20000):
    A = jac(g[1]); t = tangent(A, t)
    d = min(ds, 0.02 / max(abs(t[0]), 1e-12), 0.5 / max(abs(t[N]), 1e-12))
    out = corrector(y + d * t, t)
    if out is not None and (np.linalg.norm(out[0] - y) > 2.5 * d or abs(out[0][0] - y[0]) > 0.03 or abs(out[0][N] - y[N]) > 1.0):
        out = None                                   # the corrector jumped along the curve: not a continuation step
    if out is None:
        ds = d / 2; fails += 1
        if ds < 1e-9: print(f"  stopped at theta_A = {(1 + y[0]) / 2:.5f}, h = {y[N] * HS:+.6f}: step below 1e-9"); break
        continue
    y, g, it = out; rec.append((y[0], y[N] * HS, g[2], t[0], t[N])); ds = min(DSMAX, d * (1.5 if it <= 4 else 1.0))
    if y[0] < -0.97: break
rec = np.array(rec); ms, hh = rec[:, 0], rec[:, 1]
print(f"2x{n}, beta J = {K:.6f} = {ratio} K_c, {N} unknowns: {len(rec)} points, {fails} step reductions, {time.time() - t0:.0f} s; m from {ms[0]:+.3f} to {ms[-1]:+.3f}; smallest probability along the curve {rec[:, 2].min():.1e}")
tm = [i for i in range(1, len(ms) - 1) if (ms[i] - ms[i - 1]) * (ms[i + 1] - ms[i]) < 0]
th = [i for i in range(1, len(hh) - 1) if (hh[i] - hh[i - 1]) * (hh[i + 1] - hh[i]) < 0]
k = len(rec) - 1; print(f"  end of the curve: theta_A = {(1 + ms[k]) / 2:.5f}, h = {hh[k]:+.6f}, smallest probability {rec[k, 2]:.1e}; twenty points earlier: theta_A = {(1 + ms[max(k - 20, 0)]) / 2:.5f}, smallest probability {rec[max(k - 20, 0), 2]:.1e}")
print("  turning points in density: " + ("; ".join(f"theta_A = {(1 + ms[i]) / 2:.4f} (h = {hh[i]:+.5f})" for i in tm) or "none"))
print("  extrema of the field:      " + ("; ".join(f"theta_A = {(1 + ms[i]) / 2:.4f} (h = {hh[i]:+.5f})" for i in th) or "none"))
np.save(f"arc_2x{n}_{ratio:.3f}.npy", rec)
