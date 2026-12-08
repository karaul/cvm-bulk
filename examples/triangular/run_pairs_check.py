"""Проверки к run_pairs.py: симметричное решение (m = 0) наборов 2x3, tri(3), 2x3 + tri(3) при проходе по beta
вверх и вниз (полный метод Ньютона, продолжение по beta); какие наборы совпадают; tri(3) + шестиугольник."""
import sys
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular")
mk = lambda b: CVM(b, T, symmetrize=True, engine="auto", verbose=False)
A, B, AB = mk([rect(2, 3)]), mk([tri(3)]), mk([rect(2, 3), tri(3)])
H, AH, BH, ABH = mk([hexagon()]), mk([rect(2, 3), hexagon()]), mk([tri(3), hexagon()]), mk([rect(2, 3), tri(3), hexagon()])

def scan(m, betas, x):
    out = {}
    for b in betas:
        try:
            r = m.solve(float(b), xi0=x, method="full")
        except Divergence:
            break
        if not (r.converged and r.residual < 1e-9):
            break
        x = r.xi; out[round(float(b), 4)] = r
    return out

grid = np.round(np.arange(0.200, 0.2601, 0.001), 4)
for name, m in (("tri(3)", B), ("2x3", A), ("2x3 + tri(3)", AB)):
    start = m.start_from(B, B.solve(0.20, method="full").xi) if m is AB else m.solve(0.20, method="full").xi
    up = scan(m, grid, start)
    top = max(up); down = scan(m, grid[::-1][list(grid[::-1]).index(top):], up[top].xi)
    nn = m.pair_types[0]
    jump_up = max(((abs(up[b].xi[nn] - up[round(b - 0.001, 4)].xi[nn]), b) for b in up if round(b - 0.001, 4) in up))
    jump_dn = max(((abs(down[b].xi[nn] - down[round(b + 0.001, 4)].xi[nn]), b) for b in down if round(b + 0.001, 4) in down))
    print(f"\n{name}: {m.n_unknowns} unknowns; scan up reaches beta = {top}, scan down reaches beta = {min(down)}")
    print(f"  largest step of <ss> going up:   {jump_up[0]:.4f} at beta = {jump_up[1]}")
    print(f"  largest step of <ss> going down: {jump_dn[0]:.4f} at beta = {jump_dn[1]}")
    print("  beta    up: <ss>  beta f        m     | down: <ss>  beta f        m     | min theta (down)")
    for b in (0.215, 0.220, 0.224, 0.226, 0.228, 0.229, 0.230, 0.232, 0.236, 0.240, 0.260):
        u, d = up.get(b), down.get(b)
        f = lambda r: f"{r.xi[nn]:.5f} {r.beta_f:.8f} {r.m:+.1e}" if r else "   -   " + " " * 22
        th = min(m.cluster_theta(c, d.xi).min() for c, _ in m.clusters) if d else float("nan")
        print(f"  {b:.3f}   {f(u)} | {f(d)} | {th:.1e}")
    both = [b for b in up if b in down and abs(up[b].xi[nn] - down[b].xi[nn]) > 1e-3]
    if both:
        df = [(b, up[b].beta_f - down[b].beta_f) for b in sorted(both)]
        print(f"  two solutions for beta in [{min(both)}, {max(both)}]; beta f(up) - beta f(down): "
              + ", ".join(f"{b}: {d:+.2e}" for b, d in df[:: max(1, len(df) // 5)]))
    else:
        print("  the two scans coincide: one solution, no hysteresis on this grid")

print("\nequal sets (max |difference| in beta f and h at m_fixed = 0.3, beta = 0.20 and 0.25):")
for n1, m1, n2, m2 in (("2x3 + hexagon", AH, "hexagon", H), ("2x3 + tri(3) + hexagon", ABH, "tri(3) + hexagon", BH),
                       ("2x3 + tri(3)", AB, "tri(3)", B)):
    d = 0
    for beta in (0.20, 0.25) if m2 is not B else (0.10, 0.20):
        r2 = m2.solve(beta, m_fixed=0.3, method="full"); r1 = m1.solve(beta, xi0=m1.start_from(m2, r2.xi), m_fixed=0.3, method="full")
        d = max(d, abs(r1.beta_f - r2.beta_f), abs(r1.h - r2.h))
    print(f"  {n1} vs {n2}: {d:.1e}")
print("\ncritical points (full Newton):")
for n, m in (("hexagon", H), ("2x3 + hexagon", AH), ("tri(3) + hexagon", BH), ("2x3 + tri(3) + hexagon", ABH)):
    bc, info = critical_point(m, 0.15, method="full", verbose=False); print(f"  {n}: beta_c = {bc:.9f}" if bc else f"  {n}: {info}")
print("\ntri(3) + hexagon, ordered solution at h = 0 (start from the hexagon solution):")
for beta in (0.27, 0.28, 0.30, 0.35):
    r = None
    for h in (0.3, 0.1, 0.03, 0.0):
        r = solve_ok(H, beta, h=h, m0=0.9, xi0=None if r is None else r.xi)
    q = BH.solve(beta, xi0=BH.start_from(H, r.xi), method="full")
    print(f"  beta {beta}: m = {q.m:.8f} (hexagon {r.m:.8f}, exact {exact.magnetization_triangular(beta):.8f}), beta f = {q.beta_f:.10f}, residual {q.residual:.0e}")

