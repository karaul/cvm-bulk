"""Ход вдоль изотермы от чистой фазы для больших кластеров (метод Ньютона-Крылова, ядро на C).

Путь: 1) горячая точка beta = 0.15 в сильном поле h0, холодный старт с умеренной намагниченностью;
2) при поле h0 по beta вверх до заданного (в поле перехода нет, решение гладкое);
3) при заданном beta по полю вниз до h = 0 с продолжением решения (предиктор по секущей, шаг по полю дробится
при отказе). Это ветвь изотермы, идущая от чистой фазы; ее конец при h = 0 - точка бинодали.
Если ветвь обрывается раньше, печатается поле, на котором это произошло.

Запуск: python3 run_isotherm_walk.py name=4x4 betas=0.30,0.35 [h0=0.5] [method=newton]
"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, box, rect, tri, disk, hexagon, exact, Divergence

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
CASES = {"3x3": [box(3, 3)], "4x4": [box(4, 4)], "hexagon": [hx], "3hex": [union(hx, sh(hx, (1, 0)), sh(hx, (1, 1)))],
         "disk4": [disk(4)], "3x4": [box(3, 4)], "row3": [union(*[sh(hx, (k, 0)) for k in range(3)])], "disk3": [disk(3)],
         "tri3": [tri(3)], "2x3": [rect(2, 3)]}
NAME = opts.get("name", "4x4"); BETAS = [float(x) for x in opts.get("betas", "0.30,0.35").split(",")]
H0 = float(opts.get("h0", 0.5)); METHOD = opts.get("method", "newton"); HMIN = 1e-7
t0 = time.time()
M = CVM(CASES[NAME], Lattice(2, "D6", kind="triangular"), symmetrize=True, engine="auto", verbose=False); PT = M.pair_types[0]
print(f"{NAME}: {M.n_unknowns} unknowns, engine {M.engine}, method {METHOD}, tables {time.time() - t0:.1f}s", flush=True)
PASSES = [0]


def at(beta, h, x0=None, m0=0.5):
    try:
        r = M.solve(beta, h=h, xi0=x0, m0=m0, start="cold" if x0 is None else None, method=METHOD)
    except Divergence:
        return None
    if r.converged and r.residual < 1e-6:
        PASSES[0] += r.passes; return r
    return None


def step_to(beta, h, prev, last):
    """Решение в точке (beta, h): предиктор по секущей через две последние точки пути, иначе последнее решение."""
    if prev is not None:
        (sa, xa), (sb, xb) = prev, last; s = h if sb != sa and abs(sb - h) > 0 and prev[2] == "h" else beta
        g = xb + (xb - xa) * ((s - sb) / (sb - sa)); g[0] = 1.0
        r = at(beta, h, g)
        if r is not None:
            return r
    return at(beta, h, last[1])


# 1) и 2): горячая точка и путь по beta в поле H0 (общий для всех beta, с запоминанием)
hot = at(0.15, H0, None)
print(f"  hot point beta = 0.15, h = {H0}: " + (f"m = {hot.m:.6f}" if hot else "not obtained"), flush=True)
path = {0.15: hot.xi} if hot else {}
for beta in sorted(BETAS):
    if not path:
        break
    t1 = time.time(); PASSES[0] = 0
    b = max(k for k in path if k <= beta + 1e-12); x = path[b]; st = 0.01; r = None
    while b < beta - 1e-12 and st > 1e-5:
        q = at(min(b + st, beta), H0, x)
        if q is None:
            st *= 0.5; continue
        b = round(min(b + st, beta), 10); x = q.xi; r = q
    if b < beta - 1e-12:
        print(f"\n  beta = {beta}: path in beta at h = {H0} stopped at beta = {b:.5f}"); continue
    path[beta] = x; r = r or at(beta, H0, x)
    print(f"\n  beta = {beta}: at h = {H0} m = {r.m:.6f}  [{time.time() - t1:.0f}s]; isotherm toward h = 0\n     h            m          <ss>      beta f", flush=True)
    # 3) по полю вниз
    h = H0; pts = [(h, r)]; fac = 0.5
    while h > 0 and fac > 1e-3:
        hn = h * (1 - fac) if h * (1 - fac) > 2e-3 else 0.0
        guess = None
        if len(pts) > 1:
            (ha, ra), (hb, rb) = pts[-2], pts[-1]; guess = rb.xi + (rb.xi - ra.xi) * ((hn - hb) / (hb - ha)); guess[0] = 1.0
        q = (at(beta, hn, guess) if guess is not None else None) or at(beta, hn, pts[-1][1].xi)
        if q is None or q.m < 0.5 * pts[-1][1].m - 1e-9:      # отказ либо скачок на другую ветвь: дробление шага
            fac *= 0.5; continue
        h = hn; pts.append((h, q)); fac = min(0.5, fac * 1.5)
        print(f"     {h:.6f}     {q.m:.8f}  {q.xi[PT]:.6f}  {q.beta_f:.10f}", flush=True)
    last = pts[-1][1]
    if h > 0:
        print(f"     the branch from the pure phase ends at h = {h:.6f}, m = {last.m:.6f} (relative step in h down to {fac:.0e})", flush=True)
    else:
        print(f"     binodal: m = {last.m:.8f}, beta f = {last.beta_f:.10f}, max|R| = {last.residual:.0e}; exact m = {exact.magnetization_triangular(beta):.8f}", flush=True)
    print(f"     passes {PASSES[0]}, {time.time() - t1:.0f}s", flush=True)

