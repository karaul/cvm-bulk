"""Критическая температура параллелограммов 2xn (треугольная решетка) ходом вдоль изотермы от чистой фазы.

При каждом beta ветвь ведется из поля h0 = 0.5 к h = 0 (cvm_bulk.field_walk). Выше критической температуры она
приходит в m = 0, ниже - в спонтанную намагниченность m > 0; критическая точка - beta, с которого m(h = 0) > 0.
Если ветвь до h = 0 не доходит, записывается поле обрыва, а порогом служит beta, с которого она перестает доходить.
Для сравнения - нуль обратной восприимчивости при m = 0 (полный метод Ньютона, шаг 0.001).

Запуск: python3 run_tc_strips.py [n ...] [step=0.005] [limit=400]
"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import *
T = Lattice(2, "D6", kind="triangular"); EX = exact.BETA_C_TRIANGULAR
NS = [int(a) for a in sys.argv[1:] if "=" not in a] or [2, 3, 4, 5, 6]
OPT = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
STEP = float(OPT.get("step", 0.005)); LIMIT = float(OPT.get("limit", 400))
GRID = [round(0.200 + STEP * k, 4) for k in range(int(round(0.14 / STEP)) + 1)]      # 0.200 ... 0.340
for n in NS:
    t0 = time.time(); m = CVM([rect(2, n)], T, symmetrize=True, engine="auto", verbose=False)
    meth = "full" if m.n_unknowns <= 300 else "newton"
    print(f"\n=== 2x{n}: {m.n_unknowns} unknowns, {len(m.basics)} orientations, engine {m.engine}, method {meth}", flush=True)
    walk = lambda b: field_walk(m, b, method=meth, verbose=False)
    print("  beta     reaches h = 0   m at the end   field at the end   points")
    res = {}
    for b in GRID:
        w = walk(b); res[b] = w
        print(f"  {b:.3f}    {'yes' if w.reached else 'no ':3s}             {w.result.m:.6f}       {w.h_end:.6f}           {len(w.points)}", flush=True)
        if time.time() - t0 > LIMIT: print("  (time limit)"); break
    bs = sorted(res)
    para = [b for b in bs if res[b].reached and abs(res[b].result.m) < 1e-6]
    ordr = [b for b in bs if res[b].reached and res[b].result.m > 1e-6]
    lost = [b for b in bs if not res[b].reached]
    def bisect(lo, hi, test, tol=2e-6):
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if test(walk(mid)): hi = mid
            else: lo = mid
        return lo, hi
    if para and ordr and min(ordr) > max(para) and not [b for b in lost if max(para) < b < min(ordr)]:
        lo, hi = bisect(max(para), min(ordr), lambda w: w.reached and w.result.m > 1e-6)
        print(f"  spontaneous magnetization appears between beta = {lo:.6f} and {hi:.6f}: beta_c = {0.5*(lo+hi):.6f} ({100*(0.5*(lo+hi)-EX)/EX:+.2f}% of exact)")
    if lost:
        ok = [b for b in bs if res[b].reached and b < min(lost)]
        if ok:
            lo, hi = bisect(max(ok), min(lost), lambda w: not w.reached)
            w = walk(hi)
            print(f"  the branch from the pure phase stops reaching h = 0 between beta = {lo:.6f} and {hi:.6f}; at {hi:.6f} it ends at h = {w.h_end:.5f}, m = {w.result.m:.5f}")
        print(f"  field at which the branch ends: " + ", ".join(f"{b:.3f}: {res[b].h_end:.4f}" for b in lost[::3]))
        back = [b for b in bs if res[b].reached and b > min(lost)]
        if back: print(f"  the branch reaches h = 0 again at beta = " + ", ".join(f"{b:.3f} (m = {res[b].result.m:.4f})" for b in back[:6]))
    if m.n_unknowns <= 1500:
        try:
            bc, info = critical_point(m, 0.20, step=0.001, method="full", verbose=False)
            print(f"  zero of the inverse susceptibility at m = 0: " + (f"{bc:.6f}" if bc else f"not found {info}"))
        except Exception as e:
            print("  zero of the inverse susceptibility: error", str(e)[:80])
    print(f"  {time.time() - t0:.0f}s", flush=True)

