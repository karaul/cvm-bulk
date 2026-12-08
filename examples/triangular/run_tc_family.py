"""Критическая температура семейств вытянутых кластеров на треугольной решетке ходом вдоль изотермы от чистой фазы.

family=chiral: параллелограммы 2xn с группой C6 (только повороты: три ориентации одного наклона);
family=trapezoid: трапеции из рядов n и n - 1 узлов, группа D6;
family=strip: параллелограммы 2xn, группа D6 (как run_tc_strips.py);
family=single: параллелограммы 2xn одной ориентации (группа C2, без поворотов на 60 градусов): анизотропное
приближение, энтропия S[2xn] - S[2x(n-1)] - S[1xn] + S[1x(n-1)], как у полосы в методе трансфер-матрицы;
(width=3: то же для параллелограммов 3xn);
family=weight3: параллелограммы 2xn, группа D6, суммарный вес базисных кластеров 3 вместо 6: каждая из шести
ориентаций берется с весом 1/2 (параметр weights; коэффициенты перекрытий пересчитываются по рекурсии Мебиуса;
это не стандартный КВМ).
При каждом beta ветвь ведется из поля h0 = 0.5 к h = 0 (field_walk). Критическая точка - beta, с которого
m(h = 0) > 0; если ветвь до h = 0 не доходит, находится порог, с которого она перестает доходить.

Запуск: python3 run_tc_family.py family=chiral [n ...] [step=0.01] [limit=250]
"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import *
OPT = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a); FAM = OPT.get("family", "chiral")
NS = [int(a) for a in sys.argv[1:] if "=" not in a] or [2, 3, 4, 5, 6]
STEP = float(OPT.get("step", 0.01)); LIMIT = float(OPT.get("limit", 250)); EX = exact.BETA_C_TRIANGULAR
T = Lattice(2, {"chiral": "C6", "single": "C2"}.get(FAM, "D6"), kind="triangular")
shape = {"chiral": lambda n: rect(2, n), "strip": lambda n: rect(2, n), "trapezoid": trapezoid, "weight3": lambda n: rect(2, n),
         "single": lambda n: rect(int(OPT.get("width", 2)), n)}[FAM]
WEIGHT = float(OPT.get("weight", 0.5)) if FAM == "weight3" else None
GRID = [round(0.200 + STEP * k, 4) for k in range(int(round(0.14 / STEP)) + 1)]
print(f"family {FAM}, lattice {T.name}")
for n in NS:
    t0 = time.time(); b = [shape(n)]; m = CVM(b, T, symmetrize=True, engine="auto", verbose=False, weights=None if WEIGHT is None else [WEIGHT])
    if FAM == "single": print(f"  bond types by direction: {m.pair_types}")
    print(f"\n=== {FAM} n = {n}: {len(b[0])} sites, {len(m.basics)} orientations, {m.n_unknowns} unknowns, sum rules {T.sum_rules(m.basics, m.weights)['got']}", flush=True)
    print("  entropy: " + "  ".join(f"{a:+g}x{k} S[{len(c)}]" if a is not None else f"(total {t:+g}) S[{len(c)}]" for c, a, k, t in T.classes(m.basics, m.weights)))
    print("  picture: " + to_tikz(b[0]))
    walk = lambda beta: field_walk(m, beta, verbose=False)
    print("  beta     reaches h = 0   m at the end   field at the end")
    res = {}
    for beta in GRID:
        w = walk(beta); res[beta] = w
        print(f"  {beta:.3f}    {'yes' if w.reached else 'no ':3s}             {w.result.m:.6f}       {w.h_end:.6f}", flush=True)
        if time.time() - t0 > LIMIT: print("  (time limit)"); break
    bs = sorted(res)
    para = [x for x in bs if res[x].reached and abs(res[x].result.m) < 1e-6]
    ordr = [x for x in bs if res[x].reached and res[x].result.m > 1e-6]
    lost = [x for x in bs if not res[x].reached]
    def bisect(lo, hi, test, tol=2e-6):
        while hi - lo > tol and time.time() - t0 < LIMIT + 120:
            mid = 0.5 * (lo + hi)
            if test(walk(mid)): hi = mid
            else: lo = mid
        return lo, hi
    if para and ordr and min(ordr) > max(para) and not [x for x in lost if max(para) < x < min(ordr)]:
        lo, hi = bisect(max(para), min(ordr), lambda w: w.reached and w.result.m > 1e-6)
        bc = 0.5 * (lo + hi)
        print(f"  spontaneous magnetization appears between beta = {lo:.6f} and {hi:.6f}: beta_c = {bc:.6f} ({100*(bc-EX)/EX:+.2f}% of exact)")
        for beta in (0.28, 0.30, 0.35):
            w = walk(beta)
            print(f"  beta {beta}: " + (f"m = {w.result.m:.8f}" if w.reached else f"branch ends at h = {w.h_end:.5f}") + f"   exact {exact.magnetization_triangular(beta):.8f}")
    if lost:
        ok = [x for x in bs if res[x].reached and x < min(lost)]
        if ok:
            lo, hi = bisect(max(ok), min(lost), lambda w: not w.reached, tol=1e-5)
            w = walk(hi)
            print(f"  the branch from the pure phase stops reaching h = 0 between beta = {lo:.5f} and {hi:.5f}; at {hi:.5f} it ends at h = {w.h_end:.5f}, m = {w.result.m:.5f}")
        print("  field at which the branch ends: " + ", ".join(f"{x:.3f}: {res[x].h_end:.4f}" for x in lost[::3]))
        back = [x for x in bs if res[x].reached and x > min(lost)]
        if back: print("  the branch reaches h = 0 again at beta = " + ", ".join(f"{x:.3f} (m = {res[x].result.m:.4f})" for x in back[:6]))
    print(f"  {time.time() - t0:.0f}s", flush=True)
