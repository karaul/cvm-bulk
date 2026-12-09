"""Диагональная лесенка из k плакетов 2x2 (2k + 2 узла): k = 1 - квадрат 2x2, k = 2 - 2x3, k = 3 - 3x3 без угла,
дальше плакеты приклеиваются зигзагом (вправо, вверх, вправо, ...). Одна ориентация (группа D2d: отражения в
диагоналях) и обе ориентации (D4, симметризация). Критическая точка, ошибка beta f при beta J = 0.30,
намагниченность в точной критической точке.  Запуск: python3 run_ladder.py [kmax] [engine]"""
import os, sys, time, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, critical_point, solve_ok, exact, to_ascii

KMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
KS = exact.BETA_C_2D; FX30 = -0.7905590710


def ladder(k):
    cells = set(); x = y = 0
    for i in range(k):
        cells |= {(y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1)}
        if i % 2 == 0: x += 1
        else: y += 1
    return sorted(cells)


for k in (3, 4, 6):
    print(f"k = {k}:"); print(to_ascii(ladder(k), "   "))
VAR = [("one orientation, D2d", Lattice(2, "D2d"), False), ("both orientations, D4", Lattice(2, "D4"), True)]
for name, lat, sym in VAR:
    print(f"\n=== ladder, {name}")
    print("  k sites unknowns  K_c        K*-K_c     (2k+1)(K*-K_c)  err beta f(0.30)*1e6   m(K*)       local exp   time")
    prev = None; xi_prev = None; mprev = None
    for k in range(1, KMAX + 1):
        t = time.time(); m = CVM([ladder(k)], lat, symmetrize=sym, engine=ENGINE, verbose=False)
        kc = critical_point(m, 0.30, verbose=False)[0]
        r30 = solve_ok(m, 0.30, verbose=False)
        r = None                                     # упорядоченное решение в точной K*: подводка от предыдущей лесенки
        if mprev is not None and xi_prev is not None:
            try: r = solve_ok(m, KS, xi0=m.start_from(mprev, xi_prev), verbose=False, max_passes=20000)
            except Exception: r = None
        if r is None or abs(r.m) < 1e-3:
            r = solve_ok(m, KS, m0=0.8, verbose=False, max_passes=20000)
        mm = None if r is None or abs(r.m) < 1e-3 else abs(r.m)
        le = "" if (mm is None or prev is None) else f"{math.log(prev[1] / mm) / math.log((2 * k + 1) / (2 * prev[0] + 1)):.4f}"
        print(f" {k:2d}  {2 * k + 2:3d}  {m.n_unknowns:7d}  " + (f"{kc:.6f}   {KS - kc:.6f}   {(2 * k + 1) * (KS - kc):.4f}  " if kc else "none       -          -       ")
              + f"      {'none' if r30 is None else format((r30.beta_f - FX30) * 1e6, '+.4f'):>10s}        {'none' if mm is None else format(mm, '.6f'):>9s}   {le:>8s}   {time.time() - t:.0f} s", flush=True)
        if mm is not None: prev = (k, mm); xi_prev = r.xi; mprev = m
        if k == 3: print("       s/k =", m.entropy_formula())
