"""Ряды шестиугольников и трапеции в одной ориентации. Группа решетки - стабилизатор кластера в D6
(операции, переводящие кластер в себя с точностью до сдвига), без симметризации.
Критическая точка: нуль обратной восприимчивости; затем ход вдоль изотермы от чистой фазы при нескольких beta.
Запуск: python3 run_tc_single_shapes.py rows|trapezoids [n ...]"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
from cvm_bulk.lattice import apply
D6 = Lattice(2, "D6", kind="triangular"); EX = exact.BETA_C_TRIANGULAR
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
FAM = sys.argv[1]; NS = [int(a) for a in sys.argv[2:]]
shape = {"rows": lambda n: union(*[sh(hx, (k, 0)) for k in range(n)]), "trapezoids": trapezoid}[FAM]
for n in NS or ([1, 2, 3, 4] if FAM == "rows" else [2, 3, 4, 5, 6, 7]):
    t0 = time.time(); c = shape(n); ref = normalize(c)
    stab = [op for op in D6.ops if normalize(apply(op, x) for x in c) == ref]
    T = Lattice(2, group=stab, kind="triangular"); m = CVM([c], T, engine="auto", verbose=False)
    print(f"\n=== {FAM} n = {n}, one orientation: {len(c)} sites, stabilizer of {len(stab)} operations, {m.n_unknowns} unknowns, sum rules {T.sum_rules(m.basics)['got']}", flush=True)
    print("  entropy: " + "  ".join(f"{a:+d}x{k} S[{len(x)}]" for x, a, k, _ in T.classes(m.basics)))
    print("  picture: " + to_tikz(c))
    bc, info = critical_point(m, 0.20, step=0.002, tol=1e-7, method="full" if m.n_unknowns <= 1500 else "newton", verbose=False)
    print("  zero of the inverse susceptibility: " + (f"beta_c = {bc:.6f} ({100*(bc-EX)/EX:+.2f}% of exact)" if bc else f"not found {info}") + f"  [{time.time()-t0:.0f}s]", flush=True)
    for beta in (0.24, 0.26, 0.28, 0.30, 0.35):
        if time.time() - t0 > 200: print("  (time limit)"); break
        w = field_walk(m, beta, verbose=False)
        print(f"  beta {beta}: " + (f"reaches h = 0, m = {w.result.m:.8f}" if w.reached else f"branch ends at h = {w.h_end:.5f}, m = {w.result.m:.5f}")
              + f"   exact {exact.magnetization_triangular(beta):.8f}  [{time.time()-t0:.0f}s]", flush=True)
