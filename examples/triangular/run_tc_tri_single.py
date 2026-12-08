"""Большой треугольник tri(n) в одной ориентации (группа D3: операции D6, сохраняющие треугольник).
Критическая точка: нуль обратной восприимчивости и ход вдоль изотермы; намагниченность при h = 0.
Запуск: python3 run_tc_tri_single.py [n ...]"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
from cvm_bulk.lattice import apply
D6 = Lattice(2, "D6", kind="triangular"); EX = exact.BETA_C_TRIANGULAR
ref = normalize(tri(3))
D3 = [op for op in D6.ops if normalize(apply(op, c) for c in tri(3)) == ref]
T = Lattice(2, group=D3, kind="triangular")
print(f"group of the triangle: {len(D3)} operations")
for n in [int(a) for a in sys.argv[1:]] or [2, 3, 4, 5]:
    t0 = time.time(); m = CVM([tri(n)], T, engine="auto", verbose=False)
    print(f"\n=== tri({n}), one orientation: {len(tri(n))} sites, {m.n_unknowns} unknowns, invariant {T.is_invariant(m.basics)}, sum rules {T.sum_rules(m.basics)['got']}", flush=True)
    print("  entropy: " + "  ".join(f"{a:+d}x{k} S[{len(c)}]" for c, a, k, _ in T.classes(m.basics)))
    bc, info = critical_point(m, 0.20, step=0.002, tol=1e-7, method="full" if m.n_unknowns <= 1500 else "newton", verbose=False)
    print(f"  zero of the inverse susceptibility: " + (f"beta_c = {bc:.6f} ({100*(bc-EX)/EX:+.2f}% of exact)" if bc else f"not found {info}") + f"  [{time.time()-t0:.0f}s]", flush=True)
    for beta in (0.24, 0.26, 0.28, 0.30, 0.35):
        w = field_walk(m, beta, verbose=False)
        print(f"  beta {beta}: " + (f"reaches h = 0, m = {w.result.m:.8f}" if w.reached else f"branch ends at h = {w.h_end:.5f}, m = {w.result.m:.5f}")
              + f"   exact {exact.magnetization_triangular(beta):.8f}  [{time.time()-t0:.0f}s]", flush=True)
