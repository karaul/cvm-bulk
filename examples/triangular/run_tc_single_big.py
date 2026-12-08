"""Полосы одной ориентации (группа C2) побольше: критическая точка как нуль обратной восприимчивости
(critical_point, метод Ньютона-Крылова; для n <= 4 совпадение с ходом вдоль изотермы проверено),
затем спонтанная намагниченность ходом вдоль изотермы.
Запуск: python3 run_tc_single_big.py 2x8 | 3x5 [walk=0.30]"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T = Lattice(2, "C2", kind="triangular"); EX = exact.BETA_C_TRIANGULAR
OPT = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
for name in [a for a in sys.argv[1:] if "=" not in a]:
    w, n = map(int, name.split("x")); t0 = time.time()
    m = CVM([rect(w, n)], T, engine="auto", verbose=False)
    print(f"=== {name}, one orientation: {w*n} sites, {m.n_unknowns} unknowns, engine {m.engine}, grid {m.grid}, sum rules {T.sum_rules(m.basics)['got']}, tables {time.time()-t0:.0f}s", flush=True)
    print("  entropy: " + "  ".join(f"{a:+d}x{k} S[{len(c)}]" for c, a, k, _ in T.classes(m.basics)), flush=True)
    bc, info = critical_point(m, 0.262, step=0.002, tol=1e-7, verbose=False)
    print(f"  beta_c = {bc:.6f} ({100*(bc-EX)/EX:+.2f}% of exact), (exact - beta_c) n = {(EX-bc)*n:.4f}  [{time.time()-t0:.0f}s]" if bc else f"  no zero: {info}", flush=True)
    for beta in [float(x) for x in OPT.get("walk", "").split(",") if x]:
        wk = field_walk(m, beta, verbose=False)
        print(f"  beta {beta}: " + (f"m = {wk.result.m:.8f}" if wk.reached else f"branch ends at h = {wk.h_end:.5f}") + f"   exact {exact.magnetization_triangular(beta):.8f}  [{time.time()-t0:.0f}s]", flush=True)
