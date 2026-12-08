"""Цепочки для кластеров одной ориентации: треугольник (алгебраически) -> ... -> цель; сравнение с ходом вдоль изотермы."""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import *
T2, T3 = Lattice(2, "C2", kind="triangular"), Lattice(2, "D3", kind="triangular")
for lat, name, b in ((T3, "tri(5)", [tri(5)]), (T2, "2x6", [rect(2, 6)]), (T2, "2x7", [rect(2, 7)]), (T2, "3x5", [rect(3, 5)]), (T2, "2x8", [rect(2, 8)])):
    traj = default_trajectory(b, lat); t0 = time.time()
    models = [CVM(bs, lat, engine="auto", verbose=False) for bs in traj]
    print(f"\n=== {name}, group {lat.group}: {models[-1].n_unknowns} unknowns; chain of {len(traj)} levels: " + " -> ".join("+".join(str(len(c)) for c in bs) for bs in traj) + f" sites; tables {time.time()-t0:.0f}s", flush=True)
    for beta in (0.28, 0.30, 0.35):
        t1 = time.time(); out = solve_along(lat, beta, trajectory=traj, models=models, verbose=False)
        r = out[-1][1]; passes = sum(q.passes for _, q in out if q)
        print(f"  beta {beta}: chain   " + (f"m = {r.m:.8f}, passes {passes}, {time.time()-t1:.1f}s" if r else f"stopped at level {len(out)}") + f"   exact {exact.magnetization_triangular(beta):.8f}", flush=True)
        if beta == 0.30 and models[-1].n_unknowns < 30000:
            t1 = time.time(); w = field_walk(models[-1], beta, verbose=False)
            print(f"  beta {beta}: isotherm " + (f"m = {w.result.m:.8f}, passes {w.passes}, {time.time()-t1:.1f}s" if w.reached else w.note), flush=True)
