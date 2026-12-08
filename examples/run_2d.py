"""Квадратная решетка: критические точки нескольких приближений. Запуск: python3 run_2d.py [engine]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, rect, star, cross, remove, critical_point, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
lat = Lattice(2, "D4")
k8 = remove(rect(3, 4), [(0, 0), (0, 3), (2, 0), (2, 3)])
k14 = remove(rect(4, 4), [(0, 0), (3, 3)])
# Полосы 2xn берутся в одной ориентации с типами по D4, как в статье об общем алгоритме;
# для кластеров без симметрии поворота на 90 обе ориентации добавляются явно (lat.symmetrized).
CASES = [("2x2", [rect(2, 2)]), ("K1 (star) alone", [star(2)]), ("K1 + 2x2", [star(2), rect(2, 2)]),
         ("3x3", [rect(3, 3)]), ("3x4 minus corners, both orientations", lat.symmetrized([k8])), ("cross 4x4", [cross(4)]),
         ("2x6, one orientation", [rect(2, 6)]),
         ("4x4 minus 2 diagonal corners, both orientations", lat.symmetrized([k14]))]
for name, basics in CASES:
    t0 = time.time()
    m = CVM(basics, lat, name=name, engine=engine)
    bc, info = critical_point(m, 0.10 if "alone" in name else 0.30)
    tail = (f"(beta J)_c = {bc:.6f}  deviation {100 * (1 - bc / exact.BETA_C_2D):.2f}%" if bc
            else f"no critical point: solution lost at beta J = {info[2]:.3f}")
    print(f"{name}: unknowns = {m.n_unknowns}; s/k = {m.entropy_formula()}; {tail}  [{m.engine}, {time.time() - t0:.1f} s]", flush=True)
