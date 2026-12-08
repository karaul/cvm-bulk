"""Траектории: очевидная (строится сама) и заданная во входных данных. Запуск: python3 run_trajectory.py [engine]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import Lattice, rect, box, star, cross, remove, default_trajectory, solve_along, exact

E = sys.argv[1] if len(sys.argv) > 1 else "auto"
SQ = Lattice(2, "D4")
show = lambda tr: " -> ".join("+".join("x".join(str(max(c[k] for c in b) + 1) for k in range(len(b[0]))) + f"[{len(b)}]" for b in bs) for bs in tr)

print("1. obvious trajectory, strip 2x7, beta J = 0.50:", show(default_trajectory([rect(2, 7)])))
solve_along(SQ, 0.50, basics=[rect(2, 7)], engine=E, verbose=True)
print("2. obvious trajectory, rectangle 3x4, beta J = 0.50:", show(default_trajectory([rect(3, 4)])))
solve_along(SQ, 0.50, basics=[rect(3, 4)], engine=E, verbose=True)
print("3. obvious trajectory, 3D 3x3x2 (18-point, D4h), T = 3.7:", show(default_trajectory([box(3, 3, 2)])))
solve_along(Lattice(3, "D4h"), 1 / 3.7, basics=[box(3, 3, 2)], engine=E, verbose=True)
print("4. not obvious: cross 4x4 ->", default_trajectory([cross(4)]), "; trajectory given in the input: 2x2 -> K1+2x2 -> 3x3 -> cross 4x4")
solve_along(SQ, 0.50, trajectory=[[rect(2, 2)], [star(2), rect(2, 2)], [rect(3, 3)], [cross(4)]], engine=E, verbose=True)
k14 = remove(rect(4, 4), [(0, 0), (3, 3)])
print("5. given trajectory: 2x2 -> 3x3 -> cross 4x4 -> 4x4 minus 2 diagonal corners (both orientations)")
solve_along(SQ, 0.50, trajectory=[[rect(2, 2)], [rect(3, 3)], [cross(4)], SQ.symmetrized([k14])], engine=E, verbose=True)
print(f"exact magnetization at beta J = 0.50: {exact.magnetization_2d(0.50):.8f}")
