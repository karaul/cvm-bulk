"""Промежуточный вывод (опция verbose). Запуск: python3 run_verbose_demo.py [engine]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, rect, box, critical_point, solve_along

E = sys.argv[1] if len(sys.argv) > 1 else "auto"
print('--- 1. verbose по умолчанию (True): быстрый поиск молчит'); m = CVM([rect(2, 4)], Lattice(2, "D4"), engine=E)
print("    beta_c =", round(critical_point(m, 0.30)[0], 6))
print('--- 2. verbose="all": все шаги прохода и деления пополам (точность 1e-5 для краткости)')
print("    beta_c =", round(critical_point(m, 0.38, tol=1e-5, verbose="all")[0], 6))
print('--- 3. verbose по умолчанию на долгом счете (18 узлов в 3D): вывод включается сам через несколько секунд')
big = CVM([box(3, 3, 2)], Lattice(3, "D4h"), engine=E)
print("    K_c =", round(critical_point(big, 0.2190, step=0.0007, tol=1e-5)[0], 6))
print('--- 4. verbose=False: ничего'); print("    K_c =", round(critical_point(big, 0.2190, step=0.0007, tol=1e-4, verbose=False)[0], 5))
