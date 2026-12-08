"""18-узельное приближение Пелиццолы (кластер 3x3x2, одна ориентация, группа D4h): намагниченность (табл. II)
и K_c (табл. I) статьи cond-mat/9910294. Запуск: python3 run_18.py [engine] [point|kc]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, critical_point, Divergence, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
mode = sys.argv[2] if len(sys.argv) > 2 else "point"
t0 = time.time()
m = CVM([box(3, 3, 2)], Lattice(3, "D4h"), name="18-point", engine=engine)
print(f"unknowns = {m.n_unknowns}; s/k = {m.entropy_formula()}; tables built in {time.time() - t0:.0f} s; engine: {m.engine}", flush=True)
if mode == "point":
    # холодный старт возможен только при умеренной намагниченности, поэтому начинаем с T = 4.2
    table = {4.2: 0.6572414, 4.0: 0.7509519, 3.7: 0.8399256, 3.4: 0.8972562, 4.3: 0.5891051, 4.4: 0.4905811, 4.5: 0.3067063}
    xi = None; x42 = None
    for T, mref in table.items():
        t1 = time.time()
        if T == 4.3:
            xi = x42
        try:
            r = m.solve(1.0 / T, 0.0, xi0=xi, m0=0.5)
        except Divergence as e:
            print(f"T = {T}: failed ({e})", flush=True); continue
        xi = r.xi
        if T == 4.2:
            x42 = r.xi
        print(f"T = {T}: m = {abs(r.m):.7f}  (paper {mref:.7f})  max|R| = {r.residual:.0e}, CG passes {r.n_cg}, {time.time() - t1:.1f} s", flush=True)
else:
    t1 = time.time()
    Kc, info = critical_point(m, 0.2190, step=0.0007, tol=1e-6)
    print(f"K_c = {Kc:.6f} (paper 0.2199); deviation from {exact.K_C_3D}: {100 * (1 - Kc / exact.K_C_3D):.2f}%  ({time.time() - t1:.0f} s)"
          if Kc else f"no critical point: {info}", flush=True)
