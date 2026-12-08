"""Простая кубическая решетка: сверка с табл. I статьи A. Pelizzola, cond-mat/9910294. Запуск: python3 run_3d.py [engine]"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, star, critical_point, exact

engine = sys.argv[1] if len(sys.argv) > 1 else "auto"
lat = Lattice(3, "Oh")
CASES = [("pair (Bethe, z=6)", [box(2, 1, 1)], 0.20273, 0.15), ("square", [box(2, 2, 1)], 0.21693, 0.15),
         ("cube", [box(2, 2, 2)], 0.21829, 0.15), ("star K1 alone", [star(3)], None, 0.02),
         ("star + cube", [star(3), box(2, 2, 2)], 0.2187, 0.15)]
for name, basics, ref, start in CASES:
    t0 = time.time()
    m = CVM(basics, lat, name=name, symmetrize=True, engine=engine)
    Kc, info = critical_point(m, start, step=0.005, stop=0.30)
    tail = (f"K_c = {Kc:.6f} (paper: {ref}); deviation from {exact.K_C_3D}: {100 * (1 - Kc / exact.K_C_3D):.2f}%" if Kc
            else f"no critical point: solution lost at K = {info[2]:.3f}")
    print(f"{name}: unknowns = {m.n_unknowns}; sum rules {lat.sum_rules(m.basics)['got']}; s/k = {m.entropy_formula()}; {tail}"
          f"  [{m.engine}, {time.time() - t0:.1f} s]", flush=True)
