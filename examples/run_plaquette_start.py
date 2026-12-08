"""Алгебраическое решение 2x2 как начальное приближение: сравнение трех видов старта.

1. Само приближение 2x2: алгебраическое решение (cvm_bulk.plaquette, формулы пакета cvm-plaquette) против
   итераций Ньютона-Крылова с холодного старта - сетка по температуре, полю и намагниченности.
2. Полосы 2xn, три задачи (симметричное решение при K = K*; упорядоченное при K = 0.46; заданная
   намагниченность m = 1e-4 при K = 0.43), три старта целевого уровня:
     chain     - цепочка 2x2 -> 2x3 -> ... -> 2xn, первый уровень алгебраический, далее перенос start_from;
     plaquette - алгебраическое решение 2x2, разложенное по плакетам целевого кластера, одно решение;
     cold      - холодный старт (некоррелированное состояние), одно решение.
   Печатаются суммарное число проходов сопряженных градиентов и время (без построения таблиц) и расхождение
   решений с цепочкой.
3. Кластеры, для которых очевидной цепочки нет (крест 4x4, К1 + 2x2): solve_along сам берет разложение
   по плакетам; сравнение с холодным стартом. Для 3x3 и 3x4 цепочка есть, приведены все три старта.

Запуск: python3 run_plaquette_start.py [N=9] [engine=auto] [cold_max=20000] [cold_n=9]
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, cross, star, solve_along, solve_ok, exact, plaquette, Divergence, default_trajectory

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N = int(opts.get("N", 9)); ENGINE = opts.get("engine", "auto"); COLD_MAX = int(opts.get("cold_max", 20000))
COLD_N = int(opts.get("cold_n", 9))                     # холодный старт считается только до этого уровня
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4"); T0 = time.time()


def attempt(model, K, **kw):
    t = time.time()
    try:
        r = model.solve(K, **kw)
    except Divergence:
        r = None
    return r, time.time() - t


# ---------------------------------------------------------------- 1. приближение 2x2
m2 = CVM([rect(2, 2)], SQ, name="2x2", engine=ENGINE, verbose=False)
print(f"kernel: {m2.kernel.name}; 2x2: beta_c = {plaquette.BETA_C:.9f}, beta_g = {plaquette.BETA_G:.9f}\n")
print("1. The 2x2 approximation: algebraic solution against Newton-Krylov iterations from a cold start")
both = alg = neither = 0; worst = 0.0; passes = 0; its = 0
for K in (0.05, 0.2, 0.35, 0.41, 0.4123, 0.42, 0.44, 0.5, 0.54, 0.56, 0.7, 1.0):
    for kw in (dict(), dict(m0=0.9), dict(m0=-0.9), dict(h=0.05), dict(h=-0.3), dict(h=0.01, m0=-0.9), dict(h=-0.002, m0=0.9),
               dict(m_fixed=1e-4), dict(m_fixed=0.3), dict(m_fixed=-0.6), dict(m_fixed=0.95)):
        a, _ = attempt(m2, K, **kw); b, _ = attempt(m2, K, start="cold", **kw)
        A = a is not None and a.info["start"] == "algebraic" and a.residual < 1e-7
        B = b is not None and b.residual < 1e-7
        if A and B:
            both += 1; worst = max(worst, np.abs(a.xi - b.xi).max(), abs(a.beta_f - b.beta_f)); passes += b.n_cg; its = max(its, a.iterations)
        elif A:
            alg += 1; print(f"   only the algebraic solution: K = {K}, {kw}: m = {a.m:.6f}, max|R| = {a.residual:.0e}")
        elif B:
            print(f"   ONLY THE ITERATIONS: K = {K}, {kw}: m = {b.m:.6f}")
        else:
            neither += 1
print(f"   {both} cases solved by both: largest difference {worst:.1e}; Newton iterations needed after the algebraic start: {its}; "
      f"the cold start took {passes} passes in total")
print(f"   {alg} cases solved only algebraically; {neither} cases without a solution (inside the region beta > beta_g where 2x2 has none)\n")

# ---------------------------------------------------------------- 2. полосы
print("2. Strips 2xn: total passes of conjugate gradients and time (tables excluded); difference of xi against the chain")
models = [m2] + [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=False) for n in range(3, N + 1)]
print(f"   [{time.time() - T0:.0f} s] tables ready\n", flush=True)
TASKS = [("symmetric, K = K*", KS, dict(ordered=False), dict(m0=0.0)),
         ("ordered, K = 0.46", 0.46, dict(ordered=True), dict(m0=0.8)),
         ("m = 1e-4, K = 0.43", 0.43, dict(m_fixed=1e-4), dict(m_fixed=1e-4))]
for title, K, kw_chain, kw_one in TASKS:
    print(f"   {title}")
    print("     n     chain: passes   time, s    plaquette: passes   time, s   difference    cold: passes   time, s   difference")
    for k in range(1, len(models)):
        n = k + 2
        t = time.time(); out = solve_along(SQ, K, trajectory=[[rect(2, j)] for j in range(2, n + 1)], models=models[:k + 1], verbose=False, **kw_chain)
        tc = time.time() - t; rc = out[-1][1]; pc = sum(r.n_cg for _, r in out)
        row = f"    {n:2d}     {pc:13d}   {tc:7.2f}   "
        for st, lim in (("plaquette", None), ("cold", COLD_MAX)):
            if st == "cold" and n > COLD_N:
                row += f"   {'not run':>16s}   {'-':>7s}   {'-':>10s} "; continue
            r, tt = attempt(models[k], K, start=st, max_passes=lim, **kw_one)
            if r is None or r.residual > 1e-7:
                row += f"   {'more than ' + str(lim) if lim else 'no solution':>16s}   {tt:7.2f}   {'-':>10s} "
            else:
                row += f"   {r.n_cg:16d}   {tt:7.2f}   {np.abs(r.xi - rc.xi).max():10.0e} "
        print(row, flush=True)
    print()

# ---------------------------------------------------------------- 3. кластеры без очевидной цепочки
print("3. Other clusters: what solve_along chooses by itself, against the cold start")
print("   cluster     chain   K       start chosen   levels   passes   time, s     cold: passes   time, s   difference   m")
for name, bs in (("cross 4x4", [cross(4)]), ("K1 + 2x2", [star(2), rect(2, 2)]), ("3x3", [rect(3, 3)]), ("3x4", [rect(3, 4)])):
    traj = default_trajectory(bs)
    ms = [CVM(b, SQ, engine=ENGINE, verbose=False) for b in traj] if traj else [CVM(bs, SQ, engine=ENGINE, verbose=False)]
    for K, kw, m0 in ((0.40, dict(ordered=False), 0.0), (0.46, dict(ordered=True), 0.8)):
        t = time.time(); out = solve_along(SQ, K, basics=bs, models=ms, verbose=False, **kw); tc = time.time() - t
        mdl, r = out[-1]; rc, tt = attempt(mdl, K, start="cold", m0=m0, max_passes=COLD_MAX)
        kind = "chain" if len(out) > 1 else r.info["start"]
        print(f"   {name:10s}  {'yes' if traj else 'no ':3s}     {K:.2f}    {kind:12s}   {len(out):3d}     {sum(x.n_cg for _, x in out):6d}   {tc:7.2f}     "
              + (f"{rc.n_cg:12d}   {tt:7.2f}   {np.abs(rc.xi - r.xi).max():10.0e}" if rc is not None and rc.residual < 1e-7 else f"{'no solution':>12s}   {tt:7.2f}   {'-':>10s}")
              + f"   {abs(r.m):.6f}", flush=True)
        if traj:
            rp, tp = attempt(mdl, K, start="plaquette", m0=m0)
            print(f"   {'':10s}  {'':3s}     {'':4s}    {'plaquette':12s}   {1:3d}     {rp.n_cg:6d}   {tp:7.2f}     {'':12s}   {'':7s}   {np.abs(rp.xi - r.xi).max():10.0e}")
print(f"\ntotal {time.time() - T0:.0f} s")
