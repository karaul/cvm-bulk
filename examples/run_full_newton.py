"""Метод Ньютона с собранным якобианом (solve(..., method="full")) против метода Ньютона-Крылова на полосах 2xn.

Для каждого уровня n три задачи; каждая решается двумя методами с одного начального приближения
(перенос решения предыдущего уровня, CVM.start_from; для 2x2 холодный старт):
  A. симметричное решение при K = K*, h = 0: якобиан берется только в блоке четных типов;
  B. упорядоченное решение при K = 0.46, h = 0;
  C. заданная намагниченность m = 1e-4 при K = 0.43 (так считается обратная восприимчивость).
Печатаются число итераций, время, число неизвестных, определенность якобиана и расхождение решений.
В конце пример седла: старт рядом с неустойчивым симметричным решением выше K_c. Метод Ньютона-Крылова
уходит оттуда к минимуму (упорядоченному решению), метод с полным якобианом сходится к ближайшей
стационарной точке, то есть к самому неустойчивому решению, и сообщает, что якобиан не положительно определен.

Запуск: python3 run_full_newton.py [N=8] [engine=auto] [nc=7]     (nc - до какого уровня считать задачу C)
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, exact

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N = int(opts.get("N", 8)); ENGINE = opts.get("engine", "auto"); NC = int(opts.get("nc", 7))
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4"); T0 = time.time()
CASES = [("A", "symmetric, K = K*", KS, dict(m0=0.0), N), ("B", "ordered, K = 0.46", 0.46, dict(m0=0.9), N),
         ("C", "m = 1e-4, K = 0.43", 0.43, dict(m_fixed=1e-4), NC)]
models = [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True) for n in range(2, N + 1)]
print(f"kernel: {models[0].kernel.name}; strips 2xn, n = 2..{N}\n", flush=True)
print(" n  case                 unknowns      Newton-Krylov                  full Jacobian                                     difference")
print("                         all    full   iter  passes   time, s         iter  time, s  (assembly + factorization)  definite   max|d xi|  d(beta f)")
for tag, title, K, kw, nmax in CASES:
    prev = None; xi = None
    for model in models:
        n = int(model.name[2:])
        if n > nmax:
            break
        start = dict(kw) if prev is None else dict({k: v for k, v in kw.items() if k == "m_fixed"}, xi0=model.start_from(prev, xi))
        t = time.time(); a = model.solve(K, **start); ta = time.time() - t
        t = time.time(); b = model.solve(K, method="full", **start); tb = time.time() - t
        i = b.info
        print(f"{n:2d}  {tag}. {title:18s} {model.n_unknowns:6d} {i['unknowns']:6d}   {a.iterations:3d}  {a.n_cg:6d}  {ta:7.2f}         "
              f"{b.iterations:3d}  {tb:7.2f}  ({i['t_assemble']:7.2f} + {i['t_factor']:7.2f})            {'yes' if i['positive_definite'] else 'no':3s}"
              f"        {np.abs(a.xi - b.xi).max():.1e}    {abs(a.beta_f - b.beta_f):.1e}", flush=True)
        prev, xi = model, a.xi
    print()

model = models[min(1, len(models) - 1)]; K = 0.45
sym = model.solve(K); ordered = model.solve(K, m0=0.9)
print(f"Saddle, {model.name}, K = {K} (above K_c): symmetric solution beta f = {sym.beta_f:.10f}, ordered m = {ordered.m:.6f}, beta f = {ordered.beta_f:.10f}")
print("  start m    Newton-Krylov: m, iterations, max|R|, flags              full Jacobian: m, iterations, max|R|, definite")
for eps in (1e-6, 1e-3, 1e-2):
    x = sym.xi.copy(); x[1] = eps
    a = model.solve(K, xi0=x); b = model.solve(K, xi0=x, method="full")
    print(f"  {eps:.0e}      {a.m:9.6f}  {a.iterations:3d}  {a.residual:.1e}  converged {a.converged}, floor {a.floor}".ljust(72)
          + f"{b.m:10.2e}  {b.iterations:3d}  {b.residual:.1e}  {'yes' if b.info['positive_definite'] else 'no'}")
print(f"\ntotal {time.time() - T0:.0f} s")
