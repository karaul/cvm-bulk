"""Граница потери решения внутри бинодали: проверка методом Ньютона с полным якобианом.

Дополнение к run_degeneracy_strips.py. Там решение ведется методом Ньютона-Крылова, который находит
только минимумы; здесь шаг Ньютона делается с полным якобианом и решением линейной системы
(LU-разложение), так что метод сходится и к седловым точкам. Это позволяет различить:

  - потерю устойчивости: якобиан при фиксированной намагниченности перестает быть положительно
    определенным (меняется знак определителя, появляется отрицательное собственное значение),
    но решение существует и дальше;
  - отказ итераций Ньютона (критерий статьи 2023 года): решение с положительными вероятностями
    не находится даже полным методом Ньютона.

Порядок для каждых n и m: (А) продолжение по beta методом Ньютона-Крылова от 1.02 K_c(n) до его точки
потери beta_NK; (Б) от последнего решения - метод Ньютона с полным якобианом, шаг по beta дробится
при отказе до STEP_MIN. Шаг Ньютона укорачивается только ради положительности вероятностей.
Якобиан собирается по столбцам произведениями J e_k (ядро пакета); неизвестные - корреляторы типов
2..T (тип 0 - нормировка, тип 1 - намагниченность, она задана).

Кроме полос 2xn (аргумент - число n) считаются компактные приближения по имени: k1+2x2, 3x3, cross4.

Запуск: python3 run_degeneracy_newton.py n1 [n2 ...] [engine=auto] [m=0,0.2,0.4,0.6,0.8] [ratio_max=1.6] [maxit=40] [step0=2e-3] [step_min=2e-5] [out=файл.json]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.linalg import lu_factor, lu_solve, eigvalsh
from cvm_bulk import CVM, Lattice, rect, star, cross, Divergence

args = [a for a in sys.argv[1:] if "=" not in a]; opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
NS = [int(a) if a.isdigit() else a for a in args] or [2, 3, 4, 5, 6]
ENGINE = opts.get("engine", "auto")
MS = [float(x) for x in opts.get("m", "0,0.2,0.4,0.6,0.8").split(",")]
RATIO_MAX = float(opts.get("ratio_max", 1.6))
OUT = opts.get("out", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_degeneracy_newton.json"))
TOL = 1e-10; TOL_FLOOR = 1e-7; MAXIT = int(opts.get("maxit", 40)); STEP_MIN = float(opts.get("step_min", 2e-5))
STEP0 = float(opts.get("step0", 2e-3))
EIG_MAX = 3500                    # собственные значения считаются до EIG_MAX неизвестных
FRAC = {7: 0.6, 8: 0.97, 9: 0.99}          # с какой доли пути (K_c -> beta_NK) включается полный якобиан; по умолчанию 0
KC = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764,
      8: 0.432782523, 9: 0.433621764, 10: 0.434297776}
PAPER = {2: 1.3324, 3: 1.31, 4: 1.237, 5: 1.19, 6: 1.16, 7: 1.145, 8: 1.12}
SQ = Lattice(2, "D4")
# компактные приближения (имя в командной строке): базисные кластеры и K_c из examples/out_2d_native.txt
CLUSTERS = {"k1+2x2": ([star(2), rect(2, 2)], 0.419035), "3x3": ([rect(3, 3)], 0.426203), "cross4": ([cross(4)], 0.429561)}


def jacobian(model, theta):
    T = model.ntypes; J = np.empty((T, T)); e = np.zeros(T)
    for k in range(T):
        e[k] = 1.0; J[:, k] = model.kernel.jvp(theta, e); e[k] = 0.0
    return J[2:, 2:]


def newton(model, beta, m, xi0, want_eig=True):
    """Метод Ньютона с полным якобианом при фиксированной намагниченности.
    Возвращает словарь с решением и сведениями о якобиане либо None (отказ итераций)."""
    xi = np.array(xi0, float); xi[0] = 1.0; xi[1] = m; bare = model.bare(beta, 0.0); K = model.kernel
    ev = K.forward(xi, bare)
    if ev is None:
        return None
    prev_res = np.inf
    for it in range(MAXIT + 1):
        th, G, F, mn = ev; res = float(np.abs(G[2:]).max())
        J = jacobian(model, th)
        lu = lu_factor(J, check_finite=False)
        # останов: невязка меньше TOL, либо она перестала убывать на уровне округления (как в решателе пакета)
        floor = it >= 2 and res < TOL_FLOOR and res > 0.5 * prev_res
        prev_res = res
        if res < TOL or floor:
            d = np.diag(lu[0]); sign = float(np.prod(np.sign(d)) * (-1.0) ** int((lu[1] != np.arange(lu[1].size)).sum()))
            out = {"beta": beta, "xi": xi, "iterations": it, "residual": res, "min_theta": mn, "h": float(G[1] / beta),
                   "det_sign": sign, "logdet": float(np.log(np.abs(d)).sum())}
            if want_eig and J.shape[0] <= EIG_MAX:
                w = eigvalsh(J, check_finite=False)
                out["eig_min"] = float(w[0]); out["n_negative"] = int((w < 0).sum())
            return out
        if it == MAXIT:
            return None
        d = lu_solve(lu, -G[2:], check_finite=False)
        if not np.isfinite(d).all():
            return None
        lam = 1.0
        while lam > 1e-9:
            trial = xi.copy(); trial[2:] += lam * d
            ev = K.forward(trial, bare)
            if ev is not None:
                break
            lam *= 0.5
        else:
            return None
        xi = trial
    return None


def krylov_path(model, m, kc):
    """Этап А: метод Ньютона-Крылова до его точки потери. Возвращает (beta, xi) последнего решения."""
    b = 1.02 * kc; step = 0.004; xi = None; good = None; path = []
    while step >= 1e-4 and b <= RATIO_MAX * kc:
        try:
            r = model.solve(b, m_fixed=m, xi0=xi, verbose=False, max_passes=6000)
            ok = r.residual < 1e-7
        except Divergence:
            ok = False
        if ok:
            good = (b, r.xi); path.append(good); xi = r.xi; b += step
        else:
            if good is None:
                return None
            step *= 0.5; b = good[0] + step
    return path


data = {"tol": TOL, "step_min": STEP_MIN, "levels": []}
for n in NS:
    if n in CLUSTERS:
        basics, kc = CLUSTERS[n]; name = n
    else:
        basics, kc, name = [rect(2, n)], KC[n], f"2x{n}"
    model = CVM(basics, SQ, name=name, engine=ENGINE, verbose=True)
    pt = model.pair_types[0]; T = model.ntypes - 2
    print(f"{name}: K_c = {kc:.6f}, unknowns at fixed m: {T}"
          + (f"; paper beta_g/beta_c = {PAPER[n]:.3f}" if n in PAPER else ""), flush=True)
    rows = []
    for m in MS:
        t0 = time.time(); a = krylov_path(model, m, kc)
        if a is None:
            print(f"  m = {m:.2f}: no start", flush=True); continue
        b_nk = a[-1][0]; b_start = kc + FRAC.get(n, 0.0) * (b_nk - kc)
        b0, xi = max((q for q in a if q[0] <= b_start + 1e-12), key=lambda q: q[0], default=a[0])
        s = newton(model, b0, m, xi)
        if s is None:
            print(f"  m = {m:.2f}: full Newton fails already at the start, beta = {b0:.5f}", flush=True); continue
        row = {"m": m, "beta_NK": b_nk, "beta_start": b0, "path": []}
        def note(s):
            row["path"].append({k: v for k, v in s.items() if k != "xi"} | {"q": float(1 - s["xi"][pt])})
        note(s); b = b0; step = STEP0; unstable_from = None if s["det_sign"] > 0 and s.get("n_negative", 0) == 0 else b
        while step >= STEP_MIN and b + step <= RATIO_MAX * kc:
            s2 = newton(model, b + step, m, s["xi"])
            if s2 is None:
                step *= 0.5; continue
            b += step; s = s2; note(s)
            if T > 3000:
                print(f"    m = {m:.2f}: beta = {b:.5f} ({b / kc:.4f} K_c), Newton {s['iterations']}, min theta {s['min_theta']:.1e}, "
                      f"det sign {s['det_sign']:+.0f}, ln|det| {s['logdet']:.2f}" + (f", smallest eigenvalue {s['eig_min']:.2e}" if "eig_min" in s else "")
                      + f"  [{time.time() - t0:.0f} s]", flush=True)
            if unstable_from is None and (s["det_sign"] < 0 or s.get("n_negative", 0) > 0):
                unstable_from = b
            step = min(step * 2, 0.004)
        row["beta_fail"] = b; row["failed"] = b + STEP_MIN < RATIO_MAX * kc - 0.004; row["unstable_from"] = unstable_from
        rows.append(row); last = row["path"][-1]
        print(f"  m = {m:.2f} (theta_A = {(1 + m) / 2:.2f}): Newton-Krylov lost at {b_nk:.5f} ({b_nk / kc:.4f} K_c); "
              f"full Newton: " + (f"iterations fail after {b:.5f} ({b / kc:.4f} K_c)" if row["failed"] else
                                  f"solution followed to {b:.5f} ({b / kc:.4f} K_c), no failure")
              + f"; last solution: min theta {last['min_theta']:.1e}, 1 - xi_nn {last['q']:.4f}, h {last['h']:+.5f}, "
              f"det sign {last['det_sign']:+.0f}" + (f", negative eigenvalues {last['n_negative']}, smallest {last['eig_min']:.2e}"
                                                    if "eig_min" in last else "")
              + (f"; not positive definite from {unstable_from:.5f} ({unstable_from / kc:.4f} K_c)" if unstable_from else
                 "; positive definite along the whole path") + f"  [{time.time() - t0:.0f} s]", flush=True)
        data["levels"] = [l for l in data["levels"] if l["n"] != n] + [{"n": n, "name": name, "Kc": kc, "paper": PAPER.get(n), "rows": rows}]
        with open(OUT, "w") as f:
            json.dump(data, f, indent=1)
    print(flush=True)
print(f"saved {OUT}")
