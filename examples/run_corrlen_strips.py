"""Скорость сходимости по размеру кластера в парамагнитной фазе и точная корреляционная длина.

Для полос 2xn (n = 2..N) при h = 0 и K < K_c(2x2) разности соседних уровней d_n = v_n - v_(n+1)
(v - свободная энергия на узел или коррелятор ближайших соседей) убывают как

    d_n ~ (n + 1/2)^(-p) exp(-c n),

и c сравнивается с 2/xi точного решения на квадратной решетке: 1/xi = ln cth K - 2K (T > T_c).
Подгонка двумя способами: p задано (3 для свободной энергии, 2 для коррелятора) и p свободно.
Начальные приближения: 2x2 - холодный старт; каждый следующий уровень - перенос решения предыдущего
при том же K (CVM.start_from); все используемые величины - сошедшиеся решения своего уровня.

Запуск: python3 run_corrlen_strips.py [N] [engine] [файл.json]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, exact

N = int(sys.argv[1]) if len(sys.argv) > 1 else 9
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_corrlen_strips.json")
KGRID = [round(0.24 + 0.01 * i, 2) for i in range(18)]      # 0.24 ... 0.41: ниже K_c(2x2) = 0.4123
N_FIT = 4                                                   # в подгонку идут разности с n >= N_FIT
FLOOR = 3e-12                                               # разности меньше этого - на уровне точности решения
SQ = Lattice(2, "D4"); KS = exact.BETA_C_2D


def xi_inv(K):
    """Обратная корреляционная длина точного решения выше T_c (вдоль оси решетки)."""
    return float(np.log(1 / np.tanh(K)) - 2 * K)


t0 = time.time()
models = [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True) for n in range(2, N + 1)]
print(f"strips 2xn, n = 2..{N}, paramagnetic branch, h = 0; tables {time.time() - t0:.0f} s", flush=True)
rows = []
for K in KGRID:
    t1 = time.time(); xi = None; prev = None; f = []; e = []; passes = 0
    for model in models:
        x0 = None if prev is None else model.start_from(prev, xi)
        r = solve_ok(model, K, xi0=x0, m0=0.0, verbose=False)
        if r is None:
            raise RuntimeError(f"{model.name}: нет решения при K = {K}")
        f.append(r.beta_f); e.append(float(r.xi[model.type_of([(0, 0), (0, 1)])])); passes += r.n_cg
        prev, xi = model, r.xi
    rows.append({"K": K, "beta_f": f, "xi_nn": e, "two_over_xi_exact": 2 * xi_inv(K)})
    print(f"K = {K:.2f}: levels done, CG passes {passes}, {time.time() - t1:.1f} s", flush=True)

nn = np.arange(2, N)                                        # d_n относится к паре уровней (n, n+1)


def fit(v, p_fixed):
    d = np.abs(np.array(v[:-1]) - np.array(v[1:])); ok = (nn >= N_FIT) & (d > FLOOR)
    if ok.sum() < 3:
        return None
    x = nn[ok]; y = np.log(d[ok])
    c1 = -np.polyfit(x, y + p_fixed * np.log(x + 0.5), 1)[0]
    if ok.sum() >= 4:
        a, c2, p2 = np.linalg.lstsq(np.column_stack([np.ones(x.size), -x, -np.log(x + 0.5)]), y, rcond=None)[0]
    else:
        c2 = p2 = float("nan")
    return float(c1), float(c2), float(p2), int(ok.sum())


print("\nc from differences between neighbouring levels, against the exact 2/xi = 2 (ln coth K - 2K)")
print("          exact     free energy (p = 3)            nearest-neighbour correlator (p = 2)")
print("   K      2/xi      c        c/exact   free: c, p        c        c/exact   free: c, p        points")
for r in rows:
    ex = r["two_over_xi_exact"]; a = fit(r["beta_f"], 3.0); b = fit(r["xi_nn"], 2.0)
    r["fit_beta_f"] = a; r["fit_xi_nn"] = b
    s = lambda q: "   -        -        -      -   " if q is None else f"{q[0]:.4f}   {q[0] / ex:.4f}    {q[1]:.4f}  {q[2]:.2f}"
    print(f"  {r['K']:.2f}   {ex:.4f}    {s(a)}     {s(b)}     {a[3] if a else 0}, {b[3] if b else 0}")
with open(OUT, "w") as fh:
    json.dump({"N": N, "n_fit": N_FIT, "floor": FLOOR, "rows": rows}, fh, indent=1)
print(f"\nsaved {OUT}; total {time.time() - t0:.0f} s")
