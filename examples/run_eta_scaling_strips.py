"""Скейлинг коэффициентов eta кластера 2x2 в точной критической точке.

Для полос 2xn, n = 2..N, берется симметричное решение (m = 0, h = 0) при K = K* и при K*(1 +- EPS).
При K > K_c(n) оно неустойчиво по нечетным корреляторам, но существует; решатель пакета остается
на нем, потому что при m = 0 нечетные корреляторы тождественно равны нулю. Начальное приближение
уровня n - перенос сошедшегося решения уровня n - 1 при том же K (CVM.start_from); 2x2 - холодный старт.

Считается:
  1) xi (пара соседей, диагональная пара, четверка) и eta кластера 2x2 (то же, разложение ln theta)
     при K*; для xi пары и диагонали известны точные значения 1/sqrt(2) и 2/pi;
  2) локальные показатели x из разностей соседних уровней d_n = v_n - v_(n+1) ~ n^(-(x+1)),
     то есть v_n - v_inf ~ n^(-x); для точно известных пределов - и прямо из отклонений;
  3) производные dv/dK при K* (центральная разность) и их рост с n;
  4) направление вектора разностей (d xi_nn, d xi_diag, d xi_quad) и то же для eta: если ведущая
     поправка одна, направление сходится; показатель длины разности - общий ведущий показатель;
  5) те же локальные показатели относительно переменной delta_n = K* - K_c(n) вместо n.

Запуск: python3 run_eta_scaling_strips.py [N=9] [engine=auto]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, fwht, exact

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N = int(opts.get("N", 9)); ENGINE = opts.get("engine", "auto"); EPS = 2e-3
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4"); PLAQ = rect(2, 2)
CL = {"nn": [3, 12, 5, 10], "diag": [9, 6], "quad": [15]}
EXACT = {"xi_nn": 1 / np.sqrt(2), "xi_diag": 2 / np.pi}
t0 = time.time()
models = [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True) for n in range(2, N + 1)]
ns = np.arange(2, N + 1, dtype=float)


def chain(K):
    out = []; prev = None; xi = None
    for model in models:
        x0 = None if prev is None else model.start_from(prev, xi)
        r = solve_ok(model, K, xi0=x0, m0=0.0, res_ok=1e-7, verbose=False)
        if r is None:
            raise RuntimeError(f"{model.name}: нет симметричного решения при K = {K}")
        th = model.cluster_theta(PLAQ, r.xi); eta = fwht(np.log(th)) / 16.0
        v = {"xi_nn": float(r.xi[model.type_of([(0, 0), (0, 1)])]), "xi_diag": float(r.xi[model.type_of([(0, 0), (1, 1)])]),
             "xi_quad": float(r.xi[model.type_of(PLAQ)]), "beta_f": r.beta_f, "residual": r.residual, "cg": r.n_cg}
        v.update({"eta_" + k: float(np.mean(eta[i])) for k, i in CL.items()})
        out.append(v); prev, xi = model, r.xi
    return out


A = {0: chain(KS), -1: chain(KS * (1 - EPS)), 1: chain(KS * (1 + EPS))}
NAMES = ["xi_nn", "xi_diag", "xi_quad", "eta_nn", "eta_diag", "eta_quad"]
V = {k: np.array([a[k] for a in A[0]]) for k in NAMES + ["beta_f"]}
D = {k: (np.array([a[k] for a in A[1]]) - np.array([a[k] for a in A[-1]])) / (2 * EPS * KS) for k in NAMES}
print(f"strips 2xn, n = 2..{N}; symmetric solution (m = 0) at K* = {KS:.9f}; {time.time() - t0:.0f} s\n")
print("1. Values at K*")
print("   n   " + "   ".join(f"{k:>11s}" for k in NAMES) + "    max|R|")
for i, n in enumerate(ns):
    print(f"  {int(n):2d}   " + "   ".join(f"{V[k][i]:11.8f}" for k in NAMES) + f"    {A[0][i]['residual']:.0e}")
print("  exact  " + "   ".join(f"{EXACT[k]:11.8f}" if k in EXACT else " " * 11 for k in NAMES))

nm = ns[:-1] + 0.5
def local_from_diffs(v):
    d = v[:-1] - v[1:]
    with np.errstate(all="ignore"):
        return -np.diff(np.log(np.abs(d))) / np.diff(np.log(nm)) - 1, d
print("\n2. Local exponents x: deviation from the limit ~ n^(-x)")
print("   from differences of neighbouring levels (pairs n, n+1 and n+1, n+2):")
print("   n..n+2   " + "   ".join(f"{k:>9s}" for k in NAMES))
X = {k: local_from_diffs(V[k])[0] for k in NAMES}
for i in range(len(ns) - 2):
    print(f"   {int(ns[i])}..{int(ns[i]) + 2}     " + "   ".join(f"{X[k][i]:9.4f}" for k in NAMES))
print("   from deviations from the exact values (pairs n, n+1):")
for k in EXACT:
    dev = V[k] - EXACT[k]
    print(f"   {k}: deviations " + " ".join(f"{x:+.2e}" for x in dev))
    print("   " + " " * len(k) + "  local x    " + " ".join(f"{x:.4f}" for x in -np.diff(np.log(np.abs(dev))) / np.diff(np.log(ns))))

print("\n3. Derivatives dv/dK at K* and their growth with n")
print("   n   " + "   ".join(f"{k:>10s}" for k in NAMES))
for i, n in enumerate(ns):
    print(f"  {int(n):2d}   " + "   ".join(f"{D[k][i]:10.5f}" for k in NAMES))
print("   increments per unit of ln n between neighbouring levels (constant = logarithmic growth):")
for k in NAMES:
    print(f"   {k:9s} " + " ".join(f"{x:8.4f}" for x in np.diff(D[k]) / np.diff(np.log(ns))))
print("   local power of growth d ln(dv/dK) / d ln n:")
for k in NAMES:
    print(f"   {k:9s} " + " ".join(f"{x:8.4f}" for x in np.diff(np.log(np.abs(D[k]))) / np.diff(np.log(ns))))

print("\n4. Direction of the vector of differences between neighbouring levels and the transverse remainder")
for label, keys in (("xi ", ["xi_nn", "xi_diag", "xi_quad"]), ("eta", ["eta_nn", "eta_diag", "eta_quad"])):
    dv = np.column_stack([V[k][:-1] - V[k][1:] for k in keys]); u = dv / np.linalg.norm(dv, axis=1)[:, None]
    print(f"   {label}: unit vectors of differences (components {', '.join(keys)}):")
    for i in range(len(u)):
        print(f"      {int(ns[i])}->{int(ns[i]) + 1}:  " + "  ".join(f"{x:+.5f}" for x in u[i]) + f"    |difference| = {np.linalg.norm(dv[i]):.3e}")
    with np.errstate(all="ignore"):
        xl = -np.diff(np.log(np.linalg.norm(dv, axis=1))) / np.diff(np.log(nm)) - 1
    print("      exponent of the length of the difference:    " + " ".join(f"{x:.3f}" for x in xl))
KC = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764,
      8: 0.432782523, 9: 0.433621764, 10: 0.434297776}        # run_scaling_strips.py
if all(int(n) in KC for n in ns):
    dl = np.log(np.array([KS - KC[int(n)] for n in ns]))
    print("\n5. The same exponents against delta_n = K* - K_c(n): deviation ~ delta_n^y")
    for k in EXACT:
        dev = np.abs(V[k] - EXACT[k]); print(f"   {k:9s} (from exact deviations)   " + " ".join(f"{x:.4f}" for x in np.diff(np.log(dev)) / np.diff(dl)))
    dm = 0.5 * (dl[:-1] + dl[1:])
    for k in NAMES:
        d = np.abs(V[k][:-1] - V[k][1:]); w = np.abs(np.diff(np.exp(dl)))      # d v / d delta ~ delta^(y-1)
        print(f"   {k:9s} (from differences)        " + " ".join(f"{x:.4f}" for x in np.diff(np.log(d / w)) / np.diff(dm) + 1))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_eta_scaling_strips.json"), "w") as f:
    json.dump({"K": KS, "eps": EPS, "n": ns.tolist(), "at_K": A[0], "minus": A[-1], "plus": A[1]}, f, indent=1)
print(f"\ntotal {time.time() - t0:.0f} s")
