"""Изотерма ниже критической температуры: ветвь, идущая от малых плотностей, и точка, где она обрывается.

Проверка предположения автора: на рис. 4б статьи 2023 года о метастабильных состояниях потеря
решения получалась не при theta_A = 1/2, а со сдвигом, когда расчет изотермы от малых плотностей
переставал сходиться.

При заданном beta ветвь решения ведется по плотности theta_A = (1 + m)/2 от TH0 вверх методом
Ньютона с полным якобианом. Начальное приближение для следующей плотности - предиктор по касательной
(dxi/dm = -J^(-1) dR/dm), шаг по плотности дробится при отказе до DTH_MIN. Если ветвь не доходит до
1 - TH0, записывается точка обрыва theta_f и наименьшее собственное значение якобиана перед ней
(стремление к нулю означает точку поворота: ветвь заворачивает назад по плотности).
По симметрии ветвь, идущая от больших плотностей, обрывается при 1 - theta_f.

Затем делением пополам по beta находится температура, с которой ветвь перестает проходить насквозь.

Запуск: python3 run_isotherm_branch.py [n=3] [ratios=1.20,...] [th0=0.01] [dist=1.10,1.40] [engine=auto]
n: число (полоса 2xn) или имя k1+2x2, 3x3, cross4; dist: вместо порога печатается распределение числа частиц в кластере.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.linalg import lu_factor, lu_solve, eigvalsh
from cvm_bulk import CVM, Lattice, rect, star, cross

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
NAME = opts.get("n", "3")
CASES = {"k1+2x2": ([star(2), rect(2, 2)], 0.419035), "3x3": ([rect(3, 3)], 0.426203), "cross4": ([cross(4)], 0.429561)}
KCS = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764}
BASICS, KC = CASES[NAME] if NAME in CASES else ([rect(2, int(NAME))], KCS[int(NAME)])
LABEL = NAME if NAME in CASES else f"2x{NAME}"
RATIOS = [float(x) for x in opts.get("ratios", "1.20,1.25,1.28,1.30,1.32,1.35,1.40,1.50").split(",")]
TH0 = float(opts.get("th0", 0.01)); DTH = 0.005; DTH_MIN = 1e-6; TOL = 1e-10; MAXIT = 30
M = CVM(BASICS, Lattice(2, "D4"), engine=opts.get("engine", "auto"), verbose=False); T = M.ntypes
PT = M.pair_types[0]


def jac_full(th):
    J = np.empty((T, T)); e = np.zeros(T)
    for k in range(T):
        e[k] = 1.0; J[:, k] = M.kernel.jvp(th, e); e[k] = 0.0
    return J


def newton(beta, m, xi0):
    xi = np.array(xi0, float); xi[0] = 1.0; xi[1] = m; bare = M.bare(beta, 0.0)
    ev = M.kernel.forward(xi, bare)
    if ev is None:
        return None
    prev = np.inf
    for it in range(MAXIT + 1):
        th, G, F, mn = ev; res = float(np.abs(G[2:]).max()); Jf = jac_full(th); J = Jf[2:, 2:]
        if res < TOL or (it >= 2 and res < 1e-7 and res > 0.5 * prev):
            lu = lu_factor(J)
            return {"xi": xi, "h": float(G[1] / beta), "min_theta": mn, "q": float(1 - xi[PT]),
                    "tangent": lu_solve(lu, -Jf[2:, 1]), "eig_min": float(eigvalsh(J, subset_by_index=[0, 0])[0]), "its": it}
        prev = res
        if it == MAXIT:
            return None
        d = lu_solve(lu_factor(J), -G[2:]); lam = 1.0
        while True:
            tr = xi.copy(); tr[2:] += lam * d; ev = M.kernel.forward(tr, bare)
            if ev is not None:
                break
            lam *= 0.5
            if lam < 1e-10:
                return None
        xi = tr
    return None


_START = {}


def start(beta):
    """Решение при плотности TH0 и заданном beta. Холодный старт при малой плотности для больших кластеров
    не годится (вероятности некоррелированного состояния ниже машинной точности), поэтому:
    холодный старт при theta_A = 0.2 и высокой температуре (0.5 K_c), затем по плотности вниз до TH0,
    затем по beta вверх при плотности TH0 (она лежит вне бинодали, решение там гладкое)."""
    if "hot" not in _START:
        b = 0.5 * KC; th = 0.2; s = newton(b, 2 * th - 1, M.cold_start(2 * th - 1))
        frac = 0.2                                  # шаг по плотности - доля самой плотности, дробится при отказе
        while s is not None and th > TH0 + 1e-12:
            st = min(frac * th, th - TH0); g = s["xi"].copy(); g[2:] -= 2 * st * s["tangent"]
            s2 = newton(b, 2 * (th - st) - 1, g)
            if s2 is None:
                frac *= 0.5
                if frac < 1e-4:
                    s = None
                continue
            s = s2; th -= st
        _START["hot"] = s
    s = _START["hot"]; b = 0.5 * KC; m = 2 * TH0 - 1
    while s is not None and b < beta - 1e-12:
        st = min(0.01, beta - b); s2 = newton(b + st, m, s["xi"])
        if s2 is None:
            return None
        b += st; s = s2
    return s


def branch(beta, keep=False):
    """Ветвь от theta_A = TH0. Возвращает (theta конца, дошла ли до 1 - TH0, сведения о ходе)."""
    s = start(beta)
    if s is None:
        return None
    th = TH0; step = DTH; pts = [(th, s["h"], s["eig_min"], s["min_theta"], s["q"])]; xis = [(th, s["xi"])]
    while th < 1 - TH0 - 1e-12 and step >= DTH_MIN:
        st = min(step, 1 - TH0 - th); guess = s["xi"].copy(); guess[2:] += 2 * st * s["tangent"]
        s2 = newton(beta, 2 * (th + st) - 1, guess)
        # ветвь должна меняться непрерывно: поправка корректора должна быть мала по сравнению с шагом
        # предиктора, иначе это переход на другую ветвь, и шаг дробится
        # сравниваются только неизвестные (типы 2..T): намагниченность задана, и ее изменение в норму не входит;
        # порог 0.25 шага предиктора (при пороге 1 узкая складка перескакивается, и порог зависит от шага)
        if s2 is None or np.linalg.norm(s2["xi"][2:] - guess[2:]) > 0.25 * np.linalg.norm(guess[2:] - s["xi"][2:]) + 1e-6:
            step *= 0.5; continue
        th += st; s = s2; pts.append((th, s["h"], s["eig_min"], s["min_theta"], s["q"])); step = min(step * 1.5, DTH)
        if keep:
            xis.append((th, s["xi"]))
    if keep:
        return th, th >= 1 - TH0 - 1e-9, pts, xis
    return th, th >= 1 - TH0 - 1e-9, pts


def occupation(xi):
    """Распределение числа частиц A в (первом) базисном кластере: P(k), k = 0..N."""
    cells = BASICS[0]; n = len(cells); th = M.cluster_theta(cells, xi)
    k = np.array([bin(c).count("1") for c in range(1 << n)]); P = np.bincount(k, weights=th, minlength=n + 1)
    return P if abs((P * np.arange(n + 1)).sum() / n - (1 + xi[1]) / 2) < 1e-6 else P[::-1]


print(f"{LABEL}: K_c = {KC:.6f}, unknowns at fixed m: {T - 2}")
if "dist" in opts:                      # распределение числа частиц в кластере вдоль ветви от малых плотностей
    for ratio in [float(x) for x in opts["dist"].split(",")]:
        th_end, through, pts, xis = branch(ratio * KC, keep=True); a = np.array(pts)
        print(f"\n  beta/K_c = {ratio:.3f}: branch from small densities " + ("passes through" if through else f"ends at theta_A = {th_end:.4f}"))
        print("  theta_A    h           eig_min    P(k), k = 0.." + str(len(BASICS[0])) + " particles A in the cluster")
        want = [0.02, 0.03, 0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60]
        for w in want:
            j = int(np.argmin(np.abs(a[:, 0] - w)))
            if abs(a[j, 0] - w) < 0.006:
                print(f"   {a[j, 0]:.3f}    {a[j, 1]:+.6f}   {a[j, 2]:.1e}    " + " ".join(f"{x:.4f}" for x in occupation(xis[j][1])))
    sys.exit()
print("  beta/K_c   1/beta    branch from small densities                         smallest eigenvalue on the branch (at theta_A)   min theta at the end")
out = {"case": LABEL, "Kc": KC, "isotherms": []}
for ratio in RATIOS:
    r = branch(ratio * KC)
    th, through, pts = r; a = np.array(pts); k = int(np.argmin(a[:, 2]))
    out["isotherms"].append({"ratio": ratio, "theta_end": th, "through": bool(through), "points": pts})
    print(f"  {ratio:.3f}      {1 / (ratio * KC):.4f}    " + (f"passes to theta_A = {th:.2f}                              " if through else
          f"ends at theta_A = {th:.5f} (mirror branch ends at {1 - th:.5f})") + f"   {a[k, 2]:.2e} ({a[k, 0]:.4f})                 {a[-1, 3]:.1e}", flush=True)
# температура, с которой ветвь перестает проходить насквозь
lo = max([i["ratio"] for i in out["isotherms"] if i["through"]], default=None)
hi = min([i["ratio"] for i in out["isotherms"] if not i["through"] and (lo is None or i["ratio"] > lo)], default=None)
if lo is not None and hi is not None:
    while hi - lo > 2e-4:
        mid = 0.5 * (lo + hi); r = branch(mid * KC)
        if r[1]:
            lo = mid
        else:
            hi = mid; last = r
    th, _, pts = branch(hi * KC); a = np.array(pts)
    print(f"  the branch stops passing through between beta/K_c = {lo:.4f} and {hi:.4f}; at {hi:.4f} it ends at theta_A = {th:.4f}, "
          f"h = {a[-1, 1]:+.5f}, smallest eigenvalue there {a[-1, 2]:.1e}, min theta {a[-1, 3]:.1e}")
    out["threshold"] = {"lo": lo, "hi": hi, "theta": th}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"out_isotherm_branch_{LABEL}.json"), "w") as f:
    json.dump(out, f)
