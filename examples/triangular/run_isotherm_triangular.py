"""Треугольная решетка: ход вдоль изотермы от малых плотностей (по образцу examples/run_isotherm_branch.py).

При заданном beta ветвь решения ведется по плотности theta_A = (1 + m)/2 от TH0 вверх методом Ньютона с полным
якобианом; предиктор по касательной, шаг по плотности дробится при отказе до DTH_MIN. Критерий отказа - отказ
итераций Ньютона. Печатается: проходит ли ветвь насквозь или где обрывается; точка бинодали (нуль поля h на ветви
при theta_A < 1/2); наибольшее поле на ветви; наименьшее собственное значение якобиана; по запросу - распределение
числа частиц в кластере P(k).

Запуск: python3 run_isotherm_triangular.py name=tri3 [betas=0.22,0.24,...] [dist=0.26] [th0=0.01] [dth=0.005] [threshold=1]
"""
import sys, time
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from scipy.linalg import lu_factor, lu_solve, eigvalsh
from cvm_bulk import CVM, Lattice, box, rect, tri, disk, hexagon, exact

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
hx = hexagon(); union = lambda *cs: sorted(set().union(*[set(c) for c in cs])); sh = lambda c, t: [(x + t[0], y + t[1]) for x, y in c]
CASES = {"tri3": [tri(3)], "2x3": [rect(2, 3)], "3x4": [box(3, 4)], "row3": [union(*[sh(hx, (k, 0)) for k in range(3)])],
         "disk3": [disk(3)], "3x3": [box(3, 3)], "hexagon": [hx], "tri4+hex": [tri(4), hx]}
NAME = opts.get("name", "tri3"); BASICS = CASES[NAME]; KC = exact.BETA_C_TRIANGULAR
BETAS = [float(x) for x in opts.get("betas", "0.20,0.22,0.24,0.26,0.28,0.30").split(",")]
TH0 = float(opts.get("th0", 0.01)); DTH = float(opts.get("dth", 0.005)); DTH_MIN = 1e-6; TOL = 1e-10; MAXIT = 30
LAT = Lattice(2, "D6", kind="triangular")
M = CVM(BASICS, LAT, symmetrize=True, engine=opts.get("engine", "auto"), verbose=False); T = M.ntypes; PT = M.pair_types[0]
BIG = max(M.basics, key=len)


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
            return {"xi": xi, "h": float(G[1] / beta), "min_theta": mn, "ss": float(xi[PT]), "beta_f": float(F),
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
    """Решение при плотности TH0: холодный старт при theta_A = 0.2 и высокой температуре (0.5 K_c), затем
    по плотности вниз до TH0, затем по beta вверх при плотности TH0 (она лежит вне бинодали)."""
    if "hot" not in _START:
        b = 0.5 * KC; th = 0.2; s = newton(b, 2 * th - 1, M.cold_start(2 * th - 1)); frac = 0.2
        while s is not None and th > TH0 + 1e-12:
            st = min(frac * th, th - TH0); g = s["xi"].copy(); g[2:] -= 2 * st * s["tangent"]
            s2 = newton(b, 2 * (th - st) - 1, g)
            if s2 is None:
                frac *= 0.5
                if frac < 1e-4:
                    s = None
                continue
            s = s2; th -= st
        _START["hot"] = (b, s)
    b, s = _START["hot"]; m = 2 * TH0 - 1
    if s is None:
        return None
    key = max((k for k in _START if isinstance(k, float) and k <= beta + 1e-12), default=None)
    if key is not None:
        b, s = key, _START[key]
    while b < beta - 1e-12:
        st = min(0.01, beta - b); s2 = newton(b + st, m, s["xi"])
        if s2 is None:
            return None
        b += st; s = s2
    _START[round(beta, 10)] = s
    return s


def branch(beta, keep=False):
    s = start(beta)
    if s is None:
        return None
    th = TH0; step = DTH; pts = [(th, s["h"], s["eig_min"], s["min_theta"], s["ss"], s["beta_f"])]; xis = [(th, s["xi"])]
    while th < 1 - TH0 - 1e-12 and step >= DTH_MIN:
        st = min(step, 1 - TH0 - th); guess = s["xi"].copy(); guess[2:] += 2 * st * s["tangent"]
        s2 = newton(beta, 2 * (th + st) - 1, guess)
        if s2 is None or np.linalg.norm(s2["xi"] - guess) > 1.0 * np.linalg.norm(guess - s["xi"]) + 1e-6:
            step *= 0.5; continue
        th += st; s = s2; pts.append((th, s["h"], s["eig_min"], s["min_theta"], s["ss"], s["beta_f"])); step = min(step * 1.5, DTH)
        if keep:
            xis.append((th, s["xi"]))
    return (th, th >= 1 - TH0 - 1e-9, pts, xis) if keep else (th, th >= 1 - TH0 - 1e-9, pts)


_SYM = {}


def symmetric(beta):
    """Симметричное решение (m = 0) при заданном beta: продолжение по beta от 0.15 шагом 0.002 (с кэшем)."""
    key = max((k for k in _SYM if k <= beta + 1e-12), default=None)
    b0, x = (key, _SYM[key]) if key is not None else (0.15, None)
    if x is None:
        x = M.solve(0.15, method="full").xi; _SYM[0.15] = x
    while b0 < beta - 1e-12:
        st = min(0.002, beta - b0)
        try:
            r = M.solve(b0 + st, xi0=x, method="full")
        except Exception:
            return None
        if not (r.converged and r.residual < 1e-9 and abs(r.m) < 1e-9):
            return None
        b0 = round(b0 + st, 10); x = r.xi; _SYM[b0] = x
    return x


def branch_from_centre(beta):
    """Ветвь от центра изотермы (theta_A = 1/2, m = 0) в сторону малых плотностей."""
    x = symmetric(beta)
    if x is None:
        return None
    s = newton(beta, 0.0, x)
    if s is None:
        return None
    th = 0.5; step = DTH; pts = [(th, s["h"], s["eig_min"], s["min_theta"], s["ss"], s["beta_f"])]
    while th > TH0 + 1e-12 and step >= DTH_MIN:
        st = min(step, th - TH0); guess = s["xi"].copy(); guess[2:] -= 2 * st * s["tangent"]
        s2 = newton(beta, 2 * (th - st) - 1, guess)
        if s2 is None or np.linalg.norm(s2["xi"] - guess) > 1.0 * np.linalg.norm(guess - s["xi"]) + 1e-6:
            step *= 0.5; continue
        th -= st; s = s2; pts.append((th, s["h"], s["eig_min"], s["min_theta"], s["ss"], s["beta_f"])); step = min(step * 1.5, DTH)
    return th, th <= TH0 + 1e-9, pts


def potential(pts, beta):
    """(h, beta f(h)) вдоль ветви: beta f(h) = beta g(m) - beta h m, m = 2 theta_A - 1."""
    a = np.array(pts); return a[:, 1], a[:, 5] - beta * a[:, 1] * (2 * a[:, 0] - 1)


def occupation(xi):
    n = len(BIG); th = M.cluster_theta(BIG, xi)
    k = np.array([bin(c).count("1") for c in range(1 << n)]); P = np.bincount(k, weights=th, minlength=n + 1)
    return P if abs((P * np.arange(n + 1)).sum() / n - (1 + xi[1]) / 2) < 1e-6 else P[::-1]


def describe(beta, r):
    th, through, pts = r[:3]; a = np.array(pts)
    left = a[a[:, 0] < 0.5 - 1e-9]
    zero = None
    for i in range(len(left) - 1):                   # бинодаль: поле проходит через нуль снизу вверх при theta_A < 1/2
        if left[i, 1] < 0 <= left[i + 1, 1]:
            t = -left[i, 1] / (left[i + 1, 1] - left[i, 1]); zero = left[i, 0] + t * (left[i + 1, 0] - left[i, 0]); break
    k = int(np.argmin(a[:, 2])); j = int(np.argmax(left[:, 1])) if len(left) else 0
    return (f"  {beta:.4f}  " + (f"passes through            " if through else f"ends at theta_A = {th:.5f}  ")
            + (f"  binodal: theta_A = {zero:.5f}, m = {1 - 2 * zero:.5f}" if zero is not None else "  no zero of h at theta_A < 1/2      ")
            + f"   max h (theta < 1/2) = {left[j, 1]:+.5f} at {left[j, 0]:.3f}   min eig {a[k, 2]:.1e} at {a[k, 0]:.3f}   min theta at the end {a[-1, 3]:.1e}")


t0 = time.time()
print(f"{NAME}: {T - 1} unknowns ({T - 2} at fixed m), engine {M.engine}; exact beta_c = {KC:.6f}; isotherms from theta_A = {TH0}", flush=True)
if "dist" in opts:
    for beta in [float(x) for x in opts["dist"].split(",")]:
        r = branch(beta, keep=True); th_end, through, pts, xis = r; a = np.array(pts)
        print(f"\n  beta = {beta}: branch from small densities " + ("passes through" if through else f"ends at theta_A = {th_end:.4f}"))
        print(f"  theta_A    h           <ss>      eig_min    P(k), k = 0..{len(BIG)} particles A in the largest basic cluster")
        for w in [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50]:
            j = int(np.argmin(np.abs(a[:, 0] - w)))
            if abs(a[j, 0] - w) < 0.006:
                print(f"   {a[j, 0]:.3f}    {a[j, 1]:+.6f}   {a[j, 4]:.5f}   {a[j, 2]:.1e}    " + " ".join(f"{x:.4f}" for x in occupation(xis[j][1])))
    sys.exit()
if "both" in opts:                    # обе ветви: от малых плотностей и от центра; поле перехода между ними
    print("  beta     gas branch: theta_A up to, h there | centre branch: theta_A down to, h there, h/m at centre | overlap in h | transition field (equal beta f), m_gas -> m_centre")
    for beta in [float(x) for x in opts["both"].split(",")]:
        g = branch(beta); c = branch_from_centre(beta)
        line = f"  {beta:.4f}   "
        if g is None or c is None:
            print(line + ("gas branch not started; " if g is None else "") + ("no symmetric solution" if c is None else ""), flush=True); continue
        ga = np.array(g[2]); ca = np.array(c[2])
        slope = (ca[1, 1] - ca[0, 1]) / (2 * (ca[1, 0] - ca[0, 0])) if len(ca) > 1 else float("nan")
        line += (f"passes through            " if g[1] else f"{g[0]:.5f}, h = {ga[-1, 1]:+.5f}") + " | "
        line += (f"reaches theta_A = {TH0}" if c[1] else f"{c[0]:.5f}, h = {ca[-1, 1]:+.5f}") + f", h/m = {slope:+.4f} | "
        if not g[1] and not c[1]:
            hg, fg = potential(g[2], beta); hc, fc = potential(c[2], beta)
            lo, hi = max(hg.min(), hc.min()), min(hg.max(), hc.max())
            if lo < hi:
                og = np.argsort(hg); oc = np.argsort(hc); hh = np.linspace(lo, hi, 2001)
                d = np.interp(hh, hg[og], fg[og]) - np.interp(hh, hc[oc], fc[oc]); k = np.where(d[:-1] * d[1:] <= 0)[0]
                line += f"h from {lo:+.5f} to {hi:+.5f} | "
                if len(k):
                    ht = hh[k[0]] - d[k[0]] * (hh[k[0] + 1] - hh[k[0]]) / (d[k[0] + 1] - d[k[0]])
                    mg = np.interp(ht, hg[og], (2 * ga[:, 0] - 1)[og]); mc = np.interp(ht, hc[oc], (2 * ca[:, 0] - 1)[oc])
                    line += f"h_t = {ht:+.5f}, m: {mg:+.4f} -> {mc:+.4f}"
                else:
                    line += "beta f(h) of the two branches do not cross: " + ("gas branch lower" if d.mean() < 0 else "centre branch lower")
            else:
                line += "branches do not overlap in h"
        print(line + f"   [{time.time() - t0:.0f}s]", flush=True)
    sys.exit()
print("  beta    branch from small densities   binodal point (zero of h)                    largest field before the centre          Jacobian")
res = {}
for beta in BETAS:
    r = branch(beta)
    if r is None:
        print(f"  {beta:.4f}  start at theta_A = {TH0} not obtained", flush=True); continue
    res[beta] = r; print(describe(beta, r) + f"   [{time.time() - t0:.0f}s]", flush=True)
if opts.get("threshold"):
    lo = max([b for b, r in res.items() if r[1]], default=None)
    hi = min([b for b, r in res.items() if not r[1] and (lo is None or b > lo)], default=None)
    if lo is not None and hi is not None:
        while hi - lo > 1e-4:
            mid = 0.5 * (lo + hi); r = branch(mid)
            if r[1]: lo = mid
            else: hi = mid
        r = branch(hi); a = np.array(r[2])
        print(f"  the branch stops passing through between beta = {lo:.5f} and {hi:.5f}; at {hi:.5f} it ends at theta_A = {r[0]:.4f}, "
              f"h = {a[-1, 1]:+.5f}, smallest eigenvalue there {a[-1, 2]:.1e}, min theta {a[-1, 3]:.1e}   [{time.time() - t0:.0f}s]")

