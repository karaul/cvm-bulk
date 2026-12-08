"""Способ 4, вариант В, шаг 1: ведут ли себя коэффициенты eta большого кластера как скейлинговые величины.

Гамильтониан не меняется (только ближайшие соседи, h = 0). Для сошедшегося симметричного решения (m = 0)
полосы 2xn берется разложение ln theta самого кластера 2xn (коэффициенты eta, эффективные взаимодействия
внутри кластера) и из него парные коэффициенты, привязанные к углу кластера:

    A_n(d) = eta[(0,0),(0,d)],  d = 1..n-1   (та же длинная сторона; d = n-1 - от угла до угла),
    C_n(d) = eta[(0,0),(1,d)],  d = 1..n-2   (другая сторона; d = n-1 тождественно нуль).

Из них строятся безразмерные величины на расстояниях, пропорциональных размеру кластера:

    H_end   = A_n(n-1) / A_n((n-1)/2)        (n >= 5, чтобы не брать d = 1, где сидит затравочное K),
    H_cross = C_n(n-2) / C_n((n-2)/2)        (n >= 4),
    H_mix   = A_n(n-1) / C_n(n-2)            (n >= 3; без интерполяции по d).

Для сравнения в тех же точках считаются величины варианта А по корреляторам xi:
Q_mid = G(n/2)/G(n/4), Q_end = G(n-1)/G((n-1)/2). Для нецелых d - линейная интерполяция ln по ln d.

Проверяется: 1) не зависит ли величина от n при точном K*; 2) пересекаются ли кривые уровней n и n'
вблизи K*; 3) дает ли отношение наклонов 1/nu = ln(H'_n'/H'_n)/ln(L_n'/L_n) значение 1;
4) степенной закон убывания A_n(n-1), C_n(n-2) с n при K*.

Запуск: python3 run_phenrg_eta_strips.py [N=9] [engine=auto] [k1=0.405] [k2=0.475] [dk=0.0025]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, fwht, exact
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N = int(opts.get("N", 9)); ENGINE = opts.get("engine", "auto")
K1 = float(opts.get("k1", 0.405)); K2 = float(opts.get("k2", 0.475)); DK = float(opts.get("dk", 0.0025))
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4")
t0 = time.time()
ns = list(range(3, N + 1)); Ks = np.round(np.arange(K1, K2 + DK / 2, DK), 6)
models = [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True) for n in ns]
G = {n: [] for n in ns}; A = {n: [] for n in ns}; C = {n: [] for n in ns}
for K in Ks:
    t1 = time.time(); prev = None; xi = None
    for n, model in zip(ns, models):
        x0 = None if prev is None else model.start_from(prev, xi)
        r = solve_ok(model, float(K), xi0=x0, m0=0.0, res_ok=1e-7, verbose=False)
        if r is None:
            raise RuntimeError(f"{model.name}: нет симметричного решения при K = {K}")
        cells = rect(2, n); pos = {c: i for i, c in enumerate(cells)}
        th = model.cluster_theta(cells, r.xi); eta = fwht(np.log(th)) / len(th)
        pair = lambda a, b: float(eta[(1 << pos[a]) | (1 << pos[b])])
        G[n].append(np.array([r.xi[model.type_of([(0, 0), (0, d)])] for d in range(1, n)]))
        A[n].append(np.array([pair((0, 0), (0, d)) for d in range(1, n)]))
        C[n].append(np.array([pair((0, 0), (1, d)) for d in range(1, n - 1)]))
        prev, xi = model, r.xi
    print(f"K = {K:.4f}: levels done, min theta of 2x{N} = {th.min():.1e}, {time.time() - t1:.1f} s", flush=True)


def at(g, d):
    """Значение на (возможно нецелом) расстоянии d: линейная интерполяция ln g по ln d; g[0] отвечает d = 1."""
    lo = int(np.floor(d + 1e-12))
    if abs(d - lo) < 1e-12:
        return g[lo - 1]
    w = (np.log(d) - np.log(lo)) / (np.log(lo + 1) - np.log(lo))
    return np.exp((1 - w) * np.log(g[lo - 1]) + w * np.log(g[lo]))


# имя: (функция уровня n и номера точки по K, масштаб длины L(n), наименьшее n)
QUANT = {
    "Q_mid (xi)":    (lambda n, i: at(G[n][i], n / 2.0) / at(G[n][i], n / 4.0),             lambda n: n / 2.0, 4),
    "Q_end (xi)":    (lambda n, i: at(G[n][i], n - 1.0) / at(G[n][i], (n - 1) / 2.0),       lambda n: n - 1.0, 3),
    "H_end (eta)":   (lambda n, i: at(A[n][i], n - 1.0) / at(A[n][i], (n - 1) / 2.0),       lambda n: n - 1.0, 5),
    "H_cross (eta)": (lambda n, i: at(C[n][i], n - 2.0) / at(C[n][i], (n - 2) / 2.0),       lambda n: n - 2.0, 4),
    "H_mix (eta)":   (lambda n, i: A[n][i][n - 2] / C[n][i][n - 3],                         lambda n: n - 1.0, 3),
}
out = {"K_exact": KS, "quantities": {}}
print(f"\nstrips 2xn, n = 3..{N}; symmetric solution (m = 0); {time.time() - t0:.0f} s")
summary = []
for name, (fq, fl, nmin) in QUANT.items():
    use = [n for n in ns if n >= nmin]
    Q = {n: np.array([fq(n, i) for i in range(len(Ks))]) for n in use}
    if not all(np.all(np.isfinite(Q[n])) for n in use):
        print(f"\n=== {name}: non-positive coefficients on the grid, skipped ==="); continue
    S = {n: CubicSpline(Ks, Q[n]) for n in use}
    print(f"\n=== {name} ===")
    print("   K        " + "  ".join(f"n={n:<2d}     " for n in use))
    for i, K in enumerate(Ks):
        if i % 4 == 0:
            print(f"  {K:.4f}   " + "  ".join(f"{Q[n][i]:.6f}" for n in use))
    qs = np.array([float(S[n](KS)) for n in use]); ds = np.array([float(S[n](KS, 1)) for n in use])
    print("  value at exact K*:   " + "  ".join(f"{v:.6f}" for v in qs) + f"     spread {np.ptp(qs) / abs(qs.mean()):.2%}")
    print("  dQ/dK at exact K*:   " + "  ".join(f"{v:9.4f}" for v in ds))
    for step in (1, 2):
        ll = [(a, a + step) for a in use if a + step in use]
        with np.errstate(all="ignore"):
            print(f"  1/nu from slopes at exact K*, pairs (n, n+{step}): "
                  + "  ".join(f"({a},{b}) {np.log(float(S[b](KS, 1)) / float(S[a](KS, 1))) / np.log(fl(b) / fl(a)):.3f}" for a, b in ll))
    res = []
    for step, title in ((1, "neighbouring levels (n, n+1)"), (2, "levels of the same parity (n, n+2)")):
        print(f"  crossings for {title}:")
        print("     n   n'    K_cross      (K - K*)/K*     1/nu       value at crossing")
        for a in use:
            b = a + step
            if b not in use:
                continue
            f = lambda k: S[a](k) - S[b](k); kk = np.linspace(Ks[0], Ks[-1], 2001); v = f(kk)
            idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
            if len(idx) == 0:
                print(f"    {a:2d}  {b:2d}    no crossing on the grid"); continue
            j = idx[np.argmin(np.abs(kk[idx] - KS))]; kx = brentq(f, kk[j], kk[j + 1]); q = float(S[a](kx))
            with np.errstate(all="ignore"):
                inv_nu = float(np.log(S[b](kx, 1) / S[a](kx, 1)) / np.log(fl(b) / fl(a)))
            res.append({"n": a, "n2": b, "K": kx, "inv_nu": inv_nu, "Q": q, "crossings": int(len(idx))})
            print(f"    {a:2d}  {b:2d}    {kx:.6f}    {(kx - KS) / KS:+.4%}      {inv_nu:.4f}     {q:.5f}" + (f"     ({len(idx)} crossings)" if len(idx) > 1 else ""))
    last = [r for r in res if r["n2"] - r["n"] == 2 and r["n"] >= max(use) - 4]
    if last:
        ks = np.array([r["K"] for r in last]); nu = np.array([r["inv_nu"] for r in last])
        summary.append((name, np.ptp(qs) / abs(qs.mean()), ks.mean(), np.ptp(ks), np.nanmean(nu)))
    out["quantities"][name] = {"n": use, "at_Kexact": qs.tolist(), "slope_at_Kexact": ds.tolist(), "crossings": res}

print("\ndecay with n at the exact K*: local exponent between neighbouring levels")
for label, src, dist, x in (("A_n(n-1), corner to corner, same side ", A, lambda n: n - 1.0, np.array(ns, float) - 1),
                            ("C_n(n-2), corner to next-to-opposite  ", C, lambda n: n - 2.0, np.array(ns, float) - 2),
                            ("G_n(n-1), correlator corner to corner ", G, lambda n: n - 1.0, np.array(ns, float) - 1)):
    v = np.array([float(CubicSpline(Ks, [at(g, dist(n)) for g in src[n]])(KS)) for n in ns])
    k0 = 1 if x[0] < 1.5 else 0                       # при n = 3 расстояние n - 2 = 1 (затравочный сосед): не брать
    print(f"   {label}: " + " ".join(f"{t:8.5f}" for t in v))
    print("   " + " " * len(label) + "  local exponent: " + " ".join(f"{t:.4f}" for t in -np.diff(np.log(v[k0:])) / np.diff(np.log(x[k0:]))))

print("\nsummary (same-parity pairs of the last levels):")
print("   quantity          spread at K*    mean K_cross   (K - K*)/K*   spread of K_cross   mean 1/nu")
for name, sp, km, kp, nu in summary:
    print(f"   {name:15s}   {sp:8.2%}       {km:.5f}      {(km - KS) / KS:+.3%}       {kp:.5f}          {nu:.3f}")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_phenrg_eta_strips.json"), "w") as f:
    json.dump({"K": Ks.tolist(), "n": ns, "G": {str(n): [g.tolist() for g in G[n]] for n in ns},
               "A": {str(n): [g.tolist() for g in A[n]] for n in ns}, "C": {str(n): [g.tolist() for g in C[n]] for n in ns}, **out}, f)
print(f"\ntotal {time.time() - t0:.0f} s")
