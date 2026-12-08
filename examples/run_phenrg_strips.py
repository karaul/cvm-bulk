"""Способ 4, вариант А: сопоставление соседних уровней (феноменологическая ренормализация) на полосах 2xn.

Из парных корреляторов вдоль полосы G_n(d) = <s(0,0) s(0,d)>, d = 1..n-1, для сошедшегося симметричного
решения (m = 0, h = 0) строится безразмерная величина

    Q_n(K) = G_n(a n) / G_n(a n / 2),

то есть отношение корреляторов на расстояниях, пропорциональных размеру кластера. Считаются два варианта:
"mid" (a = 1/2: расстояния n/2 и n/4, середина кластера) и "end" (расстояния n - 1 и (n - 1)/2, от края
до края). Для нецелых расстояний ln G интерполируется линейно по ln d между соседними целыми.
Если G_n(d) = d^(-eta) f(d/n), то в критической точке Q не зависит от n: Q* = 2^(-eta) f(a)/f(a/2).
Само значение Q* показателя eta не дает (в него входит функция f); eta берется из убывания G_n(a n) с n.

  1) пересечение Q_n(K) = Q_n'(K) дает оценку K* без знания точного ответа;
  2) 1/nu = ln[(dQ_n'/dK) / (dQ_n/dK)] / ln(n'/n) в точке пересечения;
  3) eta: убывание G_n(n/2) и G_n(n - 1) с n при K* (и, для справки, -log2 Q в точке пересечения).

Точные значения 2D: K* = 0.440687, nu = 1, eta = 1/4. Симметричное решение при K > K_c(n) неустойчиво
по нечетным корреляторам, но существует; решатель пакета остается на нем (при m = 0 нечетные корреляторы
тождественно равны нулю). Начальное приближение уровня n - перенос решения уровня n - 1 при том же K.

Запуск: python3 run_phenrg_strips.py [N=9] [engine=auto] [k1=0.405] [k2=0.475] [dk=0.0025]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, solve_ok, exact

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N = int(opts.get("N", 9)); ENGINE = opts.get("engine", "auto")
K1 = float(opts.get("k1", 0.405)); K2 = float(opts.get("k2", 0.475)); DK = float(opts.get("dk", 0.0025))
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4")
t0 = time.time()
models = [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True) for n in range(3, N + 1)]   # при n = 2 одно расстояние
ns = list(range(3, N + 1)); Ks = np.round(np.arange(K1, K2 + DK / 2, DK), 6)
G = {n: [] for n in ns}                                  # G[n][iK] = массив корреляторов d = 1..n-1
for K in Ks:
    t1 = time.time(); prev = None; xi = None
    for n, model in zip(ns, models):
        x0 = None if prev is None else model.start_from(prev, xi)
        r = solve_ok(model, float(K), xi0=x0, m0=0.0, res_ok=1e-7, verbose=False)
        if r is None:
            raise RuntimeError(f"{model.name}: нет симметричного решения при K = {K}")
        G[n].append(np.array([r.xi[model.type_of([(0, 0), (0, d)])] for d in range(1, n)]))
        prev, xi = model, r.xi
    print(f"K = {K:.4f}: levels done, {time.time() - t1:.1f} s", flush=True)


def g_at(g, d):
    """Коррелятор на (возможно нецелом) расстоянии d: линейная интерполяция ln G по ln d."""
    lo = int(np.floor(d + 1e-12))
    if abs(d - lo) < 1e-12:
        return g[lo - 1]
    w = (np.log(d) - np.log(lo)) / (np.log(lo + 1) - np.log(lo))
    return np.exp((1 - w) * np.log(g[lo - 1]) + w * np.log(g[lo]))


from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
VARIANTS = {"mid": (lambda n: n / 2.0, lambda n: n / 4.0, 4), "end": (lambda n: n - 1.0, lambda n: (n - 1) / 2.0, 3)}
out = {"K_exact": KS, "variants": {}}
print(f"\nstrips 2xn, n = 3..{N}; symmetric solution (m = 0); {time.time() - t0:.0f} s")
for name, (fa, fb, nmin) in VARIANTS.items():
    use = [n for n in ns if n >= nmin]
    Q = {n: np.array([g_at(g, fa(n)) / g_at(g, fb(n)) for g in G[n]]) for n in use}; S = {n: CubicSpline(Ks, Q[n]) for n in use}
    print(f"\n=== variant '{name}': Q_n = G({'n/2' if name == 'mid' else 'n-1'}) / G({'n/4' if name == 'mid' else '(n-1)/2'}) ===")
    print("   K        " + "  ".join(f"n={n:<2d}     " for n in use))
    for i, K in enumerate(Ks):
        if i % 2 == 0:
            print(f"  {K:.4f}   " + "  ".join(f"{Q[n][i]:.6f}" for n in use))
    print("  Q at the exact K*:   " + "  ".join(f"{float(S[n](KS)):.6f}" for n in use))
    res = []
    for step, title in ((1, "neighbouring levels (n, n+1)"), (2, "levels of the same parity (n, n+2)")):
        print(f"  crossings for {title}:")
        print("     n   n'    K_cross      (K - K*)/K*     1/nu       Q at crossing   -log2 Q")
        for a in use:
            b = a + step
            if b not in use:
                continue
            f = lambda k: S[a](k) - S[b](k); kk = np.linspace(Ks[0], Ks[-1], 2001); v = f(kk)
            idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
            if len(idx) == 0:
                print(f"    {a:2d}  {b:2d}    no crossing on the grid"); continue
            kx = brentq(f, kk[idx[0]], kk[idx[0] + 1]); q = float(S[a](kx))
            inv_nu = float(np.log(S[b](kx, 1) / S[a](kx, 1)) / np.log(fa(b) / fa(a)))
            res.append({"n": a, "n2": b, "K": kx, "inv_nu": inv_nu, "Q": q})
            print(f"    {a:2d}  {b:2d}    {kx:.6f}    {(kx - KS) / KS:+.4%}      {inv_nu:.4f}     {q:.5f}         {-np.log2(q):.4f}")
    ks = np.array([r["K"] for r in res if r["n2"] - r["n"] == 2 and r["n"] >= max(use) - 4])
    if len(ks):
        print(f"  mean crossing of the last same-parity pairs: K = {ks.mean():.5f} ({(ks.mean() - KS) / KS:+.3%}), spread {np.ptp(ks):.5f}")
    out["variants"][name] = res

print("\ndecay of correlators with n at the exact K*: G ~ n^(-eta), local eta between neighbouring levels (exact 0.25)")
L = np.array(ns, float)
for label, dist, x in (("G_n(n/2)", lambda n: n / 2.0, L), ("G_n(n-1)", lambda n: n - 1.0, L - 1), ("G_n(1)  ", lambda n: 1.0, None)):
    gl = np.array([float(CubicSpline(Ks, [g_at(g, dist(n)) for g in G[n]])(KS)) for n in ns])
    print(f"   {label}: " + " ".join(f"{v:8.5f}" for v in gl)
          + ("    local eta: " + " ".join(f"{v:.4f}" for v in -np.diff(np.log(gl)) / np.diff(np.log(x))) if x is not None else "    (exact limit 0.70711)"))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_phenrg_strips.json"), "w") as f:
    json.dump({"K": Ks.tolist(), "n": ns, "G": {str(n): [g.tolist() for g in G[n]] for n in ns}, **out}, f)
print(f"\ntotal {time.time() - t0:.0f} s")
