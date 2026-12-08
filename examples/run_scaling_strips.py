"""Данные для скейлинга на полосах 2xn.

Для каждого уровня n = 2..N:
  1) критическая точка K_c(n) и наклон обратной восприимчивости g = h/m по K в ней
     (многочлен по пяти точкам вокруг K_c; малая фиксированная намагниченность DELTA);
     амплитуда восприимчивости chi_bar = 1 / (|dg/dK| K_c):  chi ~ chi_bar T_c / (T - T_c);
  2) амплитуда намагниченности B: m^2 ~ B^2 t, t = (K - K_c)/K_c, двумя способами:
     по упорядоченным решениям при малых t и по зависимости g от m в самой K_c;
  3) сошедшиеся решения на сетке K: общие для всех уровней значения (COMMON) и значения
     на одинаковых приведенных расстояниях t от собственной K_c(n) (REL);
     для каждого записываются m, beta f, корреляторы xi общих типов, парные корреляторы
     вдоль полосы и коэффициенты eta разложения ln theta кластера 2x2.

Начальные приближения: упорядоченная ветвь берется по траектории 2x2 -> ... -> 2xN при K = K_START
(solve_along), затем продолжается по K внутри каждого уровня вниз к K_c(n) и вверх от K_START;
точка, где решение не получено с нужной невязкой за MAX_PASSES проходов, пропускается с сообщением
(вверх от K_START шаг не дробится: там решение упирается в округление); парамагнитная ветвь -
холодный старт. Каждая решенная точка печатается, файл с числами переписывается после каждой точки.
Если файл уже есть, законченные уровни из него не пересчитываются (продолжение прерванного счета).

Начальные приближения: холодный старт используется только для кластера 2x2. Первая точка каждой ветви
уровня n берется подводкой от уровня n-1 (перенос решения через эффективные поля, CVM.start_from),
остальные точки - продолжением по K от соседней. Это только начальные приближения: все записанные
величины - сошедшиеся решения своего уровня.
Перенос eta между уровнями здесь только начальное приближение; все записанные величины - сошедшиеся.

Запуск: python3 run_scaling_strips.py [N] [engine] [файл.json]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, critical_point, solve_ok, solve_along, fwht, exact

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ENGINE = sys.argv[2] if len(sys.argv) > 2 else "auto"
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_scaling_strips.json")
CARRY = OUT + ".carry.npz"          # решения последнего законченного уровня: старт для следующего
VERBOSE = True                      # промежуточный вывод долгих операций (см. cvm_bulk.progress)

KS = exact.BETA_C_2D                # точная критическая точка
DELTA = 1e-4                        # фиксированная намагниченность при поиске K_c
DK = 1e-3                           # шаг пяти точек вокруг K_c для наклона
K_START = 0.46                      # отсюда начинается упорядоченная ветвь (при 0.50 полоса 2x10 упирается
                                    # в округление: наименьшая вероятность 3e-17, невязка 1e-7)
COMMON = [0.36, 0.38, 0.40, KS, 0.46, 0.48, 0.50]
REL = [-0.10, -0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05, 0.10]
M_AT_KC = [0.01, 0.02, 0.03, 0.04]  # намагниченности для зависимости g(m) в K_c
MAX_PASSES = 8000                   # предел проходов сопряженных градиентов на одну точку сетки
SQ = Lattice(2, "D4")
PLAQ = rect(2, 2)
# классы подмножеств кластера 2x2 (биты 0..3 = узлы (0,0), (0,1), (1,0), (1,1))
ETA_CLASSES = {"site": [1, 2, 4, 8], "nn": [3, 12, 5, 10], "diag": [9, 6], "triple": [7, 11, 13, 14], "quad": [15]}


def observables(model, r, n):
    """Сошедшиеся величины уровня: xi общих типов, пары вдоль полосы, eta кластера 2x2."""
    xi = r.xi
    typ = lambda cells: float(xi[model.type_of(cells)])
    th = model.cluster_theta(PLAQ, xi)
    eta = fwht(np.log(th)) / 16.0
    out = {"m": abs(r.m), "beta_f": r.beta_f, "residual": r.residual, "min_theta": r.min_theta,
           "xi_nn": typ([(0, 0), (0, 1)]), "xi_diag": typ([(0, 0), (1, 1)]),
           "xi_triple": abs(typ([(0, 0), (0, 1), (1, 0)])), "xi_plaq": typ(PLAQ),
           "pair_along": [typ([(0, 0), (0, d)]) for d in range(1, n)],
           "eta_2x2": {k: float(np.mean(eta[v])) for k, v in ETA_CLASSES.items()},
           "eta_2x2_spread": float(max(np.ptp(eta[v]) for k, v in ETA_CLASSES.items() if k not in ("site", "triple")))}
    sgn = 1.0 if r.m >= 0 else -1.0             # нечетные коэффициенты приводятся к m > 0
    for k in ("site", "triple"):
        out["eta_2x2"][k] *= sgn
    return out


WORK = {"passes": 0, "solves": 0}          # счетчик работы: проходы сопряженных градиентов и число решений


def count(r):
    if r is not None:
        WORK["passes"] += r.n_cg; WORK["solves"] += 1
    return r


def g_at(model, k, m, xi0):
    """g = h/m при фиксированной намагниченности m в точке k; возвращает (g, решение)."""
    r = count(solve_ok(model, float(k), m_fixed=m, xi0=xi0, max_passes=MAX_PASSES, verbose=False))
    if r is None:
        raise RuntimeError(f"{model.name}: нет решения при K = {k}, m = {m}")
    return r.h / m, r


def critical(model, prev):
    """K_c и наклон dg/dK в ней. Начальные приближения - только подводкой, без холодных стартов
    (кроме самого малого кластера 2x2):
      - первая точка уровня: решение предыдущего уровня в его K_c при той же намагниченности DELTA,
        перенесенное на этот уровень (CVM.start_from); K_c уровня лежит выше K_c предыдущего;
      - дальше по K - продолжение от соседней точки: интервал, два шага секущих, пять точек для многочлена;
      - решения в K_c с большей намагниченностью - от решения в K_c, нечетные корреляторы умножены
        на отношение намагниченностей."""
    say = lambda text: print(f"  {model.name}: {text}", flush=True) if len(model.basics[0]) >= 16 else None
    if prev is None:
        st = {}
        k0, info = critical_point(model, 0.38, step=0.01, tol=1e-6, delta=DELTA, verbose=VERBOSE, stats=st)
        if k0 is None:
            raise RuntimeError(f"{model.name}: критическая точка не найдена: {info}")
        xi = st["xi_lo"]; WORK["passes"] += st.get("passes", 0); WORK["solves"] += st.get("points", 0)
    else:
        lo = prev["Kc"]; step = prev.get("gap") or 0.01
        g_lo, r = g_at(model, lo, DELTA, model.start_from(prev["model"], prev["xi_c"]))
        say(f"start from the previous level at K = {lo:.9f}: h/m = {g_lo:+.3e}, admixture {model.start_mix:.1e}, CG {r.n_cg}")
        if g_lo <= 0:
            raise RuntimeError(f"{model.name}: в K_c предыдущего уровня поле уже отрицательно")
        xi = r.xi; hi = lo + step; g_hi, r = g_at(model, hi, DELTA, xi)
        while g_hi > 0:
            lo, g_lo, xi = hi, g_hi, r.xi; hi += step; g_hi, r = g_at(model, hi, DELTA, xi)
        say(f"bracket [{lo:.9f}, {hi:.9f}]: h/m = {g_lo:+.3e}, {g_hi:+.3e}")
        for _ in range(2):                                   # секущие с сохранением интервала
            k0 = lo + (hi - lo) * g_lo / (g_lo - g_hi); g0, r = g_at(model, k0, DELTA, xi)
            say(f"secant: K = {k0:.9f}, h/m = {g0:+.3e}, CG {r.n_cg}")
            if g0 > 0:
                lo, g_lo, xi = k0, g0, r.xi
            else:
                hi, g_hi = k0, g0
        k0 = lo + (hi - lo) * g_lo / (g_lo - g_hi)
    ks = k0 + DK * np.arange(-2, 3); g = []; x = xi
    for k in ks:
        gk, r = g_at(model, k, DELTA, x); g.append(gk); x = r.xi
    g = np.array(g); out = []
    for deg in (2, 3):
        p = np.polyfit(ks - k0, g, deg)
        roots = np.roots(p); x = float(roots[np.argmin(np.abs(roots))].real)
        out.append((k0 + x, float(np.polyval(np.polyder(p), x))))
    (k2, s2), (kc, slope) = out
    _, rc = g_at(model, kc, DELTA, xi)                       # решение в самой K_c: начало для следующего уровня
    # зависимость g от m в K_c: g = b m^2 + c m^4 (g(K_c, 0) = 0); из нее B^2 = |dg/dK| K_c / b
    odd = model.size % 2 == 1; x = rc.xi.copy(); m_prev = DELTA; gm = []
    for m in M_AT_KC:
        x = x.copy(); x[odd] *= m / m_prev
        gk, r = g_at(model, kc, m, x); gm.append(gk); x = r.xi; m_prev = m
    mm = np.array(M_AT_KC)
    b, c = np.linalg.lstsq(np.column_stack([mm ** 2, mm ** 4]), np.array(gm), rcond=None)[0]
    say(f"K_c = {kc:.9f}, dg/dK = {slope:.6f}")
    return {"Kc": kc, "slope": slope, "Kc_quadratic": k2, "slope_quadratic": s2,
            "chi_bar": 1.0 / (abs(slope) * kc), "b": float(b), "B2_from_g": abs(slope) * kc / float(b)}, rc.xi


def point(model, k, xi0, **kw):
    """Одно решение с ограничением работы (MAX_PASSES проходов); None, если не получено."""
    return count(solve_ok(model, float(k), xi0=xi0, res_ok=1e-7, max_passes=MAX_PASSES, verbose=False, **kw))


def walk(model, xi, k_from, k_to, halvings):
    """Продолжение упорядоченного решения по K от k_from к k_to; шаг дробится не более halvings раз.
    None, если ветвь потеряна или решение не получено."""
    if abs(k_to - k_from) < 1e-14:
        return point(model, k_to, xi)
    k = k_from; step = k_to - k_from; r = None
    while abs(k_to - k) > 1e-14:
        step = np.sign(step) * min(abs(step), abs(k_to - k))
        r = point(model, k + step, xi)
        if r is None or abs(r.m) < 1e-3:
            if halvings == 0:
                return None
            halvings -= 1; step *= 0.5
            continue
        k += step; xi = r.xi
    return r


def save(data):
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, OUT)


t_all = time.time()
print(f"strips 2xn, n = 2..{N}; exact K* = {KS:.9f}; engine {ENGINE}", flush=True)
models = [CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=VERBOSE) for n in range(2, N + 1)]
levels = solve_along(SQ, K_START, basics=[rect(2, N)], models=models, verbose=VERBOSE)
bad = [f"2x{n}" for (_, r), n in zip(levels, range(2, N + 1)) if r is None]
if bad or len(levels) < N - 1:
    raise SystemExit(f"траектория не сошлась при K = {K_START} на уровне {bad[0] if bad else '?'}: уменьшите K_START")
data = {"K_exact": KS, "delta": DELTA, "dK": DK, "K_start": K_START, "levels": []}
old = {}
if os.path.exists(OUT):
    try:
        saved = json.load(open(OUT))
        if all(abs(saved.get(k, -1) - v) < 1e-15 for k, v in (("delta", DELTA), ("dK", DK), ("K_start", K_START))):
            old = {l["n"]: l for l in saved["levels"] if l.get("done", True)}    # в файлах прежней версии записаны только законченные уровни
    except Exception as e:
        print(f"existing {OUT} is not used: {e}", flush=True)

prev = None                      # предыдущий уровень: модель, решение в его K_c, парамагнитное решение при наименьшем K
for (model, r_start), n in zip(levels, range(2, N + 1)):
    t0 = time.time(); WORK["passes"] = WORK["solves"] = 0
    carry = None
    if n in old and n + 1 not in old and os.path.exists(CARRY):
        z = np.load(CARRY)
        if int(z["n"]) == n and z["xi_c"].size == model.ntypes:
            carry = {"model": model, "Kc": old[n]["Kc"], "gap": float(z["gap"]), "xi_c": z["xi_c"], "xi_para": z["xi_para"]}
    if n in old and (n + 1 in old or carry is not None):
        lev = old[n]; data["levels"].append(lev); save(data); prev = carry
        print(f"2x{n}: taken from {OUT} (K_c = {lev['Kc']:.9f}, points {len(lev['points'])})", flush=True)
        continue
    c, xi_c = critical(model, prev); kc = c["Kc"]
    print(f"2x{n}: K_c = {kc:.9f}, dg/dK = {c['slope']:.6f}, {time.time() - t0:.0f} s, "
          f"solves {WORK['solves']}, CG passes {WORK['passes']}", flush=True)
    lev = {"n": n, "unknowns": int(model.n_unknowns), **c, "dev": KS - kc, "points": [], "done": False}
    data["levels"].append(lev); save(data)
    grid = sorted(set(COMMON) | {kc * (1 + t) for t in REL})

    def add(k, r, branch, t1):
        lev["points"].append({"K": k, "t": k / kc - 1, "branch": branch, **observables(model, r, n)})
        lev["points"].sort(key=lambda p: p["K"]); save(data)
        if n >= 8:
            print(f"  2x{n}: {branch:7s} K = {k:.8f}, t = {k / kc - 1:+.4f}, m = {abs(r.m):.8f}, CG {r.n_cg}, "
                  f"max|R| {r.residual:.0e}, {time.time() - t1:.0f} s (level {time.time() - t0:.0f} s)", flush=True)

    def ordered(part, halvings):
        xi = r_start.xi; k_prev = K_START
        for k in part:
            t1 = time.time(); r = walk(model, xi, k_prev, k, halvings)
            if r is None:
                print(f"  2x{n}: ordered branch: no solution at K = {k:.6f} ({time.time() - t1:.0f} s), "
                      "the rest of this direction is skipped", flush=True); break
            add(k, r, "ordered", t1); xi, k_prev = r.xi, k

    # упорядоченная ветвь от K_START вниз к K_c(n)
    ordered(sorted([k for k in grid if kc < k <= K_START], reverse=True), 6)
    # парамагнитная ветвь: первая точка (наименьшее K, общее для всех уровней) - подводкой от предыдущего
    # уровня (для 2x2 - холодный старт), затем вверх к K_c(n) продолжением
    xi = None if prev is None else model.start_from(prev["model"], prev["xi_para"]); xi_para = None
    for k in sorted(k for k in grid if k < kc):
        t1 = time.time(); r = point(model, k, xi, m0=0.0)
        if r is not None and xi_para is None:
            xi_para = r.xi
        if r is None:
            print(f"  2x{n}: no paramagnetic solution at K = {k:.6f}", flush=True); break
        add(k, r, "para", t1); xi = r.xi
    # упорядоченная ветвь вверх от K_START: в последнюю очередь и без дробления шага
    ordered(sorted(k for k in grid if k > K_START), 0)
    # амплитуда намагниченности по упорядоченным точкам: m^2/t -> B^2 при t -> 0 (парабола по трем малым t)
    small = sorted((p for p in lev["points"] if p["branch"] == "ordered" and any(abs(p["t"] - t) < 1e-9 for t in REL)),
                   key=lambda p: p["t"])[:3]
    if len(small) == 3:
        tt = np.array([p["t"] for p in small]); y = np.array([p["m"] ** 2 for p in small]) / tt
        lev["B2_from_m"] = float(np.polyval(np.polyfit(tt, y, 2), 0.0))
    gap = kc - prev["Kc"] if prev else None
    lev["passes"] = WORK["passes"]; lev["solves"] = WORK["solves"]; lev["seconds"] = time.time() - t0
    prev = {"model": model, "Kc": kc, "gap": gap, "xi_c": xi_c, "xi_para": xi_para}
    # решения, с которых стартует следующий уровень, хранятся отдельным файлом (для продолжения прерванного счета)
    np.savez(CARRY, n=n, gap=gap if gap is not None else 0.01, xi_c=xi_c, xi_para=xi_para)
    lev["done"] = True; save(data)
    print(f"2x{n}: unknowns {model.n_unknowns}, K_c = {kc:.9f} (quadratic fit {c['Kc_quadratic']:.9f}), "
          f"dg/dK = {c['slope']:.6f}, points {len(lev['points'])}, {time.time() - t0:.1f} s, "
          f"solves {WORK['solves']}, CG passes {WORK['passes']}", flush=True)

L = data["levels"]

print("\n1. Critical points and amplitudes (chi ~ chi_bar T_c/(T - T_c);  m^2 ~ B^2 (K - K_c)/K_c)")
print("  n   K_c           K* - K_c      dg/dK       chi_bar     B^2 (ordered)  B^2 (g(m) at K_c)")
for l in L:
    print(f" {l['n']:2d}   {l['Kc']:.9f}   {l['dev']:.3e}   {l['slope']:9.5f}   {l['chi_bar']:.6f}    "
          f"{l.get('B2_from_m', float('nan')):.6f}       {l['B2_from_g']:.6f}")

print("\n2. Coherent anomaly, local exponents between neighbouring levels (2D exact: gamma = 1.75, beta = 0.125, 1/nu = 1)")
print("  beta = 1/2 + slope of ln B against ln(K* - K_c), by the two estimates of B")
print("  n -> n+1   1/nu from K_c    psi      gamma = 1 + psi    beta (ordered)   beta (g(m) at K_c)")
for a, b in zip(L[:-1], L[1:]):
    ld = np.log(b["dev"] / a["dev"])
    x = -ld / np.log(b["n"] / a["n"])
    psi = -np.log(b["chi_bar"] / a["chi_bar"]) / ld
    bet = [0.5 + 0.5 * np.log(b[k] / a[k]) / ld if k in a and k in b else float("nan") for k in ("B2_from_m", "B2_from_g")]
    print(f"  {a['n']:2d} -> {b['n']:2d}    {x:.4f}          {psi:.4f}    {1 + psi:.4f}            {bet[0]:.4f}           {bet[1]:.4f}")

def at(l, k):
    return next((p for p in l["points"] if abs(p["K"] - k) < 1e-12), None)

print("\n3. Differences between neighbouring levels at the common K (ratio of successive differences)")
for k in COMMON:
    ps = [at(l, k) for l in L]
    if any(p is None for p in ps):
        continue
    for name in ("m", "beta_f", "xi_nn"):
        v = np.array([p[name] for p in ps]); d = v[:-1] - v[1:]
        if np.abs(d).max() < 1e-13:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            q = d[:-1] / d[1:]
        print(f"  K = {k:.6f} {ps[0]['branch']:>7s}..{ps[-1]['branch']:<7s} {name:6s} diffs: " + " ".join(f"{x:+.2e}" for x in d)
              + "\n" + " " * 44 + "ratios: " + " ".join(f"{x:.3f}" for x in q))

print("\n4. Converged eta of the 2x2 cluster (expansion of ln theta) by level")
for k in COMMON:
    print(f"  K = {k:.6f}")
    print("     n  branch    m           eta_site     eta_nn       eta_diag     eta_triple   eta_quad")
    for l in L:
        p = at(l, k)
        if p is None:
            continue
        e = p["eta_2x2"]
        print(f"    {l['n']:2d}  {p['branch']:7s}  {p['m']:.8f}  {e['site']:+.8f}  {e['nn']:+.8f}  {e['diag']:+.8f}  {e['triple']:+.8f}  {e['quad']:+.8f}")

print("\n5. The same at equal reduced distance t = (K - K_c(n))/K_c(n)")
for t in REL:
    print(f"  t = {t:+.3f}")
    print("     n  K           m           xi_nn        eta_site     eta_nn       eta_diag     eta_triple   eta_quad")
    for l in L:
        p = next((p for p in l["points"] if abs(p["t"] - t) < 1e-9), None)
        if p is None:
            continue
        e = p["eta_2x2"]
        print(f"    {l['n']:2d}  {p['K']:.8f}  {p['m']:.8f}  {p['xi_nn']:.8f}  {e['site']:+.8f}  {e['nn']:+.8f}  {e['diag']:+.8f}  {e['triple']:+.8f}  {e['quad']:+.8f}")
# Размерный скейлинг в точной критической точке K*: величина ~ n^(-x)
G = 0.915965594177219                                  # постоянная Каталана
EX = {"m": 0.0, "xi_nn": 1 / np.sqrt(2), "beta_f": -(np.log(2) / 2 + 2 * G / np.pi)}
EXPECT = {"m": "beta/nu = 0.125", "xi_nn": "d - 1/nu = 1 (with a logarithm)", "beta_f": "d = 2"}
ps = [at(l, KS) for l in L]
if all(p is not None for p in ps):
    print("\n6. Finite-size scaling at the exact K*: deviation from the exact value ~ n^(-x), local x between neighbouring levels")
    nn = np.array([l["n"] for l in L], float)
    for name in ("m", "xi_nn", "beta_f"):
        v = np.array([p[name] for p in ps]) - EX[name]
        x = -np.diff(np.log(np.abs(v))) / np.diff(np.log(nn))
        print(f"  {name:6s} deviation: " + " ".join(f"{q:.3e}" for q in v))
        print(f"         local x:   " + " ".join(f"{q:.4f}" for q in x) + f"    expected {EXPECT[name]}")
print(f"\nsaved {OUT}; total {time.time() - t_all:.0f} s")
