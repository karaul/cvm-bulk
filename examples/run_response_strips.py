"""Матрица откликов на полосах 2xn: несет ли особенность одна мода.

Гамильтониан прежний (ближайшие соседи, h = 0). Для сошедшегося симметричного решения уровня n якобиан
уравнений КВМ J = d^2 Phi / d xi d xi (Phi - сумма a theta ln theta плюс затравочные поля) симметричен и
при m = 0 распадается на два блока: четные типы (пары, четверки, ...) и нечетные (узел, тройки, ...).
Обратная матрица X = J^-1 есть матрица откликов: d xi_s = - sum_s' X_ss' d(bare_s'). В частности
d xi_s / dK = 2 X_s,nn (в затравочном поле пары соседей стоит -2K) и d xi_s / dh = K X_s,site.

Проверяется рассуждение: X = гладкое + l_n a_s a_s' (одна растущая мода в каждом секторе).
  Четный сектор, K = K* и K = K_c(n): X_nn,nn растет как (2/pi) ln(1/delta_n), delta_n = K* - K_c(n);
      приращения блока X между соседними уровнями должны иметь ранг 1; a_s - доля энергии в типе s
      (a_nn = 1, для диагональной пары точное значение sqrt 2).
  Нечетный сектор, K = K_c(n) - delta_n: X_site,site растет как delta_n^(-7/4), блок должен иметь ранг 1.
Блок малых типов: типы подкластеров 2x2 (пара соседей, диагональ, четверка; узел, тройка) и 2x3.
Для всего сектора считаются старшие собственные значения X и косинус между старшим собственным вектором
и вектором отклика всех корреляторов сектора на температуру (в нечетном секторе на поле).

Два способа счета:
  full - блок якобиана собирается по столбцам (jvp), разложение Холецкого на месте, столбцы X для малых
         типов, старшие собственные значения X методом Ланцоша; память 8 m^2 байт (2x8: 0.3 ГБ, 2x9: 4.6 ГБ);
  cg   - только столбцы X для малых типов, без сборки матрицы (сопряженные градиенты ядра); берется для
         уровней n > full и при нехватке памяти.
Проверки внутри: симметрия J, связь секторов, отклик на температуру против разностной производной,
отклик на поле против решения в малом поле, столбец Холецкого против сопряженных градиентов, величина
прямого шага Ньютона из найденного состояния (состояние ищется методом Ньютона-Крылова).

Результаты сохраняются после каждого блока; при повторном запуске готовые блоки берутся из файла.
Запуск: python3 run_response_strips.py [N=8] [full=N] [engine=auto] [out=file.json] [nev=6] [blocks=0,1,2]
"""
import gc, json, os, resource, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.lapack import dpotrf, dpotrs
from scipy.sparse.linalg import LinearOperator, eigsh
from cvm_bulk import CVM, Lattice, rect, solve_ok, exact

VERSION = 1
opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N = int(opts.get("N", 8)); NFULL = int(opts.get("full", N)); ENGINE = opts.get("engine", "auto"); NEV = int(opts.get("nev", 6))
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = opts.get("out", os.path.join(HERE, "out_response_strips.json"))
KS = exact.BETA_C_2D; SQ = Lattice(2, "D4"); DK_FD = 1e-4; H_FD = 1e-6; DENSE = 600; CG_TOL = 1e-10; CG_MAX = 30000
KC = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764,
      8: 0.432782523, 9: 0.433621764, 10: 0.434297776}                       # run_scaling_strips.py
BLOCKS = [("even", "K*", lambda n: KS), ("even", "K_c(n)", lambda n: KC[n]), ("odd", "K_c(n)-delta_n", lambda n: 2 * KC[n] - KS)]
USE = [int(x) for x in opts["blocks"].split(",")] if "blocks" in opts else list(range(len(BLOCKS)))
T0 = time.time(); RATE = []


def say(s):
    print(f"[{time.time() - T0:7.1f} s] {s}", flush=True)


def avail_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


models = {}


def model_of(n):
    if n not in models:
        models[n] = CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True)
        if len(models) == 1:
            say(f"kernel: {models[n].kernel.name}")
    return models[n]


def chain(K, n):
    """Симметричное решение уровня n при данном K: подводка от 2x2 с ростом кластера."""
    prev = None; xi = None
    for k in range(2, n + 1):
        m = model_of(k); x0 = None if prev is None else m.start_from(prev, xi)
        r = solve_ok(m, float(K), xi0=x0, m0=0.0, res_ok=1e-7, verbose=False)
        if r is None:
            raise RuntimeError(f"{m.name}: нет симметричного решения при K = {K}")
        prev, xi = m, r.xi
    return r


def small_types(model, cells, parity):
    """Типы непустых подкластеров cells данной четности в порядке первого появления: [(номер типа, метка)]."""
    out = []; seen = set()
    for s in range(1, 1 << len(cells)):
        sub = [cells[k] for k in range(len(cells)) if s >> k & 1]
        if len(sub) % 2 != parity:
            continue
        t = model.type_of(sub)
        if t is not None and t not in seen:
            seen.add(t); out.append((int(t), "-".join(f"{i}{j}" for i, j in sub)))
    return out


def assemble(model, theta, idx, tag):
    """Блок якобиана по столбцам; порядок хранения по столбцам, чтобы разложение шло на месте."""
    m = len(idx); nt = model.ntypes; J = np.empty((m, m), order="F"); e = np.zeros(nt); leak = 0.0
    inside = np.zeros(nt, bool); inside[idx] = True; inside[0] = True; t0 = time.time(); last = t0
    for k, j in enumerate(idx):
        e[j] = 1.0; col = model.kernel.jvp(theta, e); e[j] = 0.0
        J[:, k] = col[idx]
        if k % 64 == 0:
            leak = max(leak, float(np.abs(col[~inside]).max(initial=0.0)))
        if time.time() - last > 30:
            last = time.time(); el = last - t0
            say(f"    {tag}: column {k + 1}/{m}, {el:.0f} s, about {el / (k + 1) * (m - k - 1):.0f} s left")
    return J, leak


def block(n, model, sector, label, K):
    """Один блок: симметричное решение при K, матрица откликов малых типов, старшие собственные значения."""
    t0 = time.time(); r = chain(K, n); beta = float(K)
    theta = model.kernel.forward(r.xi, model.bare(beta, 0.0))[0]
    par = 0 if sector == "even" else 1; nt = model.ntypes
    idx = np.where((model.size % 2 == par) & (np.arange(nt) > 0))[0]; m = len(idx); pos = np.full(nt, -1); pos[idx] = np.arange(m)
    s2 = small_types(model, rect(2, 2), par); s3 = small_types(model, rect(2, 3), par) if n >= 3 else list(s2)
    types = [t for t, _ in s3]; labels = [l for _, l in s3]; i2 = [types.index(t) for t, _ in s2]
    res = dict(n=n, sector=sector, label=label, K=beta, m=m, residual=r.residual, min_theta=r.min_theta, labels=labels, s2=i2)
    need = m * m * 8 / 2**30; mode = "full" if n <= NFULL and need < 0.8 * avail_gb() else "cg"
    if n <= NFULL and mode == "cg":
        say(f"  2x{n} {sector} at {label}: block needs {need:.1f} GB, available {avail_gb():.1f} GB - conjugate gradients instead")
    res["mode"] = mode
    say(f"  2x{n} {sector} at {label}: K = {beta:.9f}, solution {time.time() - t0:.1f} s (max|R| {r.residual:.0e}, min theta {r.min_theta:.1e}), "
        f"block {m} x {m} ({need:.2f} GB), mode {mode}")

    def cg_column(t):
        R = np.zeros(nt); R[t] = -1.0; t1 = time.time()
        d, it = model.kernel.cg(theta, R, False, CG_TOL, CG_MAX)
        return d, it, time.time() - t1

    if mode == "full":
        t1 = time.time(); J, leak = assemble(model, theta, idx, f"2x{n} {sector} at {label}"); ta = time.time() - t1
        rng = np.random.default_rng(0); ii = rng.integers(0, m, 400); jj = rng.integers(0, m, 400)
        sym = float(np.abs(J[ii, jj] - J[jj, ii]).max() / np.abs(J[ii, jj]).max())
        res.update(leak=leak, asym=sym, t_assemble=ta)
        w_small = None
        if m <= DENSE:                                    # малый блок: полный спектр напрямую
            w_small, v_small = eigh(J)
        if m > 5000:
            say(f"    assembled in {ta:.0f} s; Cholesky of {m} x {m} started" + (f", about {RATE[0] * m**3:.0f} s" if RATE else ""))
        t1 = time.time(); c, info = dpotrf(J, lower=1, clean=0, overwrite_a=1); tc = time.time() - t1
        if m > 2000:
            RATE[:] = [tc / m**3]
        res.update(t_cholesky=tc, in_place=bool(np.shares_memory(c, J)), positive_definite=bool(info == 0))
        if info != 0:
            say(f"    block is not positive definite (info = {info}); responses are not computed")
            if w_small is not None:
                res["mu"] = (1 / w_small[:NEV]).tolist()
            del J, c; gc.collect(); res["seconds"] = time.time() - t0
            return res
        B = np.zeros((m, len(types)), order="F"); B[pos[types], np.arange(len(types))] = 1.0
        cols, info = dpotrs(c, B, lower=1); X = cols[pos[types], :]
        if sector == "even":                              # прямой шаг Ньютона из найденного состояния: насколько оно сошлось
            G = model.kernel.forward(r.xi, model.bare(beta, 0.0))[1]
            res["newton_correction"] = float(np.abs(dpotrs(c, -G[idx], lower=1)[0]).max())
        t1 = time.time()
        if w_small is not None:
            mu = 1 / w_small[:NEV]; vec = v_small[:, :NEV]
        else:
            if m > 5000:
                say(f"    Cholesky {tc:.0f} s; Lanczos for the {min(NEV, m - 2)} largest eigenvalues of X started")
            op = LinearOperator((m, m), matvec=lambda v: dpotrs(c, v, lower=1)[0], dtype=float)
            mu, vec = eigsh(op, k=min(NEV, m - 2), which="LA", tol=1e-9); o = np.argsort(-mu); mu = mu[o]; vec = vec[:, o]
        te = time.time() - t1
        ref = cols[:, 0].copy(); v1 = vec[:, 0]; xr = dpotrs(c, ref, lower=1)[0]
        res.update(mu=[float(x) for x in mu], cos=float(abs(v1 @ ref) / np.linalg.norm(v1) / np.linalg.norm(ref)),
                   mean_size=float((v1**2) @ model.size[idx]), weight_small=float((v1[pos[types]]**2).sum()),
                   rayleigh=float((ref @ xr) / (ref @ ref)), t_eigen=te)
        d, it, tg = cg_column(types[0])                   # сверка: тот же столбец сопряженными градиентами
        res.update(cg_check=float(np.abs(d[types] - X[:, 0]).max() / np.abs(X[:, 0]).max()), cg_iterations=int(it), t_cg=tg)
        say(f"    assembled {ta:.0f} s (asymmetry {sym:.0e}, link to the other sector {leak:.0e}), Cholesky {tc:.0f} s "
            f"(in place: {res['in_place']}), eigenvalues {te:.0f} s, conjugate gradients agree to {res['cg_check']:.0e} "
            f"({it} passes, {tg:.0f} s); peak memory {peak_gb():.1f} GB"
            + (f"; direct Newton step from this state changes xi by at most {res['newton_correction']:.0e}" if "newton_correction" in res else ""))
        del J, c, cols, B; gc.collect()
    else:
        d, it, tg = cg_column(types[0]); use = types if tg * len(types) < 900 else [types[k] for k in i2]
        if len(use) < len(types):
            say(f"    one column takes {tg:.0f} s: only the types of 2x2 are computed")
            labels = [labels[k] for k in i2]; types = use; i2 = list(range(len(use))); res.update(labels=labels, s2=i2)
        X = np.empty((len(types), len(types))); its = []
        for k, t in enumerate(types):
            if k > 0:
                d, it, tg = cg_column(t)
                if tg > 5:
                    say(f"    column {k + 1}/{len(types)}: {it} passes, {tg:.0f} s")
            X[:, k] = d[types]; its.append(int(it))
        res.update(cg_iterations=max(its), asym_X=float(np.abs(X - X.T).max() / np.abs(X).max()))
        say(f"    {len(types)} columns by conjugate gradients, up to {max(its)} passes, asymmetry of the block {res['asym_X']:.0e}")
        X = 0.5 * (X + X.T)
    res["X"] = X.tolist()
    # проверка нормировки независимым счетом
    if sector == "even":
        rp = solve_ok(model, beta + DK_FD, xi0=r.xi, m0=0.0, res_ok=1e-7, verbose=False)
        rm = solve_ok(model, beta - DK_FD, xi0=r.xi, m0=0.0, res_ok=1e-7, verbose=False)
        fd = (rp.xi[types] - rm.xi[types]) / (2 * DK_FD); res["dxi_dK"] = fd.tolist()
        res["check"] = float(np.abs(2 * X[:, 0] - fd).max() / np.abs(fd).max())
    else:
        rh = solve_ok(model, beta, h=H_FD, xi0=r.xi, res_ok=1e-7, verbose=False)
        fd = rh.xi[types] / (beta * H_FD); res["dxi_dh_over_K"] = fd.tolist()
        res["check"] = float(np.abs(X[:, 0] - fd).max() / np.abs(fd).max())
    res["seconds"] = time.time() - t0
    say(f"    independent check of the first column: relative difference {res['check']:.1e}; block done in {res['seconds']:.0f} s")
    return res


# ---------------------------------------------------------------- счет
data = {"version": VERSION, "K_exact": KS, "KC": KC, "blocks": []}
if os.path.exists(OUT):
    try:
        old = json.load(open(OUT))
        if old.get("version") == VERSION:
            data["blocks"] = old["blocks"]
    except (OSError, ValueError):
        pass
done = {(b["n"], b["sector"], b["label"]): b for b in data["blocks"]}
say(f"strips 2xn, n = 2..{N}, full Jacobian up to n = {NFULL}; memory available {avail_gb():.1f} GB; output {OUT}")
for n in range(2, N + 1):
    for ib in USE:
        sector, label, kf = BLOCKS[ib]; key = (n, sector, label)
        want = "full" if n <= NFULL else "cg"
        if key in done and (done[key]["mode"] == want or done[key]["mode"] == "full"):
            say(f"2x{n} {sector} at {label}: taken from {os.path.basename(OUT)} (mode {done[key]['mode']})"); continue
        try:
            model = model_of(n)
            b = block(n, model, sector, label, kf(n))
        except Exception as ex:                           # сбой одного блока не должен лишать таблиц по остальным
            say(f"2x{n} {sector} at {label}: FAILED ({type(ex).__name__}: {ex}); the block is skipped")
            gc.collect(); continue
        data["blocks"] = [x for x in data["blocks"] if (x["n"], x["sector"], x["label"]) != key] + [b]; done[key] = b
        with open(OUT + ".tmp", "w") as f:
            json.dump(data, f)
        try:
            os.replace(OUT + ".tmp", OUT)
        except OSError:                                   # на случай файловой системы без переименования
            with open(OUT, "w") as f:
                json.dump(data, f)

# ---------------------------------------------------------------- таблицы
fmt = lambda v, w=9, p=5: " ".join(f"{x:{w}.{p}f}" for x in v)
print(f"\n=== results: strips 2xn, n = 2..{N}; exact K* = {KS:.9f}; total {time.time() - T0:.0f} s ===")
for ib in USE:
    sector, label, kf = BLOCKS[ib]
    B = sorted((b for b in data["blocks"] if b["sector"] == sector and b["label"] == label and "X" in b and b["n"] <= N), key=lambda b: b["n"])
    if not B:
        continue
    ns = [b["n"] for b in B]; LD = np.array([np.log(1 / (KS - KC[n])) for n in ns])
    X2 = [np.array(b["X"])[np.ix_(b["s2"], b["s2"])] for b in B]
    print(f"\n--- {sector} sector at K = {label} ---")
    if sector == "even":
        print("1. Block of the 2x2 types (nn = pair of neighbours, d = diagonal pair, q = four sites): X = J^-1")
        print("    n  mode   block     X_nn,nn    X_d,nn     X_q,nn     X_d,d      X_d,q      X_q,q     check of 2 X_s,nn against d xi_s/dK")
        for b, x in zip(B, X2):
            print(f"   {b['n']:2d}  {b['mode']:4s} {b['m']:6d}  " + fmt([x[0, 0], x[1, 0], x[2, 0], x[1, 1], x[2, 1], x[2, 2]], 10, 6) + f"     {b['check']:.1e}")
        if len(B) > 1:
            print("2. Increments between neighbouring levels: growth of X_nn,nn per unit of ln(1/delta_n) (prediction 2/pi = 0.63662),")
            print("   a_d = dX_d,nn/dX_nn,nn (exact sqrt 2 = 1.41421), a_q = dX_q,nn/dX_nn,nn, and the rank-one ratios (1 for rank one)")
            print("    n->n+1   dX_nn/dln     a_d        a_q      dX_dd dX_nn/dX_dn^2   dX_qq dX_nn/dX_qn^2   dX_dq dX_nn/(dX_dn dX_qn)")
            for k in range(len(B) - 1):
                D = X2[k + 1] - X2[k]
                print(f"    {ns[k]}->{ns[k + 1]}   {D[0, 0] / (LD[k + 1] - LD[k]):9.5f}   {D[1, 0] / D[0, 0]:8.5f}   {D[2, 0] / D[0, 0]:8.5f}"
                      f"       {D[1, 1] * D[0, 0] / D[1, 0]**2:8.5f}              {D[2, 2] * D[0, 0] / D[2, 0]**2:8.5f}              {D[2, 1] * D[0, 0] / (D[1, 0] * D[2, 0]):8.5f}")
    else:
        print("1. Block of the 2x2 types (s = site, t = three sites): X = J^-1; dm/dh = K X_s,s")
        print("    n  mode   block       X_s,s        X_t,s        X_t,t      c_t = X_t,s/X_s,s   X_tt X_ss/X_ts^2   check against a small field   exponent of X_s,s against delta_n")
        for k, (b, x) in enumerate(zip(B, X2)):
            ex = "" if k == 0 else f"{(np.log(x[0, 0]) - np.log(X2[k - 1][0, 0])) / (LD[k] - LD[k - 1]):.4f}"
            print(f"   {b['n']:2d}  {b['mode']:4s} {b['m']:6d}  {x[0, 0]:11.5f}  {x[1, 0]:11.5f}  {x[1, 1]:11.5f}      {x[1, 0] / x[0, 0]:.6f}          {x[1, 1] * x[0, 0] / x[1, 0]**2:.6f}"
                  f"            {b['check']:.1e}                {ex}")
        print("   (prediction for the exponent: gamma = 1.75)")
    B3 = [b for b in B if b["n"] >= 3 and len(b["labels"]) > len(b["s2"])]
    if len(B3) > (1 if sector == "even" else 0):
        k3 = len(B3[0]["labels"])
        if sector == "even":
            print(f"3. Block of the 2x3 types ({k3} types: {', '.join(B3[0]['labels'])}): eigenvalues of the increment of X between levels")
            print("    n->n+1    largest      second/largest   third/largest   smallest/largest")
            for a, b in zip(B3[:-1], B3[1:]):
                if len(a["labels"]) != len(b["labels"]):
                    continue
                w = np.linalg.eigvalsh(np.array(b["X"]) - np.array(a["X"])); o = np.argsort(-np.abs(w)); w = w[o]
                print(f"    {a['n']}->{b['n']}    {w[0]:10.6f}     {w[1] / w[0]:+.5f}        {w[2] / w[0]:+.5f}        {w[-1] / w[0]:+.1e}")
        else:
            print(f"3. Block of the 2x3 types ({k3} types: {', '.join(B3[0]['labels'])}): eigenvalues of X itself")
            print("    n     largest      second/largest   third/largest")
            for b in B3:
                w = np.sort(np.linalg.eigvalsh(np.array(b["X"])))[::-1]
                print(f"   {b['n']:2d}   {w[0]:11.5f}     {w[1] / w[0]:.5f}          {w[2] / w[0]:.5f}")
    F = [b for b in B if b["mode"] == "full" and "mu" in b and "cos" in b]
    if F:
        what = "d xi/dK" if sector == "even" else "d xi/dh"
        print(f"4. Whole sector: largest eigenvalues of X; cosine between the leading eigenvector and the response vector {what};")
        print("   Rayleigh quotient of the response vector; mean number of sites of the types in the leading eigenvector; its weight on the 2x3 types")
        print("    n   block     mu_1         mu_2         mu_3        mu_2/mu_1   cosine    Rayleigh     mean size   weight on small types")
        for b in F:
            mu = b["mu"] + [float("nan")] * 3
            print(f"   {b['n']:2d} {b['m']:6d}  {mu[0]:11.4f}  {mu[1]:11.4f}  {mu[2]:11.4f}    {mu[1] / mu[0]:.5f}    {b['cos']:.5f}   {b['rayleigh']:10.4f}    {b['mean_size']:6.2f}      {b['weight_small']:.4f}")
print(f"\npeak memory {peak_gb():.1f} GB; total {time.time() - T0:.0f} s")
