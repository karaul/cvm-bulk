"""Граница области внутри бинодали, где теряется решение при заданной плотности (полосы 2xn).

Повторение рис. 4 статьи Votyakov, Tovbin, Russ. J. Phys. Chem. A 97 (5), 947 (2023) независимым
решателем. При фиксированной намагниченности m (плотность theta_A = (1 + m)/2) решение ведется
продолжением по beta J от 1.02 K_c(n) вверх; шаг дробится при отказе. beta_loss(m) - последнее
значение, при котором решение с положительными вероятностями получено с невязкой меньше RES_OK.
beta_g = min по m (наибольшая температура области); на рис. 4б отложено beta_g / beta_c(n).

Для каждой точки потери записываются признаки, по которым можно судить о ее природе:
наименьшая вероятность конфигурации базисного кластера, q = 1 - xi_nn (= 4 theta_AB при m = 0),
число проходов сопряженных градиентов в последних решениях (рост означает приближение к особой
точке решения, а не к пределу точности).

Запуск: python3 run_degeneracy_strips.py n1 [n2 ...] [engine=auto] [dm=0.05] [out=файл.json]
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, Divergence

args = [a for a in sys.argv[1:] if "=" not in a]; opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
NS = [int(a) for a in args] or [2, 3, 4, 5, 6]
ENGINE = opts.get("engine", "auto"); DM = float(opts.get("dm", 0.05))
OUT = opts.get("out", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_degeneracy_strips.json"))
RES_OK = 1e-7; STEP0 = 0.004; STEP_MIN = 1e-4; B_MAX_RATIO = 1.60; MAX_PASSES = 6000
KC = {2: 0.412257957, 3: 0.420842344, 4: 0.425464036, 5: 0.428341131, 6: 0.430297253, 7: 0.431711764,
      8: 0.432782523, 9: 0.433621764, 10: 0.434297776}        # run_scaling_strips.py
PAPER = {2: 1.3324, 3: 1.31, 4: 1.237, 5: 1.19, 6: 1.16, 7: 1.145, 8: 1.12}   # рис. 4б; n >= 3 сняты с рисунка на глаз
SQ = Lattice(2, "D4")


def boundary(model, cells, pt, m, kc):
    """Продолжение по beta при фиксированном m до потери решения."""
    b = 1.02 * kc; step = STEP0; xi = None; good = None; hist = []
    while step >= STEP_MIN and b <= B_MAX_RATIO * kc:
        try:
            r = model.solve(b, m_fixed=m, xi0=xi, verbose=False, max_passes=MAX_PASSES)
            th = model.cluster_theta(cells, r.xi); ok = r.residual < RES_OK and th.min() > 0
        except Divergence:
            ok = False
        if ok:
            good = {"beta": b, "min_theta": float(th.min()), "q": float(1 - r.xi[pt]), "h": float(r.h), "cg": int(r.n_cg)}
            hist.append(good); xi = r.xi; b += step
        else:
            if good is None:
                return None
            step *= 0.5; b = good["beta"] + step
    if good is None:
        return None
    return {**good, "lost": b <= B_MAX_RATIO * kc, "cg_before": [h["cg"] for h in hist[-6:]],
            "min_theta_before": [h["min_theta"] for h in hist[-6:]]}


data = {"res_ok": RES_OK, "step_min": STEP_MIN, "levels": []}
for n in NS:
    t0 = time.time(); kc = KC[n]
    model = CVM([rect(2, n)], SQ, name=f"2x{n}", engine=ENGINE, verbose=True); cells = rect(2, n)
    pt = model.type_of([(0, 0), (0, 1)])
    print(f"2x{n}: K_c = {kc:.6f}; paper beta_g/beta_c = {PAPER.get(n, float('nan')):.3f}", flush=True)
    print("     m    theta_A   beta_loss   ratio to K_c   min theta   1 - xi_nn   h          CG passes in the last solutions")
    rows = []
    for m in np.arange(0.0, 0.951, DM):
        t1 = time.time(); r = boundary(model, cells, pt, float(m), kc)
        if r is None:
            print(f"   {m:.2f}   no solution at the start", flush=True); continue
        r["m"] = float(m); rows.append(r)
        mark = "" if r["lost"] else "  (not lost up to %.2f K_c)" % B_MAX_RATIO
        print(f"   {m:.2f}   {(1 + m) / 2:.3f}     {r['beta']:.4f}      {r['beta'] / kc:.4f}         {r['min_theta']:.1e}     "
              f"{r['q']:.4f}     {r['h']:+.5f}   {r['cg_before']}{mark}   [{time.time() - t1:.0f} s]", flush=True)
    lost = [r for r in rows if r["lost"]]
    top = min(lost, key=lambda r: r["beta"]) if lost else None
    lev = {"n": n, "Kc": kc, "paper": PAPER.get(n), "rows": rows, "top": top}
    data["levels"].append(lev)
    with open(OUT, "w") as f:
        json.dump(data, f, indent=1)
    if top:
        print(f"2x{n}: beta_g = {top['beta']:.4f} at m = {top['m']:.2f} (theta_A = {(1 + top['m']) / 2:.3f}), "
              f"beta_g/beta_c = {top['beta'] / kc:.4f}; paper {PAPER.get(n, float('nan')):.3f}; {time.time() - t0:.0f} s\n", flush=True)
    else:
        print(f"2x{n}: the solution is not lost up to {B_MAX_RATIO} K_c at any m; {time.time() - t0:.0f} s\n", flush=True)

print("Summary: beta_g/beta_c, this calculation against Fig. 4b of the paper")
print("   n   beta_g     m at top   this work   paper    min theta at the top")
for l in data["levels"]:
    t = l["top"]
    if t:
        print(f"  {l['n']:2d}   {t['beta']:.4f}     {t['m']:.2f}       {t['beta'] / l['Kc']:.4f}     "
              f"{(l['paper'] if l['paper'] else float('nan')):.3f}    {t['min_theta']:.1e}")
print(f"saved {OUT}")
