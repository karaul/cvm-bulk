"""Калорическая кривая на полосах 2xn: как семейство уровней воспроизводит особенность t ln|t| точного решения.

Нового решения уравнений нет: читается вывод run_scaling_strips.py (по умолчанию out_scaling_strips.json).
Калорическая кривая уровня n - коррелятор пары соседей xi_nn (энергия на связь) как функция K, то есть
сопряженного ему поля (сумма коэффициентов eta пары по формуле Мебиуса равна K). У физической ветви уровня n
излом в собственной критической точке K_c(n); delta_n = K* - K_c(n).

Гипотеза (размерный скейлинг с delta_n в роли единицы длины, nu = 1):

    xi_n(K) - xi_exact(K) = delta_n * R((K - K*)/delta_n),

откуда: 1) в точке излома xi_n отстает от точной кривой на c delta_n, c = -R(-1), и геометрическое место
изломов повторяет точную кривую: e* - xi_n(K_c(n)) = delta_n [A ln(1/delta_n) + B], A = 4/pi;
2) наклон уровня n в изломе со стороны симметричной фазы отличается от точного наклона при той же
температуре на постоянную R'(-1); 3) при K = K* отклонение равно R(0) delta_n; 4) скачок наклона в изломе
стремится к постоянной (показатель скачка равен alpha = 0).

Значение и наклон в изломе со стороны симметричной ветви - кубический многочлен по точкам
t = -0.005, -0.01, -0.02, -0.05. Скачок наклона берется из коэффициентов Ландау, найденных в
run_scaling_strips.py: g = h/m = g'(K - K_c) + b m^2 (h в единицах J), тогда xi_ord - xi_sym = (K_c |g'|/4) m^2
и скачок J = K_c g'^2 / (4 b). Точки упорядоченной ветви t >= 0.005 для экстраполяции к излому не годятся:
там уже m^2 = 0.09-0.18 и K - K_c = 0.07-0.31 delta_n; они используются только для проверки нормировки.

Запуск: python3 run_kink_locus_strips.py [file.json]
"""
import json, os, sys
import numpy as np
from scipy.special import ellipkm1

HERE = os.path.dirname(os.path.abspath(__file__))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out_scaling_strips.json")
d = json.load(open(F)); KS = d["K_exact"]; ES = 1 / np.sqrt(2); A = 4 / np.pi
# симметричное решение при K = K* (run_eta_scaling_strips.py, out_eta_scaling_strips.txt, таблица 1)
XI_AT_KS = {2: 0.63060194, 3: 0.65436046, 4: 0.66678628, 5: 0.67443410, 6: 0.67961149, 7: 0.68334922, 8: 0.68617705, 9: 0.68839323}


def xi_exact(K):
    """Точный коррелятор пары соседей (Онзагер): (1/2) coth 2K [1 + (2/pi) k1 K(k)], k1 = 2 tanh^2 2K - 1, k^2 = 1 - k1^2."""
    k1 = 2 * np.tanh(2 * K)**2 - 1
    return 0.5 / np.tanh(2 * K) * (1 + 2 / np.pi * k1 * ellipkm1(k1 * k1))


def dxi_exact(K, h=1e-6):
    return (xi_exact(K + h) - xi_exact(K - h)) / (2 * h)


def point(L, branch, t):
    return next((p for p in L["points"] if p["branch"] == branch and abs(p["t"] - t) < 1e-9), None)


R = []
for L in d["levels"]:
    kc = L["Kc"]; pts = [point(L, "para", t) for t in (-0.005, -0.01, -0.02, -0.05)]
    if any(p is None for p in pts):
        print(f"2x{L['n']}: no points of the symmetric branch near K_c, skipped"); continue
    x = np.array([p["K"] - kc for p in pts]); y = np.array([p["xi_nn"] for p in pts])
    c3 = np.polyfit(x, y, 3); c2 = np.polyfit(x[:3], y[:3], 2)
    o = point(L, "ordered", 0.005)
    chk = None if o is None else ((o["xi_nn"] - np.polyval(c3, o["K"] - kc)) / o["m"]**2, o["m"]**2, (o["K"] - kc) / (KS - kc))
    R.append(dict(n=L["n"], kc=kc, dl=KS - kc, xi=c3[-1], sl=c3[-2], dxi=c3[-1] - c2[-1], dsl=c3[-2] - c2[-2],
                  gp=L["slope"], b=L["b"], J=kc * L["slope"]**2 / (4 * L["b"]), chk=chk))
ns = [r["n"] for r in R]; LD = np.array([np.log(1 / r["dl"]) for r in R]); mid = lambda v: " ".join(f"{x:.4f}" for x in v)
print(f"{os.path.basename(F)}: strips 2xn, n = {ns[0]}..{ns[-1]}; exact K* = {KS:.9f}, e* = {ES:.8f}, A = 4/pi = {A:.5f}")

print("\n1. Kink of level n against the exact caloric curve at the same temperature K_c(n)")
print("   n   K_c(n)       delta_n     xi_n(K_c)    xi_exact(K_c)   (exact - xi_n)/delta_n     extrapolation error of xi_n")
c = []
for r in R:
    c.append((xi_exact(r["kc"]) - r["xi"]) / r["dl"])
    print(f"  {r['n']:2d}  {r['kc']:.9f}  {r['dl']:.6f}   {r['xi']:.8f}   {xi_exact(r['kc']):.8f}      {c[-1]:.5f}                   {r['dxi']:+.1e}")
c = np.array(c)
print("   change of the ratio between neighbouring levels: " + " ".join(f"{v:+.5f}" for v in np.diff(c)))

print("\n2. Locus of kinks: Y_n = (e* - xi_n(K_c)) / delta_n;  prediction Y = A ln(1/delta_n) + B")
Y = np.array([(ES - r["xi"]) / r["dl"] for r in R]); YE = np.array([(ES - xi_exact(r["kc"])) / r["dl"] for r in R])
print("   n   ln(1/delta_n)   Y_n        the same for the exact curve")
for r, ld, y, ye in zip(R, LD, Y, YE):
    print(f"  {r['n']:2d}   {ld:.5f}        {y:.5f}    {ye:.5f}")
print("   local slope dY/d ln(1/delta), levels:      " + mid(np.diff(Y) / np.diff(LD)))
print("   local slope dY/d ln(1/delta), exact curve: " + mid(np.diff(YE) / np.diff(LD)) + f"     (limit {A:.4f})")
print("   effective exponent of e* - xi_n(K_c) against delta_n, levels:      " + mid(np.diff(np.log(Y) - LD) / -np.diff(LD)))
print("   effective exponent of e* - xi_exact(K_c) against delta_n, exact:   " + mid(np.diff(np.log(YE) - LD) / -np.diff(LD)))

print("\n3. Slope d xi_nn/dK at the kink, side of the symmetric phase, against the exact slope at the same temperature")
print("   n   slope of level n   exact slope   exact - level     extrapolation error")
S = np.array([r["sl"] for r in R]); SE = np.array([dxi_exact(r["kc"]) for r in R])
for r, s, se in zip(R, S, SE):
    print(f"  {r['n']:2d}   {s:.5f}            {se:.5f}       {se - s:+.5f}          {r['dsl']:+.1e}")
print("   increment per unit of ln(1/delta), levels:      " + mid(np.diff(S) / np.diff(LD)))
print("   increment per unit of ln(1/delta), exact curve: " + mid(np.diff(SE) / np.diff(LD)) + f"     (limit {A:.4f})")

print("\n4. Deviation at the exact K* in units of delta_n (symmetric solution, run_eta_scaling_strips.py)")
print("   n   (xi_n(K*) - e*) / delta_n")
for r in R:
    if r["n"] in XI_AT_KS:
        print(f"  {r['n']:2d}   {(XI_AT_KS[r['n']] - ES) / r['dl']:+.5f}")

print("\n5. Jump of the slope at the kink from the Landau coefficients: J = K_c g'^2 / (4 b)")
print("   n   g'          b           J         slope on the ordered side   jump of C/k = 2 K_c^2 J    check at t = +0.005: (xi_ord - xi_sym)/m^2,  K_c|g'|/4,  m^2,  (K - K_c)/delta_n")
J = np.array([r["J"] for r in R])
for r, s in zip(R, S):
    ck = "" if r["chk"] is None else f"{r['chk'][0]:.5f}   {r['kc'] * abs(r['gp']) / 4:.5f}   {r['chk'][1]:.4f}   {r['chk'][2]:.3f}"
    print(f"  {r['n']:2d}   {r['gp']:.6f}   {r['b']:.7f}   {r['J']:.4f}    {s + r['J']:.4f}                     {2 * r['kc']**2 * r['J']:.4f}                    {ck}")
print("   change of J between neighbouring levels:   " + " ".join(f"{v:+.4f}" for v in np.diff(J)))
print("   increment of J per unit of ln(1/delta):    " + " ".join(f"{v:+.3f}" for v in np.diff(J) / np.diff(LD)) + f"     (logarithmic growth would give a positive constant)")
