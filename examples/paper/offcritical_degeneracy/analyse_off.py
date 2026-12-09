"""Analysis of the files offcrit_*.json written by offcrit.py: deviations from the exact values, local exponents."""
import json, math, glob, sys
from scipy.integrate import quad
def bf_exact(K):
    kap = 2 * math.sinh(2 * K) / math.cosh(2 * K) ** 2
    I = quad(lambda p: math.log(0.5 * (1 + math.sqrt(max(0.0, 1 - kap * kap * math.sin(p) ** 2)))), 0, math.pi, limit=400, epsabs=1e-14, epsrel=1e-14)[0] / (2 * math.pi)
    return -(math.log(2 * math.cosh(2 * K)) + I)
for f in sorted(glob.glob("offcrit_*.json")):
    d = json.load(open(f)); K = d["K"]; rows = d["rows"]; mode = d["mode"]
    mu = math.log(1 / math.tanh(K)) - 2 * K            # > 0 above T_c
    bfe = bf_exact(K)
    print(f"=== {mode} K = {K}: mu = {mu:+.6f}, exact beta f = {bfe:.12f}")
    key = "d_nn"
    prev = None
    for r in rows:
        n = r["n"]; dv = abs(r[key]); s = ""
        if mode == "para":
            s += f"  n^2 e^(2 mu n) |d| = {n * n * math.exp(2 * mu * n) * dv:.4f}"
        else:
            a = abs(mu)
            s += f"  e^(2|mu|n)|d| = {math.exp(2 * a * n) * dv:.4e}  n^2 e^(2|mu|n)|d| = {n * n * math.exp(2 * a * n) * dv:.4e}  n^2 e^(4|mu|n)|d| = {n * n * math.exp(4 * a * n) * dv:.4e}"
        if prev:
            ratio = dv / prev[1]; rate = -math.log(ratio)
            s += f"  ratio {ratio:.4f}"
            if mode == "para":
                p = -(math.log(dv * math.exp(2 * mu * n)) - math.log(prev[1] * math.exp(2 * mu * prev[0]))) / math.log(n / prev[0]); s += f"  p = {p:.3f}"
            else:
                a = abs(mu)
                p2 = -(math.log(dv * math.exp(2 * a * n)) - math.log(prev[1] * math.exp(2 * a * prev[0]))) / math.log(n / prev[0])
                p4 = -(math.log(dv * math.exp(4 * a * n)) - math.log(prev[1] * math.exp(4 * a * prev[0]))) / math.log(n / prev[0])
                s += f"  rate/|mu| = {rate / a:.3f}  p(with e^-2|mu|n) = {p2:.3f}  p(with e^-4|mu|n) = {p4:.3f}"
        extra = f"  d_m = {r['d_m']:+.3e}" if mode == "ord" else ""
        print(f"  n = {n:2d}: d_nn = {r[key]:+.4e}{extra}  f - f_exact = {r['beta_f'] - bfe:+.3e}  res {r['residual']:.0e}{s}")
        prev = (n, dv)
