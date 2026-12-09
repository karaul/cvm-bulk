"""The 2x2 (plaquette) approximation in the language of generalized belief propagation, and the continuation of its
closed-form solution into the region of degeneracy.  The script does not use the package.

1) Symmetric state (h = 0, m = 0).  A plaquette sends to each of its links an effective coupling U; the update is
       tanh U' = tanh^3(K + U),        K = beta J,
   and the pair correlation is tanh(K + 2U).  The fixed point is compared with the closed form
       <s s'> = (1 - a^2)/(6a - 1 - a^2),   theta_AB = (3a - 1)/(2 (6a - 1 - a^2)),   a = exp(-2K).
   It exists for K < ln(3)/2; above, every sweep increases U by K - ln(3)/2.
2) The closed-form solution (pair factors p, q of the ring; see cvm_bulk/plaquette.py) written through p^2 and q^2 is
   continued across the boundary of the region of degeneracy, where p^2 and q^2 change sign.  Printed: probability of
   an unlike pair, pair correlation, the extreme plaquette probability, and the check of the stationarity conditions
   in the form without logarithms,
       P(plaquette) = C exp[(K/2) sum_bonds s s' + (beta h/4) sum_sites s] prod_bonds y^(1/2) prod_sites x^(-1/4)
   (the last column is the relative spread of C over the 16 configurations)."""
import cmath, itertools, math
from scipy.optimize import brentq
BG = 0.5 * math.log(3.0)

def sweep(v, a):                                   # v = exp(-2U)
    t3 = ((1 - a * v) / (1 + a * v)) ** 3
    return (1 - t3) / (1 + t3)

print("1) symmetric state: fixed point of the messages against the closed form")
print("   K       U*        tanh(K + 2U*)   (1-a^2)/(6a-1-a^2)   theta_AB")
for K in (0.10, 0.30, 0.41, 0.50, 0.54, 0.549):
    a = math.exp(-2 * K); v = brentq(lambda v: sweep(v, a) - v, 1e-12, 1 - 1e-12); U = -0.5 * math.log(v)
    print(f"   {K:.3f}  {U:8.5f}   {math.tanh(K + 2 * U):.10f}    {(1 - a * a) / (6 * a - 1 - a * a):.10f}         {(3 * a - 1) / (2 * (6 * a - 1 - a * a)):+.3e}")
print(f"   message passing from U = 0 (ln(3)/2 = {BG:.6f})")
for K in (0.50, 0.56, 0.60, 0.70):
    a = math.exp(-2 * K); v = 1.0; out = []
    for it in range(1, 101):
        vn = sweep(v, a); d = -0.5 * math.log(vn / v); v = vn
        if it in (10, 50, 100): out.append(f"sweep {it}: U = {-0.5 * math.log(v):.4f}, increment {d:+.6f}")
    print(f"   K = {K:.2f}, K - ln(3)/2 = {K - BG:+.6f}:  " + ";  ".join(out))

def state(beta, gamma):
    a = math.exp(-2 * beta); A = 1 - a * gamma; B = 1 - a / gamma; P = A * B; S = A + B
    w = P * (P + S) / (P + S - S * S); p2 = w / A ** 2; q2 = w / B ** 2; pq = w / (A * B)
    P4 = {}
    for c in itertools.product((1, -1), repeat=4):
        naa = sum(1 for i in range(4) if c[i] == 1 and c[(i + 1) % 4] == 1); nbb = sum(1 for i in range(4) if c[i] == -1 and c[(i + 1) % 4] == -1)
        P4[c] = pq if (naa, nbb) == (1, 1) else p2 ** (naa // 2) * q2 ** (nbb // 2)
    Z = sum(P4.values()); P4 = {c: v / Z for c, v in P4.items()}
    y = {(s, t): sum(v for c, v in P4.items() if c[0] == s and c[1] == t) for s in (1, -1) for t in (1, -1)}
    x = {s: y[(s, 1)] + y[(s, -1)] for s in (1, -1)}
    bh = 0.5 * math.log(x[1] / x[-1]) - 2 * math.log(gamma)
    C = []
    for c, v in P4.items():
        nab = sum(1 for i in range(4) if c[i] != c[(i + 1) % 4]); naa = sum(1 for i in range(4) if c[i] == 1 and c[(i + 1) % 4] == 1); nbb = 4 - nab - naa
        e = sum(c[i] * c[(i + 1) % 4] for i in range(4))
        rhs = math.exp(0.5 * beta * e + 0.25 * bh * sum(c)) * y[(1, -1)] ** (nab // 2) * cmath.sqrt(y[(1, 1)]) ** naa * cmath.sqrt(y[(-1, -1)]) ** nbb \
              * x[1] ** (-0.25 * c.count(1)) * x[-1] ** (-0.25 * c.count(-1))
        C.append(v / rhs)
    ext = min(P4.values())
    return x[1] - x[-1], y[(1, -1)], y[(1, 1)] + y[(-1, -1)] - 2 * y[(1, -1)], ext, bh, max(abs(r / C[0] - 1) for r in C)

print("2) closed-form solution continued across the region of degeneracy")
for beta in (0.50, 0.56, 0.60):
    a = math.exp(-2 * beta); rho = 1 / a - 1
    if rho > 2:
        gg = 0.5 * (rho + math.sqrt(rho * rho - 4)); mg = state(beta, gg * (1 + 1e-9))[0]
        print(f"   beta J = {beta}: the region is |m| < {mg:.5f}  (gamma_g = {gg:.5f})")
        gs = [1.0, gg ** 0.25, gg ** 0.5, gg ** 0.75, gg ** 0.999, gg ** 1.001, gg ** 1.05]
    else:
        print(f"   beta J = {beta}: above the top of the region"); gs = [1.0, 1.15, 1.3]
    for g in gs:
        m, yab, corr, ext, bh, spread = state(beta, g)
        print(f"      m = {m:+.5f}   theta_AB = {yab:+.5e}   <s s'> = {corr:.6f}   smallest plaquette probability {ext:+.3e}   beta h = {bh:+.5f}   spread {spread:.0e}")
