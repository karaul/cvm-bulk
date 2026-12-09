"""Table I of Kikuchi and Brush, J. Chem. Phys. 47, 195 (1967), recomputed from its own degeneracy factors.

This script does not use the package.  Every approximation is given by the exponents of the braces in the
column "degeneracy factor" of Table I: a brace {X} in the denominator with exponent a adds +a S[X] to the entropy
per site, in the numerator -a S[X].  The variables are the correlation functions of all subclusters, equal for
subclusters related by a translation or by the symmetry of the construction (A: all symmetries of the square
lattice; B: reflections in the two diagonals; C: reflections in the two axes).  For the disordered state the
equations are solved by Newton's method with continuation in K = beta J from K = 0; the Curie point is the
point where the matrix of second derivatives with respect to the odd correlation functions becomes singular
(the condition det M = 0 of Eq. (I.29) of the paper); H = exp(2 K_c).  If the disordered solution ends before
that (a turning point: the matrix of the even correlation functions becomes singular), this is reported.
Usage: python run_kikuchi_brush_table1.py"""
import math
import numpy as np

ROT = [((1, 0), (0, 1)), ((0, -1), (1, 0)), ((-1, 0), (0, -1)), ((0, 1), (-1, 0))]
MIR = [((1, 0), (0, -1)), ((-1, 0), (0, 1)), ((0, 1), (1, 0)), ((0, -1), (-1, 0))]
GROUPS = {"all": ROT + MIR,                                                             # D4
          "axes": [ROT[0], ROT[2], MIR[0], MIR[1]],                                      # reflections x -> -x, y -> -y
          "diagonals": [ROT[0], ROT[2], MIR[2], MIR[3]]}                                 # reflections in the diagonals
FX30 = -0.7905590710                                                                    # exact beta f at K = 0.30


def canon(cells, G):
    best = None
    for g in G:
        pts = [(g[0][0] * x + g[0][1] * y, g[1][0] * x + g[1][1] * y) for x, y in cells]
        mx = min(p[0] for p in pts); my = min(p[1] for p in pts)
        t = tuple(sorted((p[0] - mx, p[1] - my) for p in pts))
        if best is None or t < best: best = t
    return best


class Model:
    def __init__(self, terms, group):
        """terms: [(cells, coefficient of S[cells] in the entropy per site)]"""
        G = GROUPS[group]; types = {(): 0}; self.blocks = []
        for cells, coef in terms:
            n = len(cells); M = 1 << n; tab = np.zeros(M, int)
            for mask in range(M):
                sub = [cells[i] for i in range(n) if mask >> i & 1]
                tab[mask] = types.setdefault(canon(sub, G) if sub else (), len(types))
            self.blocks.append([coef, n, tab])
        nt = len(types); self.nt = nt; self.size = np.array([len(k) for k in types])
        for b in self.blocks:
            coef, n, tab = b; M = 1 << n
            sig = np.arange(M)[:, None] & np.arange(M)[None, :]
            chi = 1.0 - 2.0 * (np.vectorize(lambda v: bin(v).count("1") & 1)(sig))      # chi[sigma, subset]
            D = np.zeros((M, nt)); np.add.at(D.T, tab, chi.T); b.append(D / M)          # theta = D xi
        self.h = types[canon([(0, 0), (1, 0)], G)]; self.v = types[canon([(0, 0), (0, 1)], G)]
        self.even = np.where((self.size % 2 == 0) & (self.size > 0))[0]; self.odd = np.where(self.size % 2 == 1)[0]

    def eval(self, xi, K):
        """beta f, gradient, matrix of second derivatives; None if a probability is not positive"""
        F = -K * (xi[self.h] + xi[self.v]); g = np.zeros(self.nt); H = np.zeros((self.nt, self.nt))
        g[self.h] -= K; g[self.v] -= K
        for coef, n, tab, D in self.blocks:
            p = D @ xi
            if p.min() <= 0: return None
            lp = np.log(p); F += coef * float(p @ lp); g += coef * (D.T @ lp); H += coef * (D.T * (1.0 / p)) @ D
        return F, g, H

    def solve(self, K, xi0, free):
        """stationary point in the variables free (the others are kept); returns xi or None"""
        xi = xi0.copy(); ev = self.eval(xi, K)
        if ev is None: return None
        for it in range(200):
            F, g, H = ev; r = g[free]
            if np.abs(r).max() < 1e-13: return xi
            try: d = np.linalg.solve(H[np.ix_(free, free)], -r)
            except np.linalg.LinAlgError: return None
            lam = 1.0; ok = False
            while lam > 1e-10:
                y = xi.copy(); y[free] += lam * d; e2 = self.eval(y, K)
                if e2 is not None and np.linalg.norm(e2[1][free]) < np.linalg.norm(r): ok = True; break
                lam *= 0.5
            if not ok: return xi if np.abs(r).max() < 1e-10 else None
            xi, ev = y, e2
        return None

    def eigs(self, xi, K):
        H = self.eval(xi, K)[2]
        return (np.linalg.eigvalsh(H[np.ix_(self.even, self.even)]).min(), np.linalg.eigvalsh(H[np.ix_(self.odd, self.odd)]).min())


def analyse(name, terms, group, kmax=0.46):
    M = Model(terms, group); xi = np.zeros(M.nt); xi[0] = 1.0; K = 0.0; step = 0.01; f30 = None; last = None
    while K < kmax - 1e-12:
        Kn = min(K + step, kmax); y = M.solve(Kn, xi, M.even)
        le, lo = M.eigs(y, Kn) if y is not None else (-1.0, 0.0)
        if y is None or le <= 0:                                                         # no solution, or a jump to another branch
            step *= 0.5
            if step < 1e-12: break
            continue
        if lo < 0:                                                                       # Curie point passed
            a, b, xa = K, Kn, xi
            while b - a > 1e-11:
                c = 0.5 * (a + b); yc = M.solve(c, xa, M.even)
                if M.eigs(yc, c)[1] > 0: a, xa = c, yc
                else: b = c
            Kc = 0.5 * (a + b)
            if f30 is None and Kc > 0.30: f30 = M.eval(M.solve(0.30, xi if K <= 0.30 else np.r_[1.0, np.zeros(M.nt - 1)], M.even), 0.30)[0]
            return dict(name=name, unknowns=M.nt - 1, Kc=Kc, H=math.exp(2 * Kc), f30=f30)
        if K < 0.30 <= Kn: f30 = M.eval(M.solve(0.30, y, M.even), 0.30)[0]
        K, xi, last = Kn, y, (le, lo)
    last = last or (float('nan'), float('nan'))
    return dict(name=name, unknowns=M.nt - 1, Kend=K, Hend=math.exp(2 * K), eig_even=last[0], eig_odd=last[1], nn=xi[M.h], f30=f30)


box = lambda a, b: [(x, y) for x in range(a) for y in range(b)]
P, BH, BV = [(0, 0)], [(0, 0), (1, 0)], [(0, 0), (0, 1)]
ANGLE = [(0, 0), (1, 0), (0, 1)]                              # corner and its two neighbours
DIAG = [(0, 0), (1, 1)]                                       # second neighbours
SQ, R23, L3, S33 = box(2, 2), box(3, 2), box(3, 1), box(3, 3)
V, N4, W5 = [(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1), (2, 1)], [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
E3 = [(0, 0), (1, 1), (2, 2)]
TABLE = [
    ("A1", "bond (Bethe)",                   [(BH, 2), (P, -3)], "all", "H = 2"),
    ("A2", "angle, old factor",              [(ANGLE, 3), (BH, -4)], "all", "H_A2 = H_A1"),
    ("A3", "angle, with the diagonal pair",  [(ANGLE, 4), (BH, -6), (DIAG, -2), (P, 5)], "all", "H_A1 < H_A3 < H_A4"),
    ("A4", "square",                         [(SQ, 1), (BH, -2), (P, 1)], "all", "H = (5 + sqrt 17)/4 = 2.28078"),
    ("A5", "two squares, isotropic",         [(R23, 2), (SQ, -3), (L3, -2), (BH, 4), (P, -1)], "all", "H_A4 < H_A5 < H_A6"),
    ("A6", "nine points",                    [(S33, 1), (R23, -2), (SQ, 1)], "all", "H_A4 < H_A6"),
    ("B1", "bond",                           [(BH, 2), (P, -3)], "diagonals", "H_B1 = H_A1"),
    ("B2", "V",                              [(V, 2), (BH, -2), (DIAG, -1), (P, 1)], "diagonals", "H_B2 = H_A4"),
    ("B3", "zigzag of 4 points",             [(N4, 2), (V, -2), (DIAG, -1), (P, 1)], "diagonals", "H_B3 = H_B2"),
    ("B4", "W",                              [(W5, 2), (N4, -2), (E3, -1), (DIAG, 1)], "diagonals", "H_B2 < H_B4 ?= H_A6; Table VII: 2.32969"),
    ("C1", "square",                         [(SQ, 1), (BH, -1), (BV, -1), (P, 1)], "axes", "H_C1 = H_A4 = H_B2"),
    ("C2", "two squares, one orientation",   [(R23, 1), (SQ, -1), (L3, -1), (BH, 1)], "axes", "H_A5 < H_C2 ?= H_A6"),
    ("C2s", "the same, all subclusters related by a symmetry of the lattice taken equal", [(R23, 1), (SQ, -1), (L3, -1), (BH, 1)], "all", ""),
]
def details_A3():
    """A3 (angle of three sites with the second-neighbour pair): the disordered state in closed form."""
    terms = dict((k, t) for k, w, t, g, c in TABLE)["A3"]; M = Model(terms, "all")
    iy = [i for i in M.even if i != M.h][0]; free = np.arange(1, M.nt)
    yx = lambda x: (-1 + math.sqrt(1 + 8 * x * x)) / 2                                  # from d(beta f)/dy = 0: y^2 + y = 2 x^2
    Kx = lambda x: math.log((1 + yx(x) + 2 * x) / (1 + yx(x) - 2 * x)) - 1.5 * math.log((1 + x) / (1 - x))
    r10 = math.sqrt(10.0); Kmax = math.log((5 + r10) / (5 - r10)) - 1.5 * math.log((8 + r10) / (8 - r10))
    print("\nA3 in detail.  Disordered state, x and y the correlations of nearest and of second neighbours:")
    print("   y^2 + y = 2 x^2,   K = ln[(1 + y + 2x)/(1 + y - 2x)] - (3/2) ln[(1 + x)/(1 - x)]")
    print(f"   K(x) has a maximum at x = sqrt(10)/8, y = 1/4:  K_max = ln[(5 + sqrt 10)/(5 - sqrt 10)] - (3/2) ln[(8 + sqrt 10)/(8 - sqrt 10)] = {Kmax:.9f},"
          f"  H = exp(2 K_max) = {math.exp(2 * Kmax):.6f}")
    xs = np.linspace(0.01, 0.99, 197); num = max(Kx(x) for x in xs)
    worst = 0.0; lo_min = 1e9
    for x in xs:                                                                        # the curve satisfies the equations of the general code
        xi = np.zeros(M.nt); xi[0] = 1; xi[M.h] = x; xi[iy] = yx(x); F, g, H = M.eval(xi, Kx(x))
        worst = max(worst, np.abs(g[M.even]).max()); lo_min = min(lo_min, np.linalg.eigvalsh(H[np.ix_(M.odd, M.odd)]).min())
    print(f"   check with the general code on 197 points of the curve: largest residual {worst:.0e}; largest K on the grid {num:.6f};")
    print(f"   smallest eigenvalue of the odd block along the whole curve {lo_min:.4f} > 0: the susceptibility stays finite, there is no Curie point")
    rng = np.random.default_rng(1)
    print("   stationary points with all four variables free (h = 0), 2000 random starts at each K:")
    for K in (0.20, 0.23, 0.24, 0.30, 0.3466, 0.4123, 0.50, 0.60):
        found = []
        for k in range(2000):
            v = rng.uniform(-1, 1, M.nt); t = 1.0
            while M.eval(np.r_[1.0, t * v[1:]], K) is None: t *= 0.8
            s_ = M.solve(K, np.r_[1.0, 0.9 * t * v[1:]], free)
            if s_ is None or np.abs(M.eval(s_, K)[1][free]).max() > 1e-10: continue
            if not any(np.allclose(np.abs(s_[1:]), np.abs(f[1:]), atol=1e-6) for f in found): found.append(s_)
        print(f"      K = {K:.4f}: " + "; ".join(f"m = {abs(f[1]):.4f}, x = {f[M.h]:+.5f} ({'minimum' if np.linalg.eigvalsh(M.eval(f, K)[2][1:, 1:]).min() > 0 else 'not a minimum'})"
                                                 for f in sorted(found, key=lambda f: -f[M.h])))
    csum = {k: sum(c for cl, c in t) for k, w, t, g, c0 in TABLE}
    print("   sum of the exponents (entropy, in units of ln 2 per site, given to the mixture of the two fully ordered states): "
          + ", ".join(f"{k} {v:+d}" for k, v in csum.items()))


def details_A5(Kc):
    """A5 (two squares in both orientations): the ordered solution above the point of diverging susceptibility."""
    terms = dict((k, t) for k, w, t, g, c in TABLE)["A5"]; M = Model(terms, "all")
    site = [i for i in M.odd if M.size[i] == 1][0]; free = np.array([i for i in range(1, M.nt) if i != site])

    def scan(K):
        """field h/m needed to hold the magnetization m, for m from 0.01 upwards in steps of 2 %"""
        xi = np.zeros(M.nt); xi[0] = 1.0
        for k in np.linspace(0.0, K, 60)[1:]: xi = M.solve(k, xi, M.even)
        m = 0.01; xi[site] = m; xi = M.solve(K, xi, free); pts = []
        while xi is not None and m < 0.9:
            pts.append((m, M.eval(xi, K)[1][site] / (K * m)))
            y = xi.copy(); y[M.odd] *= 1.02; m *= 1.02; xi = M.solve(K, y, free)
            if xi is not None and abs(xi[site] - m) > 1e-12: xi = None
        return np.array(pts)
    print("\nA5 in detail.  Field h/m (in units of J) needed to hold the magnetization m; the ordered solution is a zero at m > 0:")
    for dK in (-1e-3, 1e-4, 3e-4, 4e-4, 1e-3):
        g = scan(Kc + dK); k = g[:, 1].argmax()
        z = [round(float(g[i, 0] - g[i, 1] * (g[i + 1, 0] - g[i, 0]) / (g[i + 1, 1] - g[i, 1])), 4) for i in range(len(g) - 1) if g[i, 1] * g[i + 1, 1] < 0]
        print(f"   K - K_c = {dK:+.0e}: h/m = {g[0, 1]:+.3e} at m = 0.01; largest value {g[k, 1]:+.3e} at m = {g[k, 0]:.3f}; zeros at m = {z}; "
              f"solution at fixed m exists up to m = {g[-1, 0]:.3f}")
    a, b = 3e-4, 4e-4
    while b - a > 1e-7:
        c = 0.5 * (a + b)
        if scan(Kc + c)[:, 1].max() > 0: a = c
        else: b = c
    g = scan(Kc + a); k = g[:, 1].argmax()
    print(f"   the two zeros merge, and the ordered solution ends, at K = K_c + {a:.2e} = {Kc + a:.6f}, m = {g[k, 0]:.3f}")


if __name__ == "__main__":
    KC = {}
    print("      basic cluster                     unknowns   K_c (*)       H = exp(2 K_c)   [beta f - exact](K = 0.30) * 1e6   Table I")
    for key, what, terms, group, claim in TABLE:
        hi = sum(c * len(cl) for cl, c in terms)
        assert hi == 1, (key, hi)                              # entropy per site ln 2 at infinite temperature
        r = analyse(key, terms, group)
        if 'Kc' in r: KC[key] = r['Kc']
        e30 = "      none" if r["f30"] is None else f"{(r['f30'] - FX30) * 1e6:+10.4f}"
        if "Kc" in r:
            print(f"{key:4s}  {what[:32]:32s}  {r['unknowns']:5d}     {r['Kc']:.9f}   {r['H']:.6f}       {e30}                {claim}")
        else:
            print(f"{key:4s}  {what[:32]:32s}  {r['unknowns']:5d}     none: the disordered solution ends at K = {r['Kend']:.6f}, H = {r['Hend']:.6f} (turning point,     {claim}")
            print(f"{'':49s}smallest eigenvalue of the even block {r['eig_even']:.0e}, of the odd block {r['eig_odd']:.3f})")
        if len(what) > 32: print(f"{'':6s}({what})")
    print("(*) the point where the susceptibility of the disordered state diverges, det M = 0")
    print("\nexact: K_c = 0.440686794, H = 1 + sqrt 2 = 2.414214")
    details_A3()
    details_A5(KC['A5'])
