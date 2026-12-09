"""Тождество перекрытий s[A + B] = s[A] + s[B] - s[C] и правило ошибок первого порядка (квадратная решетка).

C - набор всех максимальных пересечений кластеров A (во всех сдвигах) с кластерами B; строится программно.
Для каждой пары (A, B) печатаются: формула s[C]; ошибки beta f наборов A, B, C и A + B относительно точного
решения Онсагера (единицы 1e-6, плюс - выше точной); прогноз err[A] + err[B] - err[C]; остаток второго порядка;
проверка самого тождества: F_AB(xi*) - F_A(xi*) - F_B(xi*) + F_C(xi*) в решении xi* набора A + B (должен быть нуль).
Запуск: python3 run_overlap_identity.py [engine]"""
import os, sys, time, itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from scipy import integrate
from cvm_bulk import CVM, Lattice, rect, cross, star, remove, solve_ok, normalize

ENGINE = sys.argv[1] if len(sys.argv) > 1 else "auto"
SQ = Lattice(2, "D4")


def exact_beta_f(K):
    """Онсагер: -beta f = ln 2 + 1/(2 pi^2) int_0^pi int_0^pi ln[cosh^2 2K - sinh 2K (cos x + cos y)] dx dy."""
    c, s = np.cosh(2 * K) ** 2, np.sinh(2 * K)
    v, _ = integrate.dblquad(lambda y, x: np.log(c - s * (np.cos(x) + np.cos(y))), 0, np.pi, 0, np.pi, epsabs=1e-13, epsrel=1e-13)
    return -(np.log(2) + v / (2 * np.pi ** 2))


def orient(cells, all_orientations=True):
    return SQ.symmetrized([cells]) if all_orientations else [[tuple(c) for c in cells]]


def embeds(S, T):
    """Помещается ли S в T сдвигом."""
    S = [tuple(c) for c in S]; T = set(map(tuple, T))
    for t in T:
        d = (t[0] - S[0][0], t[1] - S[0][1])
        if all((c[0] + d[0], c[1] + d[1]) in T for c in S):
            return True
    return False


def overlap(A, B):
    """Максимальные пересечения кластеров A (все сдвиги) с кластерами B, с точностью до сдвига."""
    found = set()
    for a in A:
        for b in B:
            bs = set(map(tuple, b))
            for ca in a:
                for cb in b:
                    d = (cb[0] - ca[0], cb[1] - ca[1])
                    inter = [c for c in ((x + d[0], y + d[1]) for x, y in a) if c in bs]
                    if inter:
                        found.add(tuple(sorted(map(tuple, normalize(inter)))))
    found = sorted(found, key=len, reverse=True); keep = []
    for S in found:
        if not any(embeds(S, T) for T in keep):
            keep.append(S)
    return [list(S) for S in keep]


def union(A, B):
    out = [list(map(tuple, a)) for a in A]
    for b in B:
        if not any(len(b) == len(a) and embeds(b, a) for a in out):
            out.append(list(map(tuple, b)))
    return out


def transfer(src, xi, dst):
    """Корреляторы набора dst, взятые из решения xi набора src (все подкластеры dst помещаются в src)."""
    x = np.zeros(dst.ntypes); x[0] = 1.0; done = np.zeros(dst.ntypes, bool); done[0] = True
    for cells, _ in dst.clusters:
        n = len(cells)
        for s in range(1, 1 << n):
            sub = [cells[k] for k in range(n) if s >> k & 1]; t = dst.type_of(sub)
            if not done[t]:
                ts = src.type_of(sub)
                if ts is None: return None
                x[t] = xi[ts]; done[t] = True
    return x if done.all() else None


MODELS = {}
def model(basics):
    key = tuple(sorted(tuple(sorted(map(tuple, normalize(b)))) for b in basics))
    if key not in MODELS:
        MODELS[key] = CVM(basics, SQ, engine=ENGINE, verbose=False)
    return MODELS[key]


def err(basics, K, fx):
    m = model(basics); r = solve_ok(m, K, verbose=False, max_passes=20000)
    return m, r, (None if r is None else (r.beta_f - fx) * 1e6)


fmt = lambda e: "   none  " if e is None else f"{e:+9.4f}"
K1 = star(2); SQ2 = rect(2, 2)
c33 = remove(rect(3, 3), [(0, 0)])                         # 3x3 без одного угла
nc34 = remove(rect(3, 4), [(0, 0), (0, 3), (2, 0), (2, 3)])    # 3x4 без углов
nc35 = remove(rect(3, 5), [(0, 0), (0, 4), (2, 0), (2, 4)])    # 3x5 без углов
d44 = remove(rect(4, 4), [(0, 0), (3, 3)])                 # 4x4 без двух противоположных углов
cross5 = [(x + 2, y + 2) for x in range(-2, 3) for y in range(-2, 3) if abs(x) + abs(y) <= 2]   # "крест 5x5" заметки krest4x4: 13 узлов
rot = lambda cells: [(c[1], -c[0]) for c in cells]         # поворот на 90 градусов
CASES = [
    (0.30, "3x3 without a corner (4 or.) + 2x4 (one or.)", orient(c33), orient(rect(2, 4), False)),
    (0.30, "3x3 without a corner (4 or.) + 2x4 + 4x2", orient(c33), orient(rect(2, 4))),
    (0.30, "cross 4x4 + 3x3", orient(cross(4)), orient(rect(3, 3))),
    (0.30, "2x3 + 3x2 (both orientations)", [rect(2, 3)], [rot(rect(2, 3))]),
    (0.30, "2x4 + 4x2 (both orientations)", [rect(2, 4)], [rot(rect(2, 4))]),
    (0.30, "2x5 + 5x2 (both orientations)", [rect(2, 5)], [rot(rect(2, 5))]),
    (0.30, "3x4 + 4x3 (both orientations)", [rect(3, 4)], [rot(rect(3, 4))]),
    (0.30, "3x4 without corners: one + rotated", [nc34], [rot(nc34)]),
    (0.30, "4x4 without 2 opposite corners: one + rotated", [d44], [rot(d44)]),
    (0.30, "3x5 + 5x3 without corners  +  cross 4x4", orient(nc35), orient(cross(4))),
    (0.30, "cross 5x5 (13 sites) + cross 4x4", orient(cross5), orient(cross(4))),
    (0.30, "cross 5x5 (13 sites) + 3x4 + 4x3", orient(cross5), orient(rect(3, 4))),
    (0.20, "K1 + 2x2 at beta J = 0.20", orient(K1), orient(SQ2)),
    (0.30, "K1 + 2x2 at beta J = 0.30", orient(K1), orient(SQ2)),
]
FX = {}
t0 = time.time()
for K, name, A, B in CASES:
    if K not in FX:
        FX[K] = exact_beta_f(K); print(f"\nexact beta f at beta J = {K}: {FX[K]:.10f}")
    C = overlap(A, B); AB = union(A, B)
    print(f"\n=== {name}")
    mC, rC, eC = err(C, K, FX[K])
    print(f"    C: {len(C)} maximal overlap(s), sites {sorted({len(c) for c in C}, reverse=True)};  s[C] = {mC.entropy_formula()}")
    heavy = max(len(a) for a in A + B) > 16
    if heavy:
        print(f"    err[C] = {fmt(eC)}   (A, B and A + B not solved here)"); continue
    mA, rA, eA = err(A, K, FX[K]); mB, rB, eB = err(B, K, FX[K]); mAB, rAB, eAB = err(AB, K, FX[K])
    pred = None if None in (eA, eB, eC) else eA + eB - eC
    print(f"    err[A] = {fmt(eA)}   err[B] = {fmt(eB)}   err[C] = {fmt(eC)}   forecast = {fmt(pred)}   err[A+B] = {fmt(eAB)}"
          + ("" if None in (pred, eAB) else f"   second order = {eAB - pred:+.4f}"))
    if rAB is not None:
        parts = []
        for mm in (mA, mB, mC):
            x = transfer(mAB, rAB.xi, mm); parts.append(None if x is None else mm.beta_f(x, K, 0.0))
        if None not in parts:
            print(f"    identity at xi*: F_AB - F_A - F_B + F_C = {rAB.beta_f - parts[0] - parts[1] + parts[2]:+.2e}"
                  f"   [F_A - f_A = {'none' if rA is None else format((parts[0] - rA.beta_f) * 1e6, '+.4f')},"
                  f" F_B - f_B = {'none' if rB is None else format((parts[1] - rB.beta_f) * 1e6, '+.4f')},"
                  f" F_C - f_C = {'none' if rC is None else format((parts[2] - rC.beta_f) * 1e6, '+.4f')}]  (1e-6)")
        else:
            print("    identity at xi*: not evaluated (a subcluster of a part is absent from A + B)")
print(f"\ntotal {time.time() - t0:.0f} s")
