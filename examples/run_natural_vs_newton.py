"""Сравнение естественной итерации (method="natural") и метода Ньютона-Крылова на полосах.
Оба метода на одном ядре; работа измеряется в проходах (шаг естественной итерации ~ один проход
сопряженных градиентов) и в секундах.   Запуск: python3 run_natural_vs_newton.py [engine]"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, rect, critical_point, exact

E = sys.argv[1] if len(sys.argv) > 1 else "numpy"
SQ = Lattice(2, "D4"); TOL_KC = 1e-6
CASES = [("2x2", rect(2, 2)), ("2x3", rect(2, 3)), ("2x4", rect(2, 4)), ("2x5", rect(2, 5)), ("3x3", rect(3, 3)),
         ("2x6", rect(2, 6)), ("3x4", rect(3, 4))]


def timed(f):
    t0 = time.time()
    try:
        r = f()
    except Exception as e:
        return None, time.time() - t0
    return r, time.time() - t0


print(f"engine: {E}; critical point by bisection to width {TOL_KC}")
print("--- single points (cold start): passes and seconds, Newton-Krylov / natural iteration")
models = {}
for name, b in CASES:
    m = models[name] = CVM([b], SQ, engine=E, verbose=False)
    line = f"{name:4s} ({m.n_unknowns:4d} unknowns):"
    for label, beta, kw in (("beta J = 0.30, h = 0", 0.30, {}), ("beta J = 0.40, m = 1e-4", 0.40, dict(m_fixed=1e-4))):
        a, ta = timed(lambda: m.solve(beta, **kw)); n, tn = timed(lambda: m.solve(beta, method="natural", max_passes=200000, **kw))
        agree = f"{np.abs(a.xi - n.xi).max():.0e}" if a is not None and n is not None else "-"
        line += (f"  [{label}] Newton {a.passes} passes {ta:.2f} s / natural "
                 + (f"{n.passes} steps {tn:.2f} s, max|R| {n.residual:.0e}" if n is not None else f"failed after {tn:.1f} s") + f", |dxi| {agree};")
    print(line, flush=True)
print("--- critical point: beta_c, solved points, passes, seconds")
for name, b in CASES:
    m = models[name]; out = f"{name:4s}:"
    ref = None
    for method in ("newton", "natural"):
        st = {}
        (res, tt) = timed(lambda: critical_point(m, 0.38, step=0.01, tol=TOL_KC, method=method, stats=st, verbose=False))
        bc = res[0] if res else None
        if method == "newton":
            ref = bc
        out += (f"  {method}: beta_c = {bc:.6f}, {st.get('points', 0)} points, {st.get('passes', 0)} passes, {tt:.2f} s;" if bc
                else f"  {method}: no result ({st.get('points', 0)} points, {st.get('passes', 0)} passes, {tt:.1f} s);")
    print(out, flush=True)
