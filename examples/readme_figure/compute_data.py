"""Data of the README figure: error of beta*f against Onsager, 2D Ising at h = 0.

Writes df_all.json next to this file: {name: [[beta, beta_f - beta_f_exact, |m|], ...]} for the Bethe (BP)
approximation and the cvm-bulk rectangles 2x2, 2x3, 2x4, 2x6, 2x8 at beta J = 0.20, 0.21, ..., 0.60.
At every point the lowest beta*f found is kept. Then make_readme_figure.py draws the figure.

    python native/build.py                          # compiled kernel (strongly recommended)
    python examples/readme_figure/compute_data.py   # several minutes, most of it for 2x8
    python examples/readme_figure/make_readme_figure.py

    python examples/readme_figure/compute_data.py --quick   # Bethe, 2x2, 2x3 only; compares with df_all.json
"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from scipy.integrate import quad
from scipy.optimize import brentq
from cvm_bulk import Lattice, CVM, rect, solve_ok, solve_along

BETAS = [round(0.20 + 0.01 * i, 2) for i in range(41)]


def bf_exact(K):
    """Onsager: beta*f per site of the square-lattice Ising model at h = 0."""
    k = 2 * math.sinh(2 * K) / math.cosh(2 * K) ** 2
    I = quad(lambda p: math.log(0.5 * (1 + math.sqrt(max(0.0, 1 - k * k * math.sin(p) ** 2)))), 0, math.pi,
             limit=400)[0] / (2 * math.pi)
    return -(math.log(2 * math.cosh(2 * K)) + I)


def bethe(K, z=4):
    """Bethe (pair) approximation = BP fixed point: (beta*f, m), lowest of the branches."""
    def branch(g):
        w = {(s, t): math.exp(K * s * t + g * (s + t)) for s in (1, -1) for t in (1, -1)}
        Zp = sum(w.values()); y = {k: v / Zp for k, v in w.items()}
        x = {s: y[(s, 1)] + y[(s, -1)] for s in (1, -1)}
        e = sum(v * k[0] * k[1] for k, v in y.items())
        S = (z / 2) * -sum(v * math.log(v) for v in y.values()) - (z - 1) * -sum(v * math.log(v) for v in x.values())
        return -(z / 2) * K * e - S, x[1] - x[-1]
    best = branch(0.0)
    if (z - 1) * math.tanh(K) > 1:
        g = brentq(lambda g: g - (z - 1) * math.atanh(math.tanh(K) * math.tanh(g)), 1e-9, 50.0)
        best = min(best, branch(g))
    return best


def rectangle(n, ordered_from=None):
    """Rows for the rectangle 2 x n; ordered_from: from this beta on, also the chain solution (solve_along)."""
    SQ = Lattice(2, "D4"); M = CVM([rect(2, n)], SQ, engine="auto", verbose=False); rows = []
    for B in BETAS:
        found = [r for r in (solve_ok(M, B, m0=m0, start="cold", max_passes=20000) for m0 in (0.0, 0.95)) if r]
        if ordered_from is not None and B >= ordered_from:
            try:
                r = solve_along(SQ, B, basics=[rect(2, n)], m0=0.9, engine="auto", verbose=False)[-1][1]
                if r is not None:
                    found.append(r)
            except Exception:
                pass
        if not found:
            rows.append([B, None, None]); continue
        r = min(found, key=lambda r: r.beta_f)
        rows.append([B, r.beta_f - bf_exact(B), abs(r.m)])
    return rows


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    out = {"Bethe (BP)": [[B, bethe(B)[0] - bf_exact(B), abs(bethe(B)[1])] for B in BETAS]}
    for n, ordered_from in ((2, None), (3, None)) if quick else ((2, None), (3, None), (4, None), (6, 0.43), (8, 0.43)):
        t = time.time(); out[f"2x{n}"] = rectangle(n, ordered_from)
        print(f"2x{n}: {time.time() - t:.0f} s", flush=True)
    if quick:
        ref = json.load(open(os.path.join(HERE, "df_all.json")))
        for k, rows in out.items():
            d = max(abs(a[1] - b[1]) / abs(b[1]) for a, b in zip(rows, ref[k]) if a[1] is not None and b[1])
            print(f"{k}: largest relative difference from df_all.json {d:.1e}")
    else:
        json.dump(out, open(os.path.join(HERE, "df_all.json"), "w"), indent=0)
        print("written", os.path.join(HERE, "df_all.json"))
