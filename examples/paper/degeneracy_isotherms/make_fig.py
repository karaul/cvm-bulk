"""Figure of the paper: binodal and region of degeneracy, eight panels in two columns.

Sources:  scan_{case}.json                     isotherms (scan_isotherms.py): binodal, ends of the branch, threshold
          ../../out_degeneracy_strips.json     loss of the solution at a fixed density, strips 2xn (grid 0.025 in theta_A)
          fixed_density_compact.json           the same for K1s and 3x3 on the grid 0.025 (run_degeneracy_newton.py)
          ../../out_degeneracy_newton.json     the same for the cross 4x4 (grid 0.05)
          cvm_bulk.plaquette                   closed-form solution of the 2x2 cluster: binodal and the line theta_AB = 0
Dotted line: the temperature T_g of the top of the region (threshold of the isotherms; exact value for 2x2);
dashed lines: the temperatures of the isotherms of the other figure (isotherm_sections.json, written by make_isofig.py).
Writes regionfig.tex (pgfplots, one tikzpicture) and prints a summary.
Usage: python3 make_fig.py
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CVM_BULK", os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np
from cvm_bulk import plaquette as pq

CASES = [("2x2", r"$2\times2$"), ("2x3", r"$2\times3$"), ("2x4", r"$2\times4$"), ("2x5", r"$2\times5$"),
         ("2x6", r"$2\times6$"), ("K1s", r"K1 + $2\times2$"), ("3x3", r"$3\times3$"), ("cross4", r"cross $4\times4$")]
WD, HT, DX, DY, YMIN, YMAX = 7.85, 5.3, 7.25, 4.3, 1.55, 2.5

strips = {f"2x{l['n']}": l for l in json.load(open(os.path.join(ROOT, "examples", "out_degeneracy_strips.json")))["levels"]}
newton = {l["n"]: l for l in json.load(open(os.path.join(ROOT, "examples", "out_degeneracy_newton.json")))["levels"]}
dense = {}
SECTIONS = json.load(open(os.path.join(HERE, "isotherm_sections.json"))) if os.path.exists(os.path.join(HERE, "isotherm_sections.json")) else {}
if os.path.exists(os.path.join(HERE, "fixed_density_compact.json")):
    dense = {l["n"]: l for l in json.load(open(os.path.join(HERE, "fixed_density_compact.json")))["levels"]}


def coords(pts):
    return " ".join(f"({x:.4f},{y:.4f})" for x, y in pts)


def fixed_density(case):
    """[(theta_A, 1/beta_loss)] of the path at a fixed density, both halves; grid step in theta_A."""
    if case in strips:
        rows = [(r["m"], r["beta"]) for r in strips[case]["rows"] if r["lost"]]
    else:
        key = {"K1s": "k1+2x2", "3x3": "3x3", "cross4": "cross4"}[case]
        src = dense if key in dense else newton
        rows = [(r["m"], r["beta_fail"]) for r in src[key]["rows"] if r["failed"]]
    ms = sorted(m for m, _ in rows); step = min(b - a for a, b in zip(ms, ms[1:])) / 2 if len(ms) > 1 else float("nan")
    pts = sorted([((1 + s * m) / 2, 1 / b) for s in (-1, 1) for m, b in rows if not (s == -1 and m == 0)])
    return pts, step, (min(rows, key=lambda r: r[1]) if rows else None)


def closed_form_2x2():
    """Binodal and the line theta_AB = 0 of the 2x2 cluster from the closed-form solution (cvm_bulk.plaquette)."""
    Tc = 1 / pq.BETA_C; left = []
    for T in np.concatenate([Tc - np.geomspace(1e-6, 0.05, 40), np.linspace(Tc - 0.05, YMIN - 0.02, 120)[1:]]):
        a = math.exp(-2 / T); m = float(pq.state(a, pq.binodal_gamma(a))[3]); left.append(((1 - m) / 2, T))
    bino = left[::-1] + [(0.5, Tc)] + [(1 - x, y) for x, y in left]
    Tg = 1 / pq.BETA_G; line = []
    for T in np.concatenate([Tg - np.geomspace(1e-7, 0.02, 30), np.linspace(Tg - 0.02, YMIN - 0.02, 80)[1:]]):
        a = math.exp(-2 / T); g = pq.degeneracy_gamma(a); A = 1 - a * g; B = 1 - a / g
        m = (g * B * B - A * A / g) / (g * B * B + A * A / g)          # limit of the state on the line theta_AB = 0
        m2 = float(pq.state(a, g * (1 + 1e-9))[3]); assert abs(m - m2) < 1e-6, (T, m, m2)
        line.append(((1 - m) / 2, T))
    return bino, line[::-1] + [(0.5, Tg)] + [(1 - x, y) for x, y in line]


def interp_gap(curve, pts):
    """Largest distance in temperature between points and a curve given as [(theta, T)] on its left half."""
    c = sorted((x, y) for x, y in curve if x <= 0.5); xs = [x for x, _ in c]; ys = [y for _, y in c]
    return max((abs(np.interp(x, xs, ys) - y) for x, y in pts if xs[0] <= x <= 0.5), default=float("nan"))


out = [r"\begin{tikzpicture}"]
for i, (case, title) in enumerate(CASES):
    d = json.load(open(os.path.join(HERE, f"scan_{case}.json"))); kc = d["Kc"]; Tc = 1 / kc
    bn = sorted(d["binodal"], key=lambda r: r["ratio"])
    left = [((1 - r["m"]) / 2, 1 / (r["ratio"] * kc)) for r in bn]
    bino = left[::-1] + [(0.5, Tc)] + [(1 - x, y) for x, y in left]
    br = sorted([r for r in d["branches"] if not r["through"] and r["ratio"] >= d["threshold"]["hi"] - 1e-9
                 and r["min_theta_end"] > 1e-13 and not r["eig_min"] < -1e-3], key=lambda r: r["ratio"])
    segs = [[]]
    for a in br:
        if segs[-1]:
            dth = abs(a["theta_end"] - segs[-1][-1]["theta_end"])
            # a new piece of the line where the end of the branch jumps: to another dome, or to the turning point
            # close to the binodal (there the field at the end is several times larger)
            if dth > 0.1 or (dth > 0.015 and a["h_end"] > 1.8 * segs[-1][-1]["h_end"] and a["h_end"] > 0.03):
                segs.append([])
        segs[-1].append(a)
    col, row = i % 2, i // 2; last_row = row == (len(CASES) - 1) // 2
    Tg = 1 / pq.BETA_G if case == "2x2" else 1 / (0.5 * (d["threshold"]["lo"] + d["threshold"]["hi"]) * kc)      # top of the region
    out.append(r"\begin{axis}[cvmplot, at={(%.2fcm,%.2fcm)}, width=%.1fcm, height=%.1fcm, xmin=0, xmax=1, ymin=%.2f, ymax=%.2f,"
               % (col * DX, -row * DY, WD, HT, YMIN, YMAX)
               + (r" xlabel={$\theta_A$}," if last_row else r" xticklabels={},") + (r" ylabel={$1/\beta J$}," if col == 0 else r" yticklabels={},")
               + r" extra y ticks={%.4f}, extra y tick labels={$T_g$}, extra y tick style={tick pos=right, ticklabel pos=right, "
                 r"tick label style={font=\scriptsize}, major grid style={draw=none}, tick style={draw=none}}]" % Tg)
    out.append(r"\node[anchor=north, font=\footnotesize, fill=white, inner sep=1.5pt] at (axis cs:0.5,2.27) {%s};" % title)
    out.append(r"\addplot[black, densely dotted, line width=0.7pt] coordinates {(0,%.4f) (1,%.4f)};" % (Tg, Tg))
    note = ""
    for ratio in SECTIONS.get(case, []):                 # temperatures of the isotherms of the other figure
        out.append(r"\addplot[black!60, densely dashed, line width=0.4pt] coordinates {(0,%.4f) (1,%.4f)};" % (1 / (ratio * kc), 1 / (ratio * kc)))
    if case == "2x2":
        cf_bino, cf_line = closed_form_2x2()
        note = (f"; closed form: binodal within {interp_gap(cf_bino, left):.1e} of the numerical one in 1/(beta J), "
                f"isotherm ends within {interp_gap(cf_line, [(a['theta_end'], 1 / (a['ratio'] * kc)) for a in br]):.1e} of the line theta_AB = 0")
        out.append(r"\addplot[black, line width=0.7pt] coordinates {%s};" % coords(cf_bino))
    else:
        out.append(r"\addplot[black, line width=0.7pt] coordinates {%s};" % coords(bino))
    fd, step, top = fixed_density(case)
    if fd:
        if case == "2x2":
            note += f", fixed-density points within {interp_gap(cf_line, fd):.1e}"
        out.append(r"\addplot[cvmB, mark size=1.4pt] coordinates {%s};" % coords([p for p in fd if p[1] >= YMIN]))
    for s in segs:
        p = [(a["theta_end"], 1 / (a["ratio"] * kc)) for a in s if 1 / (a["ratio"] * kc) >= YMIN]
        for q in (p, [(1 - x, y) for x, y in p]):
            if q:
                out.append(r"\addplot[cvmblue, line width=0.8pt, mark=*, mark size=0.6pt] coordinates {%s};" % coords(q))
    if case == "2x2":                                    # closed-form line theta_AB = 0, drawn over the points
        out.append(r"\addplot[cvmaqua!60!black, line width=0.5pt] coordinates {%s};" % coords(cf_line))
    out.append(r"\end{axis}")
    t = d["threshold"]
    print(f"{case:7s} unknowns {d['unknowns']:4d}; threshold {t['lo']:.4f}-{t['hi']:.4f} at theta_A = {t['theta_end']:.3f}; "          + (f"fixed density: grid {step:.3f}, top {top[1] / kc:.4f} at theta_A = {(1 + top[0]) / 2:.3f}; " if top else "fixed density: no loss; ") +
          f"branch ends {len(br)} in {len(segs)} pieces " + str([(round(s[0]['ratio'], 4), round(s[-1]['ratio'], 4)) for s in segs])
          + f"; binodal to {bn[-1]['ratio']:.2f}; {d['seconds']:.0f} s" + note)
out.append(r"\end{tikzpicture}")
open(os.path.join(HERE, "regionfig.tex"), "w").write("\n".join(out) + "\n")
print("regionfig.tex written")
