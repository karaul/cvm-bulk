"""Figure of the paper: isotherms inside the binodal above and below the temperature at which the branch from a
coexisting phase stops passing through; six panels in two columns.

Replaces ../offcritical_degeneracy/gen_iso.py (three panels).  The curves are read from arc_{case}_{ratio}.npy
(arc_isotherm.py here, branches2.py in ../offcritical_degeneracy); the 2x2 panel is the closed-form solution
(cvm_bulk.plaquette).  Writes isofig.tex (pgfplots, one tikzpicture) and isotherm_sections.json (the temperatures of
the isotherms, used by make_fig.py to mark the sections in the figure of the regions).
Usage: python3 make_isofig.py
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("CVM_BULK", os.path.join(HERE, "..", "..", "..")))
import numpy as np
from cvm_bulk import plaquette

ARC_DIRS = [HERE, os.path.join(HERE, "..", "offcritical_degeneracy")] + ([os.environ["ARC_OLD"]] if "ARC_OLD" in os.environ else [])
WD, HT, DX, DY = 7.9, 5.4, 7.6, 5.05
L = []; A = L.append; info = []; sections = {}


def load(case, ratio):
    for d in ARC_DIRS:
        f = os.path.join(d, f"arc_{case}_{ratio:.3f}.npy")
        if os.path.exists(f):
            return np.load(f)
    raise FileNotFoundError(f"arc_{case}_{ratio:.3f}.npy")


def thin(th, h, yl, keep=()):
    idx = [0]; acc = 0.0
    for i in range(1, len(th)):
        acc += math.hypot(th[i] - th[i - 1], (h[i] - h[i - 1]) / (2 * yl))
        if acc > 0.010 or i in keep or i == len(th) - 1:
            idx.append(i); acc = 0.0
    return [(float(th[i]), float(h[i])) for i in idx]


def clip(pts, yl):
    out = []; seg = []
    for x, y in pts:
        if abs(y) <= yl * 1.6:
            seg.append((x, y))
        elif seg:
            out.append(seg); seg = []
    if seg:
        out.append(seg)
    return out


def co(pts):
    return " ".join("(%.4f,%.5f)" % p for p in pts)


def axis(k, title, yl, ticks):
    col, row = k % 2, k // 2
    A(r"\begin{axis}[cvmplot, at={(%.2fcm,%.2fcm)}, width=%.1fcm, height=%.1fcm, xmin=0, xmax=1, ymin=%.3f, ymax=%.3f,%s%s"
      % (col * DX, -row * DY, WD, HT, -yl, yl, r" xlabel={$\theta_A$}," if row == 2 else "", r" ylabel={$h/J$}," if col == 0 else ""))
    A(r"  xtick={0,0.25,0.5,0.75,1}, xticklabels={0,,0.5,,1}, ytick={%s}, yticklabel style={/pgf/number format/.cd, fixed, precision=2}, scaled y ticks=false,"
      r" title={%s}, title style={font=\footnotesize, yshift=-5pt}]" % (ticks, title))
    A(r"\addplot[black!45, line width=0.3pt, forget plot] coordinates {(0,0) (1,0)};")


def label(x, y, ratio, anchor):
    A(r"\node[anchor=%s, font=\scriptsize] at (axis cs:%.3f,%.4f) {$%.2f\,\beta_c$};" % (anchor, x, y, ratio))


# (a) 2x2, closed form
bc = plaquette.beta_c(4); YA = 0.12
axis(0, r"(a) $2\times2$", YA, "-0.1,0,0.1"); sections["2x2"] = [1.25, 1.50]
for ratio, colr in ((1.25, "cvmblue"), (1.50, "cvmorange")):
    beta = ratio * bc; a = math.exp(-2 * beta)
    gs = np.exp(np.linspace(math.log(a * 1.0005), math.log(1 / a / 1.0005), 6001))
    ok, p, q, m, bh = plaquette.state(a, gs, 4); th = (1 + m) / 2; h = bh / beta
    segs = []; cur = []
    for i in range(len(gs)):
        if ok[i] and abs(h[i]) < 1.6 * YA:
            cur.append((float(th[i]), float(h[i])))
        elif cur:
            segs.append(cur); cur = []
    if cur:
        segs.append(cur)
    for sg in segs:
        A(r"\addplot[%s] coordinates {%s};" % (colr, co(thin([p_[0] for p_ in sg], [p_[1] for p_ in sg], YA))))
    if a < 1 / 3:
        gg = plaquette.degeneracy_gamma(a, 4); tg = (1 + float(plaquette.state(a, gg * (1 + 1e-9), 4)[3])) / 2
        A(r"\addplot[cvmorange, densely dashed, line width=0.9pt] coordinates {(%.4f,0) (%.4f,0)};" % (1 - tg, tg))
        A(r"\addplot[only marks, mark=*, mark size=1.6pt, black] coordinates {(%.4f,0) (%.4f,0)};" % (1 - tg, tg))
        info.append(("2x2", ratio, "ends at theta_A = %.4f and %.4f" % (1 - tg, tg)))
label(0.30, 0.055, 1.25, "south west"); label(0.30, -0.006, 1.50, "north west")
A(r"\end{axis}")


def panel(k, case, title, r_hi, r_lo, lab_hi, lab_lo, yl=0.02, ticks="-0.02,-0.01,0,0.01,0.02"):
    """Blue: the isotherm at r_hi (passes from one phase to the other).  Orange: the isotherm at r_lo; if the curve was
    followed to the other phase it is drawn as computed, otherwise (the branch is lost) with its mirror image."""
    axis(k, title, yl, ticks); sections[case] = [r_hi, r_lo]
    d = load(case, r_hi); d = d[:int(np.argmin(d[:, 0])) + 1]
    for sg in clip(thin((1 + d[:, 0]) / 2, d[:, 1], yl), yl):
        A(r"\addplot[cvmblue] coordinates {%s};" % co(sg))
    d = load(case, r_lo); th = (1 + d[:, 0]) / 2; h = d[:, 1]; lost = d[-1, 0] > -0.9
    tm = [i for i in range(1, len(th) - 1) if (th[i] - th[i - 1]) * (th[i + 1] - th[i]) < 0 and abs(th[i] - 0.5) > 0.01]
    if lost:                                   # jitter of the last steps before the curve is lost is not a turning point
        tm = [i for i in tm if abs(th[i] - th[-1]) > 2e-3]
    pts = thin(th, h, yl, keep=set(tm)); marks = [(float(th[i]), float(h[i])) for i in tm]
    for sg in clip(pts, yl):
        A(r"\addplot[cvmorange] coordinates {%s};" % co(sg))
    if lost:
        for sg in clip([(1 - x, -y) for x, y in pts], yl):
            A(r"\addplot[cvmorange] coordinates {%s};" % co(sg))
        marks += [(1 - x, -y) for x, y in marks]; e = (float(th[-1]), float(h[-1]))
        A(r"\addplot[only marks, mark=o, mark size=1.8pt, black, line width=0.5pt] coordinates {(%.4f,%.5f) (%.4f,%.5f)};" % (e[0], e[1], 1 - e[0], -e[1]))
    if marks:
        A(r"\addplot[only marks, mark=*, mark size=1.6pt, black] coordinates {%s};" % co(marks))
    label(*lab_hi[:2], r_hi, lab_hi[2]); label(*lab_lo[:2], r_lo, lab_lo[2])
    A(r"\end{axis}")
    info.append((case, r_lo, "lost" if lost else "followed to the other phase", "turning points " + ", ".join("%.4f (h = %+.5f)" % (float(th[i]), float(h[i])) for i in tm),
                 "end %.4f (h = %+.6f, smallest probability %.1e)" % (th[-1], h[-1], d[-1, 2])))


L.insert(0, r"\begin{tikzpicture}")
panel(1, "2x3", r"(b) $2\times3$", 1.30, 1.40, (0.50, 0.0108, "south west"), (0.05, -0.0085, "north west"))
panel(2, "2x4", r"(c) $2\times4$", 1.20, 1.25, (0.30, 0.012, "south west"), (0.62, -0.027, "north west"), yl=0.04, ticks="-0.04,-0.02,0,0.02,0.04")
panel(3, "2x5", r"(d) $2\times5$", 1.15, 1.20, (0.36, 0.0105, "south west"), (0.30, -0.0068, "north west"))
panel(4, "K1s", r"(e) K1 + $2\times2$", 1.22, 1.30, (0.36, 0.013, "south west"), (0.62, -0.027, "north west"), yl=0.04, ticks="-0.04,-0.02,0,0.02,0.04")
if all(any(os.path.exists(os.path.join(d, f"arc_cross4_{r:.3f}.npy")) for d in ARC_DIRS) for r in (1.10, 1.15)):
    panel(5, "cross4", r"(f) cross $4\times4$", 1.10, 1.15, (0.36, 0.006, "south west"), (0.40, -0.006, "north west"))
A(r"\end{tikzpicture}")
open(os.path.join(HERE, "isofig.tex"), "w").write("\n".join(L) + "\n")
json.dump(sections, open(os.path.join(HERE, "isotherm_sections.json"), "w"))
for i in info:
    print(i)
print(len(L), "lines; sections", sections)
