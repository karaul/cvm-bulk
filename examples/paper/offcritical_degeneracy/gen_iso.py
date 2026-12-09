"""Figure: isotherms inside the binodal above and below the temperature at which the solution is lost."""
import math, sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np
from cvm_bulk import plaquette
YL = 0.02
def thin(th, h, keep=(), yl=None):
    yl = yl or YL; idx = [0]; acc = 0.0
    for i in range(1, len(th)):
        acc += math.hypot(th[i] - th[i - 1], (h[i] - h[i - 1]) / (2 * yl))
        if acc > 0.012 or i in keep or i == len(th) - 1: idx.append(i); acc = 0.0
    return [(th[i], h[i]) for i in idx]
def clip(pts, yl):
    out = []; seg = []
    for x, y in pts:
        if abs(y) <= yl * 1.6: seg.append((x, y))
        else:
            if seg: out.append(seg); seg = []
    if seg: out.append(seg)
    return out
co = lambda pts: " ".join("(%.4f,%.5f)" % p for p in pts)
L = []; A = L.append
def axis(title, extra="", yl=None, ticks="-0.02,-0.01,0,0.01,0.02"):
    yl = yl or YL
    A(r"\begin{tikzpicture}")
    A(r"\begin{axis}[cvmplot, width=5.25cm, height=5.4cm, xmin=0, xmax=1, ymin=%.3f, ymax=%.3f, xlabel={$\theta_A$}, %s" % (-yl, yl, extra))
    A(r"  xtick={0,0.5,1}, ytick={%s}, yticklabel style={/pgf/number format/.cd, fixed, precision=2}, scaled y ticks=false, title={%s}, title style={font=\footnotesize, yshift=-4pt}]" % (ticks, title))
    A(r"\addplot[black!45, line width=0.3pt, forget plot] coordinates {(0,0) (1,0)};")
def end():
    A(r"\end{axis}"); A(r"\end{tikzpicture}")
# (a) 2x2, closed form
bc = plaquette.beta_c(4); info = []
YA = 0.12
axis(r"(a) $2\times2$", r"ylabel={$h/J$},", yl=YA, ticks="-0.1,0,0.1")
for ratio, col in ((1.25, "cvmblue"), (1.50, "cvmorange")):
    beta = ratio * bc; a = math.exp(-2 * beta)
    gs = np.exp(np.linspace(math.log(a * 1.0005), math.log(1 / a / 1.0005), 6001))
    ok, p, q, m, bh = plaquette.state(a, gs, 4)
    th = (1 + m) / 2; h = bh / beta
    segs = []; cur = []
    for i in range(len(gs)):
        if ok[i] and abs(h[i]) < 1.6 * YA: cur.append((float(th[i]), float(h[i])))
        elif cur: segs.append(cur); cur = []
    if cur: segs.append(cur)
    for sg in segs:
        t_, h_ = [p_[0] for p_ in sg], [p_[1] for p_ in sg]
        A(r"\addplot[%s] coordinates {%s};" % (col, co(thin(t_, h_, yl=YA))))
    if a < 1 / 3:
        gg = plaquette.degeneracy_gamma(a, 4); mg = float(plaquette.state(a, gg * (1 + 1e-9), 4)[3]); tg = (1 + mg) / 2
        A(r"\addplot[cvmorange, densely dashed, line width=0.9pt] coordinates {(%.4f,0) (%.4f,0)};" % (1 - tg, tg))
        A(r"\addplot[only marks, mark=*, mark size=1.6pt, black] coordinates {(%.4f,0) (%.4f,0)};" % (1 - tg, tg))
        info.append(("2x2", ratio, tg))
A(r"\node[anchor=south west, font=\scriptsize, text=black] at (axis cs:0.30,0.055) {$1.25\,\beta_c$};")
A(r"\node[anchor=north west, font=\scriptsize, text=black] at (axis cs:0.30,-0.006) {$1.50\,\beta_c$};")
end(); A(r"\hfill")
# (b), (c): strips, from the stored curves
def strip(n, r_hi, r_lo, label, ends, lab_hi, lab_lo, extra=""):
    axis(label, extra)
    d = np.load(f"arc_2x{n}_{r_hi:.3f}.npy"); d = d[:int(np.argmin(d[:, 0])) + 1]; th = (1 + d[:, 0]) / 2; h = d[:, 1]
    for sg in clip(thin(th, h), YL): A(r"\addplot[cvmblue] coordinates {%s};" % co(sg))
    d = np.load(f"arc_2x{n}_{r_lo:.3f}.npy"); th = (1 + d[:, 0]) / 2; h = d[:, 1]
    tm = [i for i in range(1, len(th) - 1) if (th[i] - th[i - 1]) * (th[i + 1] - th[i]) < 0 and abs(th[i] - 0.5) > 0.01]
    pts = thin(th, h, keep=set(tm))
    for sg in clip(pts, YL): A(r"\addplot[cvmorange] coordinates {%s};" % co(sg))
    marks = [(float(th[i]), float(h[i])) for i in tm]
    if ends:                                   # the branch is lost at the limit of the arithmetic: mirror image for the other phase
        for sg in clip([(1 - x, -y) for x, y in pts], YL): A(r"\addplot[cvmorange] coordinates {%s};" % co(sg))
        marks += [(1 - x, -y) for x, y in marks]
        e = (float(th[-1]), float(h[-1]))
        A(r"\addplot[only marks, mark=o, mark size=1.8pt, black, line width=0.5pt] coordinates {(%.4f,%.5f) (%.4f,%.5f)};" % (e[0], e[1], 1 - e[0], -e[1]))
    A(r"\addplot[only marks, mark=*, mark size=1.6pt, black] coordinates {%s};" % co(marks))
    A(lab_hi); A(lab_lo)
    info.append((f"2x{n}", r_lo, marks, (float(th[-1]), float(h[-1]))))
    end()
strip(3, 1.30, 1.40, r"(b) $2\times3$", False,
      r"\node[anchor=south west, font=\scriptsize] at (axis cs:0.50,0.0108) {$1.30\,\beta_c$};", r"\node[anchor=north west, font=\scriptsize] at (axis cs:0.05,-0.0085) {$1.40\,\beta_c$};")
A(r"\hfill")
strip(5, 1.15, 1.20, r"(c) $2\times5$", True,
      r"\node[anchor=south west, font=\scriptsize] at (axis cs:0.36,0.0105) {$1.15\,\beta_c$};", r"\node[anchor=north west, font=\scriptsize] at (axis cs:0.30,-0.0068) {$1.20\,\beta_c$};", extra="yticklabels={},")
open("isofig.tex", "w").write("\n".join(L) + "\n")
for i in info: print(i)
print(len(L), "lines")
