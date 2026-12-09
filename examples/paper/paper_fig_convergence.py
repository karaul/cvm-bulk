"""Figures of the paper on the convergence to the exact solution (section on scaling): pgfplots code, written to
out_fig_convergence.tex.  Data: out_fig_mcurves.json (paper_fig_mcurves.py), out_T2_strips_N11.json and the tables of
the paper for the rectangles m x n and the zigzag series.  Also prints the excess of the free energy of the strips over
the exact value at the exact critical point and its local exponent."""
import json, math, os, sys
import numpy as np
from scipy.integrate import quad
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from cvm_bulk import exact, CVM, Lattice, rect, solve_ok
KS = exact.BETA_C_2D
# exact free energy at the critical point: Onsager integral against the closed form ln2/2 + 2G/pi
kap = 2 * math.sinh(2 * KS) / math.cosh(2 * KS) ** 2
I = quad(lambda p: math.log(0.5 * (1 + math.sqrt(max(0.0, 1 - kap * kap * math.sin(p) ** 2)))), 0, math.pi, limit=400)[0] / (2 * math.pi)
bf_int = -(math.log(2 * math.cosh(2 * KS)) + I)
G = 0.915965594177219015
bf_c = -(0.5 * math.log(2) + 2 * G / math.pi)
print("exact beta f at K*: integral %.10f  closed form %.10f  kappa %.12f" % (bf_int, bf_c, kap))

T2 = json.load(open(os.path.join(HERE, "out_T2_strips_N11.json")))
MC = json.load(open(os.path.join(HERE, "out_fig_mcurves.json")))
strips_kc = [0.412258, 0.420842, 0.425464, 0.428341, 0.430297, 0.431712, 0.432783, 0.433622, 0.434298, 0.434854]   # n = 2..11
strips_invD = [35.18, 50.39, 65.69, 81.00, 96.25, 111.42, 126.51, 141.54, 156.52, 171.44]
r3 = {"N": [9, 12, 15, 18], "kc": [0.426203, 0.429159, 0.431064, 0.432403], "invD": [69.04, 86.75, 103.92, 120.71], "m": [0.6880, 0.6676, 0.6520, 0.6394]}
r4 = {"N": [16, 20], "kc": [0.431277, 0.432678], "invD": [106.27, 124.86], "m": [0.6505, 0.6371]}
zz = {"N": [3, 5, 7, 9, 11, 13, 15, 17, 19, 21], "kc": [0.412258, 0.422863, 0.427828, 0.430581, 0.432356, 0.433595, 0.434511, 0.435215, 0.435774, 0.436229],
      "invD": [35.18, 56.11, 77.77, 98.95, 120.04, 141.02, 161.92, 182.77, 203.57, 224.32], "m": [0.7511, 0.7034, 0.6748, 0.6542, 0.6383, 0.6254, 0.6146, 0.6052, 0.5971, 0.5898]}
# guides: 1/Delta linear in the number of sites
az, bz = np.polyfit(zz["N"][-5:], zz["invD"][-5:], 1)
as_, bs_ = 1 / 0.0662 / 2, 0.36 / 0.0662            # strips: Delta = 0.0662/(n + 0.36), n = N/2
print("zigzag guide: 1/Delta = %.3f N + %.2f ; strips: %.3f N + %.2f" % (az, bz, as_, bs_))
# free energy excess at K*
err = [(r["n"], r["beta_f"] - bf_c) for r in T2]
print("excess of beta f at K*:", ["%d: %.3e" % e for e in err])
print("local exponents:", ["%d-%d: %.3f" % (err[i][0], err[i + 1][0], -math.log(err[i + 1][1] / err[i][1]) / math.log(err[i + 1][0] / err[i][0])) for i in range(len(err) - 1)])
print("n^2 * excess:", ["%d: %.5f" % (n, n * n * e) for n, e in err])
# deviations of the magnetisation at beta J = 0.50
SQ = Lattice(2, "D4")
for b in (0.46, 0.50):
    out = []
    for n in (2, 3, 4, 6, 8):
        M = CVM([rect(2, n)], SQ, engine="auto", verbose=False)
        r = solve_ok(M, b, m0=0.9)
        if r is None:
            from cvm_bulk import solve_along
            r = solve_along(SQ, b, basics=[rect(2, n)], m0=0.9, engine="auto", verbose=False)[-1][1]
        out.append("n=%d: %.2e" % (n, r.m - exact.magnetization_2d(b)))
    print("m_n - m_exact at beta J = %.2f:" % b, out, "exact", exact.magnetization_2d(b))

co = lambda pts, fx="%.6f", fy="%.5f": " ".join(("(" + fx + "," + fy + ")") % (x, y) for x, y in pts)
L = []
A = L.append
# ---------------------------------------------------------------- figure 1: magnetisation curves
ramp = {2: "cvmrampa", 3: "cvmrampb", 4: "cvmrampc", 6: "cvmrampd", 8: "cvmrampe"}
def mcurve(n, xmax):
    d = MC[str(n)]; pts = [(d["Kc"], 0.0)] + [(b, m) for b, m, _ in d["points"] if b <= xmax + 0.004]
    return pts
ts = [0.0] + list(np.geomspace(1e-7, 0.095, 70))
ex = [(KS + t, exact.magnetization_2d(KS + t) if t > 0 else 0.0) for t in ts]
def panel_m(xmin, xmax, ymax, legend, dots, label):
    A(r"\begin{tikzpicture}")
    A(r"\begin{axis}[cvmplot, xmin=%.3f, xmax=%.3f, ymin=0, ymax=%.2f, xlabel={$\beta J$}, ylabel={magnetisation $\xi_1$}," % (xmin, xmax, ymax))
    A(r"  xticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2}, legend pos=south east]")
    for n in (2, 3, 4, 6, 8):
        A(r"\addplot[%s] coordinates {%s};" % (ramp[n], co(mcurve(n, xmax))))
        if legend: A(r"\addlegendentry{$2\times%d$}" % n)
    A(r"\addplot[black, line width=1.1pt] coordinates {%s};" % co([p for p in ex if p[0] <= xmax + 0.004]))
    if legend: A(r"\addlegendentry{exact}")
    if dots:
        A(r"\addplot[only marks, mark=o, mark size=1.3pt, black, line width=0.5pt] coordinates {%s};" % co([(KS, r["m"]) for r in T2]))
    A(r"\node[anchor=north west, font=\footnotesize] at (rel axis cs:0.03,0.97) {(%s)};" % label)
    A(r"\end{axis}")
    A(r"\end{tikzpicture}")
A("%%FIG:mcurves")
panel_m(0.405, 0.52, 1.0, True, False, "a"); A(r"\hfill")
panel_m(0.408, 0.446, 0.82, False, True, "b")
# ---------------------------------------------------------------- figure 2: four panels
A("%%FIG:fss")
# (a) critical point against the inverse number of sites
A(r"\begin{tikzpicture}")
A(r"\begin{axis}[cvmplot, xmin=0, xmax=0.27, ymin=0.410, ymax=0.4425, xlabel={$1/N$ ($N$ sites in the cluster)}, ylabel={$(\beta J)_c$},")
A(r"  xticklabel style={/pgf/number format/.cd, fixed, precision=2}, yticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2},")
A(r"  legend pos=south west]")
A(r"\addplot[black, densely dashed, line width=0.6pt, forget plot] coordinates {(0,%.6f) (0.27,%.6f)};" % (KS, KS))
A(r"\addplot[cvmblue, densely dashed, line width=0.5pt, forget plot, domain=0:0.25, samples=50] {%.6f - x/(%.4f + %.3f*x)};" % (KS, as_, bs_))
A(r"\addplot[cvmaqua, densely dashed, line width=0.5pt, forget plot, domain=0:0.334, samples=50] {%.6f - x/(%.4f + %.3f*x)};" % (KS, az, bz))
A(r"\addplot[cvmA] coordinates {%s};" % co([(1 / (2 * n), k) for n, k in zip(range(2, 12), strips_kc)], "%.5f", "%.6f"))
A(r"\addlegendentry{strips $2\times n$}")
A(r"\addplot[cvmB] coordinates {%s};" % co([(1 / N, k) for N, k in zip(r3["N"], r3["kc"])], "%.5f", "%.6f"))
A(r"\addlegendentry{$3\times n$}")
A(r"\addplot[cvmC] coordinates {%s};" % co([(1 / N, k) for N, k in zip(r4["N"], r4["kc"])], "%.5f", "%.6f"))
A(r"\addlegendentry{$4\times n$}")
A(r"\addplot[cvmD] coordinates {%s};" % co([(1 / N, k) for N, k in zip(zz["N"], zz["kc"])], "%.5f", "%.6f"))
A(r"\addlegendentry{zigzag}")
A(r"\node[anchor=north west, font=\scriptsize] at (axis cs:0.095,%.6f) {exact value};" % (KS - 0.0003))
A(r"\node[anchor=north east, font=\footnotesize] at (rel axis cs:0.97,0.90) {(a)};")
A(r"\end{axis}")
A(r"\end{tikzpicture}")
A(r"\hfill")
# (b) pair correlations at the exact critical point against 1/n
A(r"\begin{tikzpicture}")
A(r"\begin{axis}[cvmplot, xmin=0, xmax=0.54, ymin=0.620, ymax=0.747, xlabel={$1/n$}, ylabel={pair correlation at the exact $(\beta J)_c$},")
A(r"  xticklabel style={/pgf/number format/.cd, fixed, precision=1}, yticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2}]")
A(r"\addplot[cvmblue, densely dashed, line width=0.5pt, domain=0:0.52, samples=2] {%.6f + 0.058*x};" % (1 / math.sqrt(2)))
A(r"\addplot[cvmorange, densely dashed, line width=0.5pt, domain=0:0.52, samples=2] {%.6f + 0.082*x};" % (2 / math.pi))
A(r"\addplot[cvmA] coordinates {%s};" % co([(1 / r["n"], r["xi_nn"]) for r in T2], "%.5f", "%.6f"))
A(r"\addplot[cvmB] coordinates {%s};" % co([(1 / r["n"], r["xi_diag"]) for r in T2], "%.5f", "%.6f"))
A(r"\addplot[black, only marks, mark=*, mark size=1.9pt] coordinates {(0,%.6f) (0,%.6f)};" % (1 / math.sqrt(2), 2 / math.pi))
A(r"\node[anchor=south west, font=\scriptsize] at (axis cs:0.008,%.4f) {exact $1/\sqrt2$};" % (1 / math.sqrt(2) + 0.0125))
A(r"\node[anchor=north west, font=\scriptsize] at (axis cs:0.008,%.4f) {exact $2/\pi$};" % (2 / math.pi - 0.0035))
A(r"\node[anchor=south east, font=\scriptsize] at (axis cs:0.40,%.4f) {nearest neighbours};" % (1 / math.sqrt(2) + 0.058 * 0.40 + 0.002))
A(r"\node[anchor=north west, font=\scriptsize] at (axis cs:0.36,%.4f) {diagonal};" % (2 / math.pi + 0.082 * 0.36 - 0.003))
A(r"\node[anchor=south east, font=\footnotesize] at (rel axis cs:0.97,0.03) {(b)};")
A(r"\end{axis}")
A(r"\end{tikzpicture}")
A(r"\\[6pt]")
# (c) magnetisation at the exact critical point against the shift of the critical point
C = T2[-1]["m"] * strips_invD[-1] ** 0.125
A(r"\begin{tikzpicture}")
A(r"\begin{axis}[cvmplot, xmode=log, ymode=log, xmin=0.004, xmax=0.032, ymin=0.58, ymax=0.77,")
A(r"  xlabel={$\Delta=(\beta J)_c^{\rm exact}-(\beta J)_c$ of the cluster}, ylabel={$\xi_1$ at the exact $(\beta J)_c$},")
A(r"  xtick={0.005,0.01,0.02}, xticklabels={0.005,0.01,0.02}, ytick={0.60,0.65,0.70,0.75}, yticklabels={0.60,0.65,0.70,0.75}, minor tick style={draw=none}]")
A(r"\addplot[black, line width=0.6pt, domain=0.004:0.032, samples=2] {%.5f*x^0.125};" % C)
A(r"\addplot[cvmA] coordinates {%s};" % co([(1 / d, r["m"]) for d, r in zip(strips_invD, T2)], "%.6f", "%.5f"))
A(r"\addplot[cvmB] coordinates {%s};" % co([(1 / d, m) for d, m in zip(r3["invD"], r3["m"])], "%.6f", "%.4f"))
A(r"\addplot[cvmC] coordinates {%s};" % co([(1 / d, m) for d, m in zip(r4["invD"], r4["m"])], "%.6f", "%.4f"))
A(r"\addplot[cvmD] coordinates {%s};" % co([(1 / d, m) for d, m in zip(zz["invD"], zz["m"])], "%.6f", "%.4f"))
A(r"\node[anchor=north west, font=\scriptsize] at (axis cs:0.0105,%.4f) {slope $1/8$};" % (C * 0.0105 ** 0.125 - 0.004))
A(r"\node[anchor=north west, font=\footnotesize] at (rel axis cs:0.03,0.97) {(c)};")
A(r"\end{axis}")
A(r"\end{tikzpicture}")
A(r"\hfill")
# (d) excess of the free energy at the exact critical point
C2 = err[-1][1] * 11 ** 2
A(r"\begin{tikzpicture}")
A(r"\begin{axis}[cvmplot, xmode=log, ymode=log, xmin=1.7, xmax=13, ymin=1.5e-5, ymax=1.2e-3,")
A(r"  xlabel={$n$ (strip $2\times n$)}, ylabel={$\beta f_n-\beta f$ at the exact $(\beta J)_c$},")
A(r"  xtick={2,3,4,6,8,11}, xticklabels={2,3,4,6,8,11}, minor tick style={draw=none}]")
A(r"\addplot[black, line width=0.6pt, domain=1.7:13, samples=2] {%.6e/x^2};" % C2)
A(r"\addplot[cvmA] coordinates {%s};" % " ".join("(%d,%.4e)" % e for e in err))
A(r"\node[anchor=south west, font=\scriptsize] at (axis cs:4.3,%.3e) {slope $-2$};" % (C2 / 4.3 ** 2 * 1.12))
A(r"\node[anchor=north east, font=\footnotesize] at (rel axis cs:0.97,0.97) {(d)};")
A(r"\end{axis}")
A(r"\end{tikzpicture}")
open(os.path.join(HERE, "out_fig_convergence.tex"), "w").write("\n".join(L) + "\n")
print("written", len(L), "lines")
