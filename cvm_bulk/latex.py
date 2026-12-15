"""LaTeX output: pictures of clusters and the entropy formula of an approximation.

Pictures are TikZ commands that take the sites of a cluster in integer coordinates and draw the bonds
between nearest neighbours themselves, so the output can be pasted into a paper and compiled at once:

    from cvm_bulk import CVM, Lattice, rect
    from cvm_bulk.latex import cluster_tikz, entropy_latex, PREAMBLE, preview

    cluster_tikz(rect(2, 3))                  # '\\sqcluster{0/0,1/0,2/0,0/1,1/1,2/1}'
    m = CVM([rect(2, 4)], Lattice(2, "D4"), symmetrize=True)
    print(entropy_latex(m, label="$2\\times4+4\\times2$"))   # a row of an align* environment
    preview(entropy_latex(m), "entropy_2x4.tex")             # standalone file; compiled if pdflatex exists

`PREAMBLE` holds the definitions of the commands (\\sqcluster, \\sqdiag, \\tricluster, \\tridiag,
\\cubcluster); put it once into the preamble of the document (it needs the package tikz).

Conventions (as in the appendix of arXiv:2612.15298):
- square lattice: a site (r, c) of the package (row, column, as printed by `to_ascii`) is drawn at x = c,
  y = r, so `rect(2, n)` is a horizontal strip;
- triangular lattice: the oblique coordinates of the package, axes at 120 degrees;
- simple cubic lattice: the coordinates of the package, z vertical, oblique projection;
- a cluster without nearest-neighbour bonds (a diagonal pair, a row along a diagonal) is drawn with a
  dashed line through its sites (\\sqdiag, \\tridiag);
- a single site is written S[\\bullet].
"""
from __future__ import annotations
import os, shutil, subprocess
from .lattice import moebius

PREAMBLE = r"""% --- pictures of clusters (cvm_bulk.latex); needs \usepackage{tikz}
% square lattice: sites x/y, bonds between nearest neighbours drawn automatically
\newcommand{\sqcluster}[2][0.3]{%
\begin{tikzpicture}[x={(#1cm,0cm)}, y={(0cm,#1cm)}, baseline={([yshift=-0.6ex]current bounding box.center)}]
  \foreach \xa/\ya in {#2} {\foreach \xb/\yb in {#2} {%
    \pgfmathtruncatemacro{\nn}{(\xa-\xb)*(\xa-\xb)+(\ya-\yb)*(\ya-\yb)}%
    \ifnum\nn=1 \draw[line width=0.5pt] (\xa,\ya)--(\xb,\yb);\fi}}
  \foreach \xa/\ya in {#2} {\fill (\xa,\ya) circle[radius=#1*4.2pt];}
\end{tikzpicture}}
% sites that are not nearest neighbours: dashed line from the first to the last site
\newcommand{\sqdiag}[2][0.3]{%
\begin{tikzpicture}[x={(#1cm,0cm)}, y={(0cm,#1cm)}, baseline={([yshift=-0.6ex]current bounding box.center)}]
  \foreach \xa/\ya [count=\i] in {#2} {\ifnum\i=1 \xdef\cvmfx{\xa}\xdef\cvmfy{\ya}\fi \xdef\cvmlx{\xa}\xdef\cvmly{\ya}}
  \draw[line width=0.4pt, densely dashed] (\cvmfx,\cvmfy)--(\cvmlx,\cvmly);
  \foreach \xa/\ya in {#2} {\fill (\xa,\ya) circle[radius=#1*4.2pt];}
\end{tikzpicture}}
% triangular lattice: oblique axes at 120 degrees, bonds between sites with x^2 - xy + y^2 = 1
\newcommand{\tricluster}[2][0.3]{%
\begin{tikzpicture}[x={(#1cm,0cm)}, y={(-0.5*#1cm,0.866025*#1cm)}, baseline={([yshift=-0.6ex]current bounding box.center)}]
  \foreach \xa/\ya in {#2} {\foreach \xb/\yb in {#2} {%
    \pgfmathtruncatemacro{\nn}{(\xa-\xb)*(\xa-\xb)-(\xa-\xb)*(\ya-\yb)+(\ya-\yb)*(\ya-\yb)}%
    \ifnum\nn=1 \draw[line width=0.5pt] (\xa,\ya)--(\xb,\yb);\fi}}
  \foreach \xa/\ya in {#2} {\fill (\xa,\ya) circle[radius=#1*4.2pt];}
\end{tikzpicture}}
\newcommand{\tridiag}[2][0.3]{%
\begin{tikzpicture}[x={(#1cm,0cm)}, y={(-0.5*#1cm,0.866025*#1cm)}, baseline={([yshift=-0.6ex]current bounding box.center)}]
  \foreach \xa/\ya [count=\i] in {#2} {\ifnum\i=1 \xdef\cvmfx{\xa}\xdef\cvmfy{\ya}\fi \xdef\cvmlx{\xa}\xdef\cvmly{\ya}}
  \draw[line width=0.4pt, densely dashed] (\cvmfx,\cvmfy)--(\cvmlx,\cvmly);
  \foreach \xa/\ya in {#2} {\fill (\xa,\ya) circle[radius=#1*4.2pt];}
\end{tikzpicture}}
% simple cubic lattice, oblique projection
\newcommand{\cubcluster}[2][0.5]{%
\begin{tikzpicture}[x={(#1cm,0cm)}, y={(0.48*#1cm,0.30*#1cm)}, z={(0cm,#1cm)}, baseline={([yshift=-0.6ex]current bounding box.center)}]
  \foreach \xa/\ya/\za in {#2} {\foreach \xb/\yb/\zb in {#2} {%
    \pgfmathtruncatemacro{\nn}{(\xa-\xb)*(\xa-\xb)+(\ya-\yb)*(\ya-\yb)+(\za-\zb)*(\za-\zb)}%
    \ifnum\nn=1 \draw[line width=0.4pt] (\xa,\ya,\za)--(\xb,\yb,\zb);\fi}}
  \foreach \xa/\ya/\za in {#2} {\fill (\xa,\ya,\za) circle[radius=#1*2.3pt];}
\end{tikzpicture}}
"""


def _kind(cells, kind):
    if kind == "triangular":
        return "triangular"
    return "cubic" if len(cells[0]) == 3 else "square"


def _nn(a, b, kind):
    d = [x - y for x, y in zip(a, b)]
    if kind == "triangular":
        return d[0] * d[0] - d[0] * d[1] + d[1] * d[1] == 1
    return sum(x * x for x in d) == 1


def cluster_tikz(cells, kind=None, scale=None):
    """TikZ command that draws one cluster: '\\sqcluster{x/y,...}', '\\tricluster{...}', '\\cubcluster{...}',
    or '\\sqdiag{...}' / '\\tridiag{...}' for a cluster without nearest-neighbour bonds.

    cells: list of sites as used by the package (rect, star, from_ascii, keys of moebius, ...).
    kind:  "square", "triangular" or "cubic"; also a lattice kind ("hypercubic", "triangular");
           None: square in 2D, cubic in 3D.
    scale: optional size argument of the command (0.3 by default in the preamble, 0.5 for cubic).
    A single site gives '\\bullet'."""
    cells = [tuple(int(x) for x in c) for c in cells]
    if len(cells) == 1:
        return r"\bullet"
    k = _kind(cells, kind)
    lo = [min(c[i] for c in cells) for i in range(len(cells[0]))]
    cells = [tuple(x - l for x, l in zip(c, lo)) for c in cells]
    opt = f"[{scale}]" if scale is not None else ""
    if k == "square":
        pts = sorted((c[1], c[0]) for c in cells)          # (row, column) -> x = column, y = row
    else:
        pts = sorted(cells)
    bonded = any(_nn(a, b, k) for i, a in enumerate(pts) for b in pts[i + 1:])
    if k == "cubic":
        return r"\cubcluster" + opt + "{" + ",".join(f"{x}/{y}/{z}" for x, y, z in pts) + "}"
    cmd = {"square": ("sqcluster", "sqdiag"), "triangular": ("tricluster", "tridiag")}[k][0 if bonded else 1]
    return "\\" + cmd + opt + "{" + ",".join(f"{x}/{y}" for x, y in pts) + "}"


def entropy_terms(model, explicit=None):
    """[(coefficient, cells), ...] of the entropy formula s = sum a S[cluster] of the model, largest clusters first.

    explicit=False: one term per type of cluster, with the coefficient summed over its orientations
                    (the form of `CVM.entropy_formula`);
    explicit=True:  every orientation is a term of its own, with its own coefficient;
    explicit=None:  True when the basic clusters contain the same shape in more than one orientation
                    (a rectangle with its rotated copy, the angle in all orientations, the triangle in both
                    orientations), False otherwise; this is the convention of the appendix of arXiv:2612.15298."""
    lat = model.lattice
    if explicit is None:
        explicit = len({lat.canonical(b) for b in model.basics}) < len(model.basics)
    if explicit:
        items = [(v, sorted(S)) for S, v in moebius(model.basics, getattr(model, "weights", None)).items() if v != 0]
    else:
        items = [(t, list(c)) for c, _, _, t in lat.classes(model.basics, getattr(model, "weights", None))]
    shape = {id(it): str(lat.canonical(it[1])) for it in items}
    return sorted(items, key=lambda it: (-len(it[1]), -it[0] if explicit else 0, shape[id(it)], sorted(it[1])))


def entropy_latex(model, label=None, explicit=None, scale=None, per_line=6, align=True):
    """The entropy formula of the model in LaTeX, with a picture in place of every cluster, as in the appendix
    of arXiv:2612.15298: '2\\,S\\bigl[\\,\\sqcluster{...}\\,\\bigr] -3\\,S[\\bullet] ...'.

    label:    text before the formula (e.g. '$2\\times4+4\\times2$'); with align=True it becomes
              '\\text{label:}\\quad & ...', a row of an align* environment.
    explicit: see `entropy_terms`.
    scale:    size of the pictures (None: 0.24 up to 4 sites, 0.2 up to 9, 0.16 above; 0.3 for cubic).
    per_line: terms per line; longer formulas continue on rows '& \\quad ...'.
    align:    True - rows of align* (ending with '\\\\[4pt]'); False - one line of inline math."""
    kind = model.lattice.kind
    terms = entropy_terms(model, explicit)
    nmax = max(len(c) for _, c in terms)
    if scale is None:
        scale = 0.3 if model.lattice.dim == 3 else (0.24 if nmax <= 4 else 0.2 if nmax <= 9 else 0.16)
    out = []
    for i, (a, cells) in enumerate(terms):
        pic = cluster_tikz(cells, kind=kind, scale=scale)
        body = r"S[\bullet]" if len(cells) == 1 else r"S\bigl[\," + pic + r"\,\bigr]"
        coef = "" if abs(a) == 1 else f"{abs(a)}\\,"
        sign = "-" if a < 0 else ("" if i == 0 else "+")
        out.append(f"{sign}{coef}{body}")
    lines = [" ".join(out[k:k + per_line]) for k in range(0, len(out), per_line)]
    if not align:
        return (label + ": " if label else "") + " ".join(lines)
    head = (r"\text{" + label + r":}\quad & " if label else "& ")
    rows = [head + lines[0]] + [r"& \quad " + ln for ln in lines[1:]]
    return " \\\\[4pt]\n".join(rows) + r" \\[4pt]"


def standalone(body, math=False):
    """A complete LaTeX document (class standalone) with PREAMBLE and the given body.
    math=True wraps the body in an align* environment (for rows produced by `entropy_latex`)."""
    if math:
        body = "\\begin{minipage}{24cm}\n\\begin{align*}\n" + body + "\n\\end{align*}\n\\end{minipage}"
    return ("\\documentclass[border=4pt]{standalone}\n\\usepackage{amsmath}\n\\usepackage{tikz}\n"
            + PREAMBLE + "\\begin{document}\n" + body + "\n\\end{document}\n")


def preview(body, path="cluster_preview.tex", compile=True):
    """Write a standalone document with the body (a picture from `cluster_tikz` or rows from `entropy_latex`)
    to path and, if pdflatex is installed and compile is True, compile it next to it.
    Returns the path of the PDF, or of the .tex file when it was not compiled."""
    math = "&" in body
    with open(path, "w") as f:
        f.write(standalone(body if math else f"${body}$" if body.startswith("\\") else body, math=math))
    if not (compile and shutil.which("pdflatex")):
        return path
    folder = os.path.dirname(os.path.abspath(path))
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", os.path.basename(path)],
                   cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    pdf = os.path.splitext(path)[0] + ".pdf"
    return pdf if os.path.exists(pdf) else path
