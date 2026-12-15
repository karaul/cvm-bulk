# 2. Defining a model

A model is a list of basic clusters on a lattice:

```python
from cvm_bulk import CVM, Lattice, rect
m = CVM([rect(2, 4)], Lattice(2, "D4"), engine="auto", verbose=False)
```

## Lattices

| lattice | call | sites |
|---|---|---|
| square | `Lattice(2, "D4")` | `(row, column)` |
| triangular | `Lattice(2, "D6", kind="triangular")` | oblique coordinates `(x, y)`, site x + yω |
| simple cubic | `Lattice(3, "Oh")` | `(x, y, z)` |

The group fixes the types of correlation functions (smaller groups such as `"D2"` or `"C2"` give more types).

## Shapes

| function | cluster |
|---|---|
| `rect(m, n)`, `box(l, m, n)` | rectangle m×n (m rows, n columns), block l×m×n |
| `star(d)` | site with its 2d neighbours (K1) |
| `cross(n)` | n×n square without its corners |
| `remove(cells, holes)` | a cluster with sites removed |
| `from_ascii(text)` | a 2D cluster drawn with `o` (site) and `.` (empty) |
| `triangle()`, `tri(n)`, `trapezoid(n)`, `disk(N)`, `hexagon()` | triangular lattice |

```python
from cvm_bulk import from_ascii, to_ascii
angle = from_ascii("""
o.
oo
""")
print(to_ascii(angle))
```

Any list of sites is a cluster; several basic clusters are given as a list: `CVM([star(2), rect(2, 2)], ...)`.

## Orientations

```python
m1 = CVM([rect(2, 3)], sq)                     # one orientation: s = S[2x3] - S[2x2] - S[1x3] + S[1x2]
m2 = CVM([rect(2, 3)], sq, symmetrize=True)    # 2x3 + 3x2 (Kikuchi-Brush A5)
print(m1.entropy_formula())                    # +1 S[6] -1 S[4] -1 S[3] +1 S[2]
print(m2.entropy_formula())                    # +2 S[6] -3 S[4] -2 S[3] +4 S[2] -1 S[1]
```

`symmetrize=True` adds all images of the basic clusters under the group. For compact clusters (2×2, 3×3,
the cross, the star) it changes nothing; for elongated ones it gives a different approximation, as a rule a
worse one (chapter 6).

## Checks

```python
m.n_unknowns                         # number of correlation functions to solve for
m.lattice.sum_rules(m.basics)        # {'got': (1, 2, 1), 'expected': (1, 2, 1), 'ok': True, ...}
```

The sum rules state that every site, bond and plaquette is counted once; a set that violates them is not a
CVM approximation.

## LaTeX output

Module `cvm_bulk.latex` writes the entropy formula with a picture in place of every cluster, as in the
appendix of the paper, and the picture of a single cluster, ready to paste into a document:

```python
from cvm_bulk import CVM, Lattice, rect, cluster_tikz, entropy_latex
from cvm_bulk.latex import PREAMBLE, preview

cluster_tikz(rect(2, 3))             # '\sqcluster{0/0,0/1,1/0,1/1,2/0,2/1}'
cluster_tikz([(0, 0), (1, 1)])       # '\sqdiag{0/0,1/1}' (no nearest-neighbour bond: dashed line)

m = CVM([rect(2, 4)], Lattice(2, "D4"), symmetrize=True, verbose=False)
row = entropy_latex(m, label=r"$2\times4+4\times2$")     # a row of an align* environment
preview(row, "entropy_2x4.tex")      # standalone document; compiled to PDF if pdflatex is installed
```

- `PREAMBLE` defines the commands `\sqcluster`, `\sqdiag`, `\tricluster`, `\tridiag`, `\cubcluster`; put it
  once into the preamble of your document (package `tikz`).
- Square lattice: a site `(row, column)` is drawn at x = column, y = row, so `rect(2, n)` is a horizontal strip.
- `entropy_latex(model, explicit=...)`: with `explicit=True` every orientation is a separate term with its own
  coefficient (2×4 + 4×2 has twelve terms: S[2×4] + S[4×2] − S[2×3] − S[3×2] − …); with `explicit=False`
  orientations are merged and the coefficient is the total (the form of `entropy_formula`). The default writes
  the orientations out when the basic clusters contain one shape in several orientations (a rectangle with its
  rotated copy, the angle in all orientations) and merges them otherwise; this is the convention of the paper.
- `scale` sets the size of the pictures, `per_line` the number of terms per line.
- `preview(text, path)` takes either a picture or rows of `entropy_latex` and writes a standalone file, so
  that a formula can be looked at before it goes into a paper.
