# cvm-bulk

[![tests](https://github.com/karaul/cvm-bulk/actions/workflows/tests.yml/badge.svg)](https://github.com/karaul/cvm-bulk/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25098885.svg)](https://doi.org/10.5281/zenodo.25098885)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.15298-b31b1b.svg)](https://arxiv.org/abs/2612.15298)

Cluster variation method (CVM) for the homogeneous phase of the Ising model / lattice gas
on the square (2D), triangular (2D) and simple cubic (3D) lattices, for an arbitrary set of basic
clusters. One code serves all three lattices. The algorithm and the tests are described in
E. V. Votyakov, [arXiv:2612.15298](https://arxiv.org/abs/2612.15298) (see [Citing](#citing)).

![Error of the free energy vs Onsager, 2D Ising](docs/img/bp_benchmark_2d_ising.png)

*2D Ising model at zero field: error of the free energy per site against the
exact (Onsager) value. Grey: the Bethe approximation, i.e. the fixed point of
belief propagation (BP). Green: BP with loop-cluster corrections from Midha and
Zhang, [arXiv:2510.02290](https://arxiv.org/abs/2510.02290), Fig. 4c (read from
the figure). Blue to violet: cvm-bulk with 2×n rectangles, each point a fraction
of a second to a few seconds on a laptop. Already the 2×2 plaquette is more
accurate than the corrected BP near the critical point, and longer rectangles
gain orders of magnitude. Script and data:
[examples/readme_figure](examples/readme_figure).*

- **Geometry is automatic.** Cluster shapes, the symmetry group of the lattice, the Möbius
  (overlap) coefficients and the types of correlation functions are built from the list of
  basic clusters.
- **Three ways to solve the equations.** Matrix-free Newton–Krylov (default), Newton with the
  assembled Jacobian and a direct factorization, and a natural iteration in the spirit of Kikuchi.
- **Compiled kernel.** The heavy passes run in a small shared library (Fortran, with a C twin
  behind the same interface). A pure numpy kernel is the reference and the fallback.
- **Good starting points.** The 2×2 approximation on the square lattice is solved in closed form
  (module `plaquette.py`, taken from [cvm-plaquette](https://github.com/karaul/cvm-plaquette), arXiv:2612.06364).
  Larger clusters start from a chain of smaller approximations or from the 2×2 solution spread
  over their plaquettes.

The largest approximations run so far are strips up to 2×11 on the square lattice
(788 734 unknowns) and 23-site clusters on the simple cubic lattice.

The package builds on the journal articles E. V. Votyakov and Yu. K. Tovbin,
Russ. J. Phys. Chem. A **97**, 1089 (2023) and **97**, 947 (2023).

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Solving at a given temperature](#solving-at-a-given-temperature)
- [Solution methods](#solution-methods)
- [Initial guess](#initial-guess)
- [Progress output and work limit](#progress-output-and-work-limit)
- [Compiled kernel](#compiled-kernel)
- [User guide](docs/guide/README.md)
- [LaTeX output](#latex-output)
- [Examples](#examples)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [Notation](#notation)
- [Status and limitations](#status-and-limitations)
- [Questions](#questions)
- [License](#license)

## Install

    git clone https://github.com/karaul/cvm-bulk.git
    cd cvm-bulk
    pip install -e .
    python native/build.py        # optional: compiled kernel, needs gfortran or gcc

Requires Python ≥ 3.9, numpy and scipy; pytest for the tests. Tested with Python 3.13 and in
Google Colab. Without the compiled kernel everything works on numpy, several times slower.

## Quick start

```python
from cvm_bulk import CVM, Lattice, cross, star, box, critical_point

# 2D: the 4x4 square without corners on the square lattice
m = CVM([cross(4)], Lattice(2, "D4"), engine="auto")
print(m.n_unknowns, m.entropy_formula())       # 515   +1 S[12] -2 S[8] -2 S[7] +4 S[6] -1 S[5]
print(critical_point(m, 0.30)[0])              # 0.429561  (exact 0.440687)

# 3D: star + cube on the simple cubic lattice
m = CVM([star(3), box(2, 2, 2)], Lattice(3, "Oh"), symmetrize=True, engine="auto")
print(critical_point(m, 0.15, step=0.005)[0])  # 0.218638
```

A model is defined by a list of basic clusters and a lattice. Clusters are lists of sites;
`box`, `rect`, `star`, `cross`, `remove` and `from_ascii` build the common shapes.
`Lattice(dim, group)` takes the point group by name (`"D4"`, `"D2"`, `"D2d"` in 2D;
`"Oh"`, `"D4h"` in 3D; `"C1"`, `"full"`) or as a list of operations.

The triangular lattice is selected by `kind`; a site `(x, y)` is the Eisenstein integer x + yω,
and `triangle`, `tri`, `trapezoid`, `disk`, `hexagon` build its own shapes:

```python
from cvm_bulk import triangle, hexagon
tr = Lattice(2, "D6", kind="triangular")
m = CVM([hexagon()], tr, engine="auto")        # a site with its six neighbours
print(critical_point(m, 0.15)[0])              # 0.263501  (exact ln(3)/4 = 0.274653)
```

`overlap(A, B)` returns the set of maximal intersections of the clusters of two sets. The entropies of the
approximations satisfy s[A + B] = s[A] + s[B] − s[overlap(A, B)], so that, to first order, the error of a composite
set is the sum of the errors of its parts minus the error of the overlap set. This explains why elongated clusters
are taken in one orientation: the strip 2×n and its rotated copy overlap in the square 2×2, the coarsest
approximation of the hierarchy.

## Solving at a given temperature

```python
m = CVM([cross(4)], Lattice(2, "D4"), engine="auto")     # the 4x4 square without corners, square lattice
r = m.solve(0.40)                    # equilibrium at beta*J = 0.40, zero field
r = m.solve(0.40, h=0.05)            # in a field (h in units of J)
r = m.solve(0.46, m0=0.8)            # ordered branch below the critical temperature
r = m.solve(0.43, m_fixed=1e-4)      # fixed magnetization; r.h is the field that gives it

r.m, r.h, r.beta_f                   # magnetization, field, free energy beta*f per site
r.xi                                 # correlation functions by type
r.residual, r.iterations, r.n_cg     # max |R|, Newton iterations, conjugate-gradient passes
r.info                               # how the run started and, for method="full", Jacobian data
```

`solve` raises `Divergence` when no solution is found; `solve_ok(model, beta, ...)` returns
`None` instead. `critical_point(model, start)` follows the solution at a small fixed
magnetization until the inverse susceptibility changes sign and refines the point by bisection.

## Solution methods

| `method` | what it does | when to use |
|---|---|---|
| `"newton"` (default) | Newton–Krylov: each Newton step is solved by preconditioned conjugate gradients, no matrix is stored | always; the only option for large clusters |
| `"full"` | Newton with the Jacobian assembled column by column, Cholesky in place (LU if the Jacobian is not positive definite) | cross-checks and unstable stationary points; up to about 12 500 unknowns (1.2 GB) |
| `"natural"` | natural iteration in the correlation-function variables | comparison; linear convergence, slows down near the critical point |

```python
r = m.solve(beta, method="full")
r.info["positive_definite"]          # False: the state found is a saddle, not a minimum
```

The two Newton methods give the same solution (to 3·10⁻¹¹ on strips 2×2 … 2×8). They differ
near unstable states: `"full"` converges to the nearest stationary point, `"newton"` moves
to a minimum. A symmetric state (zero field, all odd correlation functions zero) is solved
by `"full"` in the block of even types only, which halves the Jacobian.

## Initial guess

| start | how to get it | comment |
|---|---|---|
| closed form for 2×2 | automatic for the 2×2 approximation on the square lattice | no iterations at all; formulas of the cvm-plaquette package, module `cvm_bulk/plaquette.py` |
| chain | `solve_along(lattice, beta, basics=[rect(2, 8)])` | 2×2 → 2×3 → … → target, each solution transferred to the next level; the fastest start |
| plaquette spread | `model.solve(beta, start="plaquette")` | the 2×2 solution spread over the plaquettes of the target cluster, one solve; used by `solve_along` when no obvious chain exists (crosses, several basic clusters) |
| cold | `model.solve(beta, start="cold")` | uncorrelated state with magnetization `m0`; the default for clusters other than 2×2 |
| given | `model.solve(beta, xi0=xi)` | any previous solution, e.g. at a neighbouring temperature |

```python
from cvm_bulk import solve_along, rect, cross, star
levels = solve_along(Lattice(2, "D4"), 0.46, basics=[rect(2, 7)])            # obvious chain
levels = solve_along(Lattice(2, "D4"), 0.46,                                 # chain given explicitly
                     trajectory=[[rect(2, 2)], [star(2), rect(2, 2)], [rect(3, 3)], [cross(4)]])
model, result = levels[-1]
result.info["start"]                 # "algebraic", "plaquette", "cold" or "given"
```

Time to the solution of the 2×10 strip (compiled kernel, tables excluded):

| task | chain | plaquette spread |
|---|---|---|
| symmetric solution at the exact critical point | 36 s | 47 s |
| ordered phase, βJ = 0.46 | 81 s | 176 s |
| fixed magnetization 10⁻⁴, βJ = 0.43 | 50 s | 53 s |

All starts lead to the same solution. On the 2×9 strip the cold start is 1.7–1.9 times slower
than the chain for the first and third task and did not converge within 20 000 passes for the
ordered phase.

## Progress output and work limit

Every potentially long operation takes `verbose` (default `True`): lines are printed once an
operation runs longer than `cvm_bulk.progress.DELAY` seconds (5 by default), so quick
calculations stay silent. `"all"` prints always, `False` never.

```python
r = m.solve(K, m_fixed=1e-4, xi0=xi, max_passes=6000)    # Divergence after 6000 passes
```

Without `max_passes` a point that has no solution can run for a long time.

## Compiled kernel

Almost all the time goes into four operations (forward pass, Jacobian-vector product,
backward pass used as a preconditioner, and the conjugate-gradient loop). They are implemented
in `native/cvm_kernel.f90` and in the C twin `native/cvm_kernel.c` and called through `ctypes`.
The kernel knows nothing about the lattice: all geometry arrives in tables.

    python native/build.py            # gfortran if present, otherwise gcc
    python native/build.py fortran
    python native/build.py c

```python
CVM(basics, lattice)                     # engine="numpy": the reference kernel (default)
CVM(basics, lattice, engine="auto")      # the compiled library if it is found, otherwise numpy
CVM(basics, lattice, engine="c")         # or "fortran", "native": error if the library is missing
model.kernel.name                        # which kernel is actually in use
```

With `engine="auto"` a missing library is replaced by numpy without a message, so check
`model.kernel.name` before a long run. The library is searched in the environment variable
`CVM_KERNEL_LIB` and next to `cvm_bulk/kernel.py`. One conjugate-gradient pass is 7–9 times
faster in the compiled kernel than in numpy.

## LaTeX output

`cvm_bulk.latex` writes the entropy formula of an approximation with a picture in place of every cluster
(as in the appendix of the paper) and the picture of a single cluster, ready to paste into a document:

```python
from cvm_bulk import CVM, Lattice, rect, cluster_tikz, entropy_latex
from cvm_bulk.latex import PREAMBLE, preview
cluster_tikz(rect(2, 3))                                     # '\sqcluster{0/0,0/1,1/0,1/1,2/0,2/1}'
row = entropy_latex(CVM([rect(2, 4)], Lattice(2, "D4"), symmetrize=True), label=r"$2\times4+4\times2$")
preview(row, "entropy.tex")          # standalone file with PREAMBLE; compiled if pdflatex is installed
```

Orientations of one shape are written as separate terms (2×4 + 4×2: S[2×4] + S[4×2] − S[2×3] − S[3×2] − …);
`explicit=False` merges them. Details: [guide, chapter 2](docs/guide/02_defining_a_model.md#latex-output).

## Examples

A user guide with chapters 0–3 (quick start, concepts, defining a model, solving one point) is in
[`docs/guide/`](docs/guide/README.md); its examples are in `examples/guide/`.

Scripts in `examples/` print their results; the stored output is in `examples/out_*.txt`.

| script | what it shows |
|---|---|
| `guide/isotherm_points.py`, `guide/binodal_isotherms.py` | small clusters, about a second each: an isotherm as a loop over points at fixed magnetization (van der Waals loop, spinodal, loss of the solution below T_g); the binodal as a loop over isotherms, each followed in the field to h = 0, against the exact magnetization |
| `run_2d.py`, `run_3d.py`, `run_18.py` | critical points of the standard approximations in 2D and 3D, the 18-site approximation |
| `run_2d_strip.py`, `run_chain_strips.py`, `run_trajectory.py` | strips 2×n and chains of approximations |
| `run_plaquette_start.py` | closed-form 2×2 solution as a start: chain, plaquette spread and cold start compared |
| `run_full_newton.py`, `run_natural_vs_newton.py` | the three solution methods compared |
| `run_verbose_demo.py`, `bench.py` | progress output; timing of the kernels |
| `run_scaling_strips.py`, `run_corrlen_strips.py`, `run_kink_locus_strips.py` | approach of strips 2×n to the exact solution: critical points, correlation length, caloric curve |
| `run_eta_scaling_strips.py`, `run_phenrg_strips.py`, `run_phenrg_eta_strips.py`, `run_response_strips.py` | scaling of effective fields and correlation functions, phenomenological renormalization, response matrix |
| `run_degeneracy_strips.py`, `run_degeneracy_newton.py`, `run_degeneracy_2x3_iterations.py`, `run_isotherm_branch.py` | loss of the solution inside the binodal (Fig. 4b of Russ. J. Phys. Chem. A 97, 947) |
| `run_planes3d*.py`, `run_cubes_*.py`, `run_chain_tetra4.py` | larger sets of basic clusters on the simple cubic lattice |
| `triangular/` | triangular lattice: critical points of compact sets and of strips of one orientation (`run_tc_*.py`), families grown from the hexagon (`run_hexagon_family.py`), starting points (`run_triangle_start.py`, `run_single_chain.py`), walks along the isotherm (`run_isotherm_*.py`), sets that fail (`run_failures*.py`); several scripts take the set name or size as an argument, see their first lines |
| `paper/` | scripts and stored output behind the tables of the paper on the universal solver ([arXiv:2612.15298](https://arxiv.org/abs/2612.15298)): strips 2×n at the exact critical point up to 2×11, rectangles m×n (`paper_mxn_scaling.py`), compact shapes against strips, the 4×4 square, critical points and magnetization of the 20- and 23-site sets on the simple cubic lattice, the ordered branch entered from the critical point (`paper_3d_branch.py`; `paper_2d_branch.py` for a rectangle m×n at the exact critical point), the rhombus 4×4 on the triangular lattice up to βJ = 0.35 by continuation in β (`paper_tri_rhomb4.py`) |
| `overlap/` | the overlap identity s[A + B] = s[A] + s[B] − s[C] and the first-order rule for the error of a composite set (`run_overlap_identity.py`); the zigzag series B of Kikuchi and Brush (1967) up to 21 sites (`run_kikuchi_brush_B.py`); a diagonal ladder of plaquettes in one and in both orientations (`run_ladder.py`); Table I of Kikuchi and Brush recomputed from its degeneracy factors by a program that does not use the package (`run_kikuchi_brush_table1.py`); a rectangle in both orientations: divergence of the susceptibility and the end of the ordered solution (`run_both_orientations.py`); strips with types by D2 and by D4 (`run_series_C_types.py`); the region of degeneracy (loss of the solution at fixed magnetization) for sets in both orientations, where it cuts the coexistence curve (`run_degeneracy_both.py`) |

## Tests

    pytest -q

55 tests with the compiled kernel, 32 without it (the kernel-dependent tests run once per kernel),
about half a minute to two minutes: the triangular lattice (symmetry group D6, shapes, critical points against the
exact solution; `tests/test_triangular.py`), critical points in 2D (2×2, star + 2×2, 3×3, 3×4 without corners,
4×4 without corners) and in 3D (pair, square, cube, star + cube, compared with Table I of
A. Pelizzola, cond-mat/9910294), symmetry groups, Möbius coefficients, agreement of the kernels,
of the solution methods and of the closed-form 2×2 solution with the iterative one.

## Repository layout

| path | contents |
|---|---|
| `cvm_bulk/lattice.py` | lattice of any dimension: groups, canonical form, Möbius formula, sum rules, types |
| `cvm_bulk/shapes.py` | cluster shapes |
| `cvm_bulk/solver.py` | class `CVM`, `critical_point`, `solve_ok` |
| `cvm_bulk/chain.py` | chains of approximations: `default_trajectory`, `solve_along` |
| `cvm_bulk/plaquette.py` | closed-form solution of the 2×2 approximation |
| `cvm_bulk/kernel.py` | numpy kernel and the wrapper of the compiled library |
| `cvm_bulk/latex.py` | LaTeX output: pictures of clusters, entropy formulas |
| `cvm_bulk/progress.py`, `cvm_bulk/exact.py` | progress output; exact reference values |
| `native/` | kernel sources (Fortran and C) and the build script |
| `examples/`, `tests/` | example scripts with stored output; regression tests |
| `docs/guide/` | user guide (chapters 0–3) |

## Notation

`beta` means βJ (K = J/kT), the field `h` is in units of J, `m` is the magnetization per site
(density of the lattice gas θ = (1 + m)/2). A site is `(row, column)` in 2D and `(x, y, z)` in 3D.
`xi` are the correlation functions ⟨σ…σ⟩ of all subclusters, one per symmetry type; cluster
probabilities are their Hadamard transform. Strips 2×n are taken in one orientation with types
by D4; `symmetrize=True` adds the second orientation and gives a different approximation.

## Changes in 0.4.4

- `cvm_bulk/latex.py`: `cluster_tikz` (picture of one cluster), `entropy_latex` and `entropy_terms` (entropy
  formula with pictures, orientations written out or merged), `PREAMBLE`, `standalone`, `preview`;
  `tests/test_latex.py`.
- `docs/guide/`: user guide, chapters 0–3; `examples/guide/`: isotherm as a loop over points, binodal as a
  loop over isotherms.

## Changes in 0.4.2

- `examples/paper/offcritical_degeneracy/` and `examples/paper/degeneracy_isotherms/`: scripts and data of the
  calculations added to the paper on 8-9 December 2026 (strips away from the critical point, crosses, overlap on the
  simple cubic lattice, timing, region of degeneracy: isotherms by pseudo-arclength continuation, binodal and ends of
  the branch of the isotherm for eight cluster sets, figures of the paper). Each folder has a `README.txt`.
- `examples/run_isotherm_branch.py`: the test that rejects a jump to another branch now compares the unknowns only
  (the given magnetisation is excluded) with a threshold of 0.25 of the predictor step. With the old test the branch
  could pass a narrow fold, so that the threshold of 2×3 depended on the step (1.3122-1.3128 instead of
  1.3120-1.3122). `out_isotherm_branch.txt` is recomputed.
- No change in the library `cvm_bulk` itself.

## Status and limitations

- Nearest-neighbour Ising model with J = 1 on the square, triangular and simple cubic lattices only.
- The closed-form start exists only for the 2×2 approximation on the square lattice.
- `method="full"` needs 8m² bytes for m unknowns: the 2×8 strip in full, the 2×9 strip only
  for symmetric states.
- Docstrings, comments and messages in the code are in Russian.

## Questions

The author is glad to explain any detail privately: karaul@gmail.com.

## Citing

If you use cvm-bulk, please cite the paper:

    E. V. Votyakov, A universal cluster variation solver in the Hadamard basis: controlled accuracy
    for the Ising model in two and three dimensions, arXiv:2612.15298 [cond-mat.stat-mech] (2026).

```bibtex
@misc{Votyakov2026cvm,
  author        = {Votyakov, E. V.},
  title         = {A universal cluster variation solver in the {Hadamard} basis: controlled accuracy
                   for the {Ising} model in two and three dimensions},
  year          = {2026},
  eprint        = {2612.15298},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.stat-mech},
  doi           = {10.48550/arXiv.2612.15298},
  url           = {https://arxiv.org/abs/2612.15298}
}
```

The results in the paper were obtained with version 0.4.2 (tag `v0.4.2`). `CITATION.cff` lists the paper
together with the earlier articles the code builds on.

To cite the software itself:

    E. V. Votyakov, cvm-bulk (software), Zenodo, doi:10.5281/zenodo.25098885.

## License

MIT, see `LICENSE` and `NOTICE`. If you use the code, please cite it as described in [Citing](#citing).
