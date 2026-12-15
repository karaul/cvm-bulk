# cvm-bulk user guide

How to compute your own problem with the package. The README of the repository is the one-page overview,
the paper ([arXiv:2612.15298](https://arxiv.org/abs/2612.15298)) explains the method; this guide answers
"what do I type". The reader knows the Ising model, does not need to know the cluster variation method, and
wants a critical point, an isotherm and correlation functions within ten minutes.

| Chapter | Contents | Status |
|---|---|---|
| [0. Quick start](00_quick_start.md) | install, compiled kernel, critical point of 2×2 and 2×4, one ordered state | ready |
| [1. Concepts in one page](01_concepts.md) | basic cluster, types, correlation functions ξ, number of unknowns, fold and edge | ready |
| [2. Defining a model](02_defining_a_model.md) | lattices, shapes, orientations, entropy formula, LaTeX output | ready |
| [3. Solving one state point](03_solving_one_point.md) | `solve`, its result, failures; loops over points: isotherm and binodal | ready |
| 4. Critical point | `critical_point`, step, pitfalls | planned |
| 5. Ordered phase and starting points | chain `solve_along`, plaquette spread, cold start, walk along the isotherm | planned (see README) |
| 6. Choosing clusters | rule of orientations, tested sets with accuracy and cost | planned |
| 7. Controlled accuracy | growing the cluster, extrapolation in 1/n | planned |
| 8–13 | methods and performance, large runs, inside the binodal, recipes, API, troubleshooting | planned |

Examples used in chapters 0–3 are in [`examples/guide/`](../../examples/guide); each runs in seconds.
