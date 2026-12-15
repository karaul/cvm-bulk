# 0. Quick start

## Install

    git clone https://github.com/karaul/cvm-bulk.git
    cd cvm-bulk
    pip install -e .
    python native/build.py        # optional: compiled kernel (needs gfortran or gcc)

Python ≥ 3.9 with numpy and scipy. Without the compiled kernel everything runs on numpy, several times
slower. Check which kernel a model uses:

```python
from cvm_bulk import CVM, Lattice, rect
m = CVM([rect(2, 2)], Lattice(2, "D4"), engine="auto")
print(m.kernel.name)             # "native (c)", "native (fortran)" or "numpy"
```

## Critical point and one ordered state

```python
from cvm_bulk import CVM, Lattice, rect, critical_point, exact

sq = Lattice(2, "D4")                              # square lattice, symmetry group D4
for basics in ([rect(2, 2)], [rect(2, 4)]):
    m = CVM(basics, sq, engine="auto", verbose=False)
    beta_c, _ = critical_point(m, 0.35)            # scan from beta J = 0.35 upwards
    r = m.solve(0.46, m0=0.8)                      # ordered state at beta J = 0.46, h = 0
    print(m.n_unknowns, beta_c, r.m, r.beta_f)

print(exact.BETA_C_2D, exact.magnetization_2d(0.46))
```

Output (a hundredth of a second per line with the compiled kernel):

| cluster | unknowns | βJ_c | m at βJ = 0.46 | βf |
|---|---|---|---|---|
| 2×2 | 5 | 0.412258 | 0.835394 | −0.958636 |
| 2×4 | 62 | 0.425464 | 0.820658 | −0.958840 |
| exact | | 0.440687 | 0.814638 | |

The 2×2 approximation is solved in closed form (no iterations); larger clusters by Newton's method.
Units: `beta` is βJ, the field `h` is in units of J, `m` is the magnetization per site; in the lattice-gas
language the density is θ_A = (1 + m)/2 and h = 0 is the coexistence line.

## Next

- what the numbers mean: [chapter 1](01_concepts.md);
- other clusters and lattices: [chapter 2](02_defining_a_model.md);
- fields, fixed magnetization, isotherms, binodal: [chapter 3](03_solving_one_point.md).
