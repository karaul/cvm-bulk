# 3. Solving one state point

```python
from cvm_bulk import CVM, Lattice, rect
m = CVM([rect(2, 3)], Lattice(2, "D4"), engine="auto", verbose=False)

r = m.solve(0.40)                    # beta J = 0.40, h = 0: here the disordered state, m = 0
r = m.solve(0.40, h=0.05)            # in a field (units of J): m = 0.6122
r = m.solve(0.46, m0=0.8)            # ordered branch below the critical temperature
r = m.solve(0.43, m_fixed=1e-4)      # fixed magnetization; r.h is the field that produces it
r = m.solve(0.46, xi0=prev.xi)       # start from a previous solution (any neighbouring point)
```

## The result

| field | meaning |
|---|---|
| `r.m`, `r.h`, `r.beta_f` | magnetization, field, free energy βf per site |
| `r.xi` | correlation functions by type (`r.xi[0] = 1`, `r.xi[1] = m`) |
| `r.residual`, `r.converged` | largest residual of the equations, convergence flag |
| `r.iterations`, `r.n_cg` | Newton iterations, conjugate-gradient passes |
| `r.min_theta` | smallest cluster probability met during the solution |
| `r.info` | how the run started; for `method="full"` also `positive_definite` (minimum or saddle) |

Accept a point when `r.converged` and `r.residual` is small (below 1e-8 is a safe rule). A smallest
probability `r.min_theta` near the rounding level (1e-13 and less) means that the state is at the boundary of
the domain of probabilities, see chapter 1.

## When there is no solution

`solve` raises `Divergence` when the iterations fail; `solve_ok(model, beta, ...)` returns `None` instead,
and also rejects a converged point whose residual is above `res_ok` (1e-8). Limit the work on a point that
may have no solution with `max_passes`:

```python
from cvm_bulk import solve_ok
r = solve_ok(m, 0.60, m_fixed=0.3, xi0=prev.xi, max_passes=2000)
if r is None:
    ...                              # no solution here, or not from this starting point
```

Inside the binodal a missing solution is a property of the approximation and not of the solver (chapter 1):
whether a point is found depends on the path by which it is approached.

## Methods

`method="newton"` (default, matrix-free Newton–Krylov), `"full"` (assembled Jacobian, tells a minimum from a
saddle), `"natural"` (natural iteration, for comparison). See the README, section "Solution methods".

## Loops over points: isotherm and binodal

Everything larger than one point is a loop over `solve` with the previous solution as the next start.
Two examples for small clusters, each runs in about a second:

**Isotherm, a loop over points** ([`examples/guide/isotherm_points.py`](../../examples/guide/isotherm_points.py)).
At fixed β the magnetization is fixed point by point, `solve(beta, m_fixed=m, xi0=guess)`, starting on the
binodal and moving into the coexistence region; the start of each point is the secant extrapolation of the
two previous ones, and a failed step is halved. The script prints h(θ_A), the spinodal and either "complete"
or the place where the solution is lost.

    python examples/guide/isotherm_points.py 2x3 1.20     # complete van der Waals loop
    python examples/guide/isotherm_points.py 2x2 1.40     # lost at theta_A = 0.8385 (theta_AB = 0)
    python examples/guide/isotherm_points.py 2x4 1.25     # lost at theta_A = 0.9368 (fold)

**Binodal, a loop over isotherms** ([`examples/guide/binodal_isotherms.py`](../../examples/guide/binodal_isotherms.py)).
For each temperature the branch of the isotherm that starts from the dense phase is followed in the field
down to h = 0 by `field_walk(model, beta)`; its end is the binodal, θ_A = (1 + m)/2 and 1 − θ_A. The walks
share their path in β, so each new temperature costs only its path in the field. The exact spontaneous
magnetization is printed alongside.

    python examples/guide/binodal_isotherms.py            # 2x2, 2x3, 2x4
    python examples/guide/binodal_isotherms.py 3x3

At βJ = 1.20 β_c the binodal is θ_A = 0.95333 (2×2), 0.95906 (2×3), 0.96197 (2×4).
