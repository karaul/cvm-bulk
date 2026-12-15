"""Isotherm inside and outside the binodal, point by point at fixed magnetization.

The isotherm h(theta_A) at a given temperature is built as a loop over state points: at each point the
magnetization m = 2 theta_A - 1 is fixed (`m_fixed`) and the solver returns the field h that produces it.
The loop starts on the binodal, reached by `field_walk` (the branch from the dense phase followed in the
field down to h = 0), and goes into the binodal. The previous solution, extrapolated linearly (secant
predictor), is the starting point of the next one; a step that fails is halved. Only the half 1/2 <= theta_A < 1 is computed: by symmetry
h(1 - theta_A) = -h(theta_A).

Below the critical temperature the isotherm has a van der Waals loop: from h = 0 at the binodal the field
goes to an extremum at the spinodal and returns to h = 0 at theta_A = 1/2. Below the temperature T_g of the
region of degeneracy (Sec. "The region of degeneracy" of arXiv:2612.15298) the loop is cut: the loop stops at
the point where the solution is lost, and the script reports it.

    python isotherm_points.py                    # 2x3 at beta = 1.20 beta_c
    python isotherm_points.py 2x2 1.10           # cluster (2x2, 2x3, 2x4, 3x3) and beta/beta_c
Runs in a few seconds for 2x2-2x4 (compiled kernel) or about ten times longer on numpy.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np
from cvm_bulk import CVM, Lattice, rect, critical_point, solve_ok, field_walk

name = sys.argv[1] if len(sys.argv) > 1 else "2x3"
ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 1.20
a, b = (int(x) for x in name.split("x"))
model = CVM([rect(a, b)], Lattice(2, "D4"), engine="auto", verbose=False)

beta_c, _ = critical_point(model, 0.35)           # critical point of this approximation
beta = ratio * beta_c
print(f"{name}: beta_c J = {beta_c:.6f}; isotherm at beta J = {beta:.6f} ({ratio} beta_c)")

# start on the binodal: the branch from the dense phase, walked in the field down to h = 0 (field_walk),
# then the loop over points goes on at fixed magnetization into the binodal
walk = field_walk(model, beta)
r = walk.result
m, dm, dm_min, m_end = r.m, 0.01, 1e-5, 5e-3       # stop just short of m = 0
print(f"binodal from field_walk: theta_A = {(1 + m) / 2:.5f} (h = 0)")
points = [(m, r)]
while m > m_end and dm > dm_min:
    m_new = max(m - dm, m_end)
    guess = r.xi
    if len(points) > 1:                           # secant predictor in m
        (m1, r1), (m2, r2) = points[-2], points[-1]
        guess = r2.xi + (r2.xi - r1.xi) * (m_new - m2) / (m2 - m1)
    q = solve_ok(model, beta, m_fixed=m_new, xi0=guess)
    if q is None:                                 # no solution here: halve the step
        dm /= 2
        continue
    m, r = m_new, q
    points.append((m, r))
    dm = min(0.01, dm * 1.5)

print(f"{'theta_A':>9} {'h/J':>11} {'beta f':>12}")
for m, r in points[::max(1, len(points) // 40)]:
    print(f"{(1 + m) / 2:9.5f} {r.h:+11.6f} {r.beta_f:12.8f}")

th = np.array([(1 + m) / 2 for m, _ in points]); h = np.array([r.h for _, r in points])
if h.min() < 0:
    print(f"spinodal (minimum of h): theta_A = {th[h.argmin()]:.5f}, h/J = {h.min():+.6f}")
if m > m_end:
    print(f"the solution at fixed m is lost at theta_A = {(1 + m) / 2:.5f} (a fold or an edge): below T_g of {name}")
else:
    print("the isotherm reaches theta_A = 1/2 (h = 0 there by symmetry): it is complete (above T_g)")
