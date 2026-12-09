"""What the natural iteration does at a fixed magnetisation inside the region of degeneracy (square lattice, m = 0).

2x2: the region begins at beta_g J = ln(3)/2 = 0.5493; the points 0.54 (outside) and 0.56 (inside) are taken.
2x6: the region begins at 1.161 beta_c; the point 1.20 beta_c is inside.
The natural iteration of the package (CVM.solve_natural) lowers the free energy at every step.  Inside the region it
does not converge: the smallest probability drifts to zero and the residual of the equations stays finite, while the
change of the free energy per step becomes very small.  Newton's method reports that there is no solution.
Usage: python paper_natural_in_region.py"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from cvm_bulk import CVM, Lattice, rect, solve_ok
from cvm_bulk.solver import Divergence

SQ = Lattice(2, "D4")
CASES = [("2x2", rect(2, 2), 0.54, 0.0, (1000, 99000, 100000)),       # just above the region: a solution exists
         ("2x2", rect(2, 2), 0.56, 0.0, (1000, 99000, 100000)),       # inside
         ("2x6", rect(2, 6), 1.20 * 0.430297, 0.0, (3000, 29000, 30000))]     # top of the region at 1.161 beta_c, m = 0
for name, cl, beta, m, its in CASES:
    M = CVM([cl], SQ, engine="auto", verbose=False); nn = M.pair_types[0]      # strips in one orientation, as in the paper
    q = solve_ok(M, beta, m_fixed=m)
    print(f"{name}, beta J = {beta:.5f}, m = {m}: Newton: " + ("no solution" if q is None else
          f"max|R| = {q.residual:.0e}, theta_AB = {(1 - q.xi[nn]) / 4:.3e}, beta f = {q.beta_f:.10f}"), flush=True)
    prev = None
    for it in its:
        t0 = time.time()
        try:
            r = M.solve_natural(beta, m_fixed=m, tol=1e-10, maxit=it)
        except Divergence as e:
            print(f"   natural iteration, {it} steps: stopped ({e})"); break
        rate = "" if prev is None else f", change of beta f per step since {prev[0]} steps: {(r.beta_f - prev[1]) / (r.iterations - prev[0]):+.1e}"
        print(f"   natural iteration, {r.iterations} steps: converged {r.converged}, max|R| = {r.residual:.1e}, smallest probability {r.min_theta:.1e}, "
              f"theta_AB = {(1 - r.xi[nn]) / 4:.3e}, beta f = {r.beta_f:.10f}{rate} [{time.time() - t0:.0f} s]", flush=True)
        if r.converged: break
        prev = (r.iterations, r.beta_f)
