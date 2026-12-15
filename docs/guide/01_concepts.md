# 1. Concepts in one page

**Basic cluster.** The cluster variation method (CVM) approximates the entropy of the lattice by the
entropies of a few finite clusters. You choose the *basic clusters* (for example the square 2×2, the
strip 2×4, a star); the package finds all their overlaps and the Möbius (Kikuchi) coefficients a_α with
which each overlap enters, s = Σ a_α S_α. `CVM.entropy_formula()` prints this sum; the LaTeX version with
pictures is in [chapter 2](02_defining_a_model.md#latex-output).

**Correlation functions ξ.** The unknowns are the correlation functions ⟨σ…σ⟩ of all subclusters of the
basic clusters, one per *type*: subclusters that the symmetry group of the lattice maps onto each other share
one ξ. ξ₀ = 1 and ξ₁ = m are fixed or given; the rest are solved for. `model.n_unknowns` is their number
(5 for 2×2, 62 for 2×4, 788 734 for the strip 2×11). Cluster probabilities are the Hadamard transform of
ξ, so consistency of overlapping clusters holds by construction.

**Equations.** Equilibrium means that the net effective field of every type equals the bare interaction
(Δη_ν = −βv_ν, Sec. 5 of the paper). The equations are solved by Newton's method; a solution is a stationary
point of the CVM free energy, which is also a fixed point of generalised belief propagation with the same
regions.

**Accuracy is controlled by the cluster.** A larger basic cluster gives a better approximation. Along a
chain of clusters (strips 2×n, rectangles m×n) the results converge to the exact ones; the size of the
cluster acts as a finite-size scaling variable (chapter 7, Sec. 8 of the paper).

**Orientations matter.** An elongated cluster is taken in *one* orientation (the types are still classified
with the full group). Taking a rectangle together with its rotated copy (`symmetrize=True`) is a different,
worse approximation (Sec. 13 of the paper).

**Inside the binodal.** At a fixed density inside the coexistence region the solution of the approximation
is a mixture of "cluster in the dense phase" and "cluster in the dilute phase". Below a temperature T_g the
solution at a given density is lost, in one of two ways: at a *fold* (two solutions merge, the Jacobian
becomes singular) or at an *edge* (some cluster probabilities reach zero at a finite distance and a finite
field). Message passing does not converge there; this is the physics of the approximation, not a numerical
failure (Secs. 14–15 of the paper and [chapter 3](03_solving_one_point.md#loops-over-points-isotherm-and-binodal)).
