"""LaTeX output: pictures of clusters and entropy formulas (cvm_bulk.latex)."""
from cvm_bulk import CVM, Lattice, rect, triangle, box, cluster_tikz, entropy_latex, entropy_terms
from cvm_bulk.latex import standalone


def test_cluster_pictures():
    assert cluster_tikz(rect(2, 3)) == r"\sqcluster{0/0,0/1,1/0,1/1,2/0,2/1}"      # horizontal strip
    assert cluster_tikz([(0, 0), (1, 1)]) == r"\sqdiag{0/0,1/1}"                      # diagonal pair
    assert cluster_tikz(triangle(), kind="triangular") == r"\tricluster{0/0,1/0,1/1}"
    assert cluster_tikz(box(2, 2, 2)).startswith(r"\cubcluster{0/0/0,")
    assert cluster_tikz([(3, 4)]) == r"\bullet"
    assert cluster_tikz(rect(2, 2), scale=0.2) == r"\sqcluster[0.2]{0/0,0/1,1/0,1/1}"


def test_entropy_explicit_orientations():
    sq = Lattice(2, "D4")
    one = CVM([rect(2, 3)], sq, verbose=False)
    assert [a for a, _ in entropy_terms(one)] == [1, -1, -1, 1]
    both = CVM([rect(2, 4)], sq, symmetrize=True, verbose=False)
    terms = entropy_terms(both)                          # explicit by default: two orientations
    assert len(terms) == 12 and sum(a for a, _ in terms) == 0
    merged = entropy_terms(both, explicit=False)         # coefficients summed over orientations
    assert sorted(a for a, _ in merged) == sorted([2, -2, -2, -1, 2, 2, -1])
    s = entropy_latex(both, label=r"$2\times4+4\times2$")
    assert s.startswith(r"\text{$2\times4+4\times2$:}\quad & S\bigl[") and s.endswith(r"-S[\bullet] \\[4pt]")
    assert r"\begin{align*}" in standalone(s, math=True)
