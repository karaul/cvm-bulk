"""Тождество перекрытий s[A + B] = s[A] + s[B] - s[C], C = overlap(A, B)."""
import numpy as np
import pytest
from cvm_bulk import CVM, Lattice, rect, cross, remove, overlap, solve_ok, box

SQ = Lattice(2, "D4")
rot = lambda cells: [(c[1], -c[0]) for c in cells]


def transfer(src, xi, dst):
    """Корреляторы набора dst из решения xi набора src (все подкластеры dst помещаются в кластеры src)."""
    x = np.zeros(dst.ntypes); x[0] = 1.0; done = np.zeros(dst.ntypes, bool); done[0] = True
    for cells, _ in dst.clusters:
        n = len(cells)
        for s in range(1, 1 << n):
            sub = [cells[k] for k in range(n) if s >> k & 1]; t = dst.type_of(sub)
            if not done[t]:
                x[t] = xi[src.type_of(sub)]; done[t] = True
    assert done.all()
    return x


def test_overlap_sets():
    assert overlap([rect(2, 4)], [rot(rect(2, 4))]) == [sorted(rect(2, 2))]                  # полосы: квадрат 2x2
    assert overlap([rect(3, 4)], [rot(rect(3, 4))]) == [sorted(rect(3, 3))]
    c33 = SQ.symmetrized([remove(rect(3, 3), [(0, 0)])])
    assert [len(c) for c in overlap(SQ.symmetrized([cross(4)]), SQ.symmetrized([rect(3, 3)]))] == [8, 8, 8, 8]   # 3x3 без угла, 4 ориентации
    assert len(overlap(c33, [rect(2, 4)])) == 1 and len(overlap(c33, [rect(2, 4)])[0]) == 6  # 2x3
    assert overlap([box(2, 2, 3)], [[(c[2], c[1], c[0]) for c in box(2, 2, 3)]]) == [sorted(box(2, 2, 2))]       # 3D: куб


@pytest.mark.parametrize("A,B", [([rect(2, 3)], [rot(rect(2, 3))]), (SQ.symmetrized([cross(4)]), SQ.symmetrized([rect(3, 3)]))])
def test_overlap_identity(A, B):
    """F_AB = F_A + F_B - F_C при любых корреляторах; проверяется в решении набора A + B."""
    C = overlap(A, B); K = 0.30
    mk = lambda basics: CVM(basics, SQ, verbose=False)
    mAB, mA, mB, mC = mk(A + B), mk(A), mk(B), mk(C)
    r = solve_ok(mAB, K, verbose=False)
    parts = [m.beta_f(transfer(mAB, r.xi, m), K, 0.0) for m in (mA, mB, mC)]
    assert abs(r.beta_f - parts[0] - parts[1] + parts[2]) < 1e-12


def test_error_rule_two_orientations():
    """Прямоугольник 2x3 в обеих ориентациях: ошибка = 2 * ошибка[2x3] - ошибка[2x2] + остаток второго порядка."""
    fx = -0.7905590710; K = 0.30
    e = lambda basics: (solve_ok(CVM(basics, SQ, verbose=False), K, verbose=False).beta_f - fx) * 1e6
    both, one, sq = e([rect(2, 3), rot(rect(2, 3))]), e([rect(2, 3)]), e([rect(2, 2)])
    assert abs(one - 11.6475) < 1e-3 and abs(sq - 93.826) < 1e-2 and abs(both + 77.280) < 1e-2
    assert both < 2 * one - sq < 0                                   # остаток отрицателен: перекрытие грубое
