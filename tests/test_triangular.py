"""Треугольная решетка (z = 6): геометрия и первые физические проверки. Запуск: pytest -q"""
import math, os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import (CVM, Lattice, box, rect, triangle, tri, disk, hexagon, to_tikz, critical_point, solve_ok, find_library,
                      planar_group, norm, exact)
from cvm_bulk.lattice import apply, signed_permutations, _group, _as_matrix, _compose, ring_units

ENGINES = ["numpy"] + (["native"] if find_library() else [])
TR, SQ = Lattice(2, "D6", kind="triangular"), Lattice(2, "D4")
D6_LIST = [  # повороты на 0, 60, ..., 300 градусов, затем отражения: образ узла (x, y)
    lambda x, y: (x, y), lambda x, y: (x - y, x), lambda x, y: (-y, x - y), lambda x, y: (-x, -y),
    lambda x, y: (y - x, -x), lambda x, y: (y, y - x),
    lambda x, y: (x - y, -y), lambda x, y: (x, x - y), lambda x, y: (y, x), lambda x, y: (y - x, y),
    lambda x, y: (-x, y - x), lambda x, y: (-y, -x)]


def test_group_d6():
    ops = TR.ops
    assert len(ops) == 12 and len(set(ops)) == 12
    assert {_compose(a, b) for a in ops for b in ops} == set(ops)                 # замкнутость
    pts = [(1, 0), (0, 1), (2, 5), (-3, 4), (7, 0), (8, 3)]
    for op, f in zip(ops, D6_LIST):                                               # список из документа, тот же порядок
        assert all(apply(op, p) == f(*p) for p in pts)
    assert all(norm(apply(op, p), "triangular") == norm(p, "triangular") for op in ops for p in pts)
    units = set(ring_units(-1))
    assert units == {(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)}          # шесть соседей узла
    assert all({apply(op, u) for u in units} == units for op in ops)              # связи переходят в связи
    # независимое построение: тройки (x - y, y, -x) с нулевой суммой и знаковые перестановки с общим знаком
    ops3 = [op for op in signed_permutations(3) if op[0][1] == op[1][1] == op[2][1]]
    def via3(op, c):
        a, b, cc = apply(op, (c[0] - c[1], c[1], -c[0]))
        assert a + b + cc == 0
        return (-cc, b)
    assert {tuple(via3(op, p) for p in pts) for op in ops3} == {tuple(apply(op, p) for p in pts) for op in ops}
    # тот же генератор при t = 0 дает группу квадрата
    assert set(planar_group(0)) == {_as_matrix(op, 2) for op in _group(2, "D4")}
    assert [len(Lattice(2, g, kind="triangular").ops) for g in ("D6", "C6", "C2", "C1")] == [12, 6, 2, 1]
    assert norm((7, 0), "triangular") == norm((8, 3), "triangular") == 49         # равные расстояния, разные типы
    assert TR.canonical([(0, 0), (7, 0)]) != TR.canonical([(0, 0), (8, 3)])
    with pytest.raises(ValueError):
        Lattice(2, "D6")                                                          # вид решетки задается явно
    with pytest.raises(ValueError):
        Lattice(3, kind="triangular")
    assert SQ.kind == "hypercubic" and SQ.is_square and not TR.is_square and TR.coordination == 6


def test_shapes_and_moebius():
    assert [len(TR.images(c)) for c in (triangle(), box(2, 1), box(2, 2), rect(2, 3), rect(2, 4), hexagon())] == [2, 3, 3, 6, 6, 1]
    assert [len(disk(N)) for N in (1, 3, 4)] == [7, 13, 19] and tri(2) == sorted(triangle()) and len(tri(3)) == 6
    assert to_tikz(triangle()) == r"\tricluster{0/0,1/0,1/1}"
    cls = lambda b: [(len(c), a, n) for c, a, n, _ in TR.classes(TR.symmetrized(b))]
    assert cls([triangle()]) == [(3, 1, 2), (2, -1, 3), (1, 1, 1)]                # 2 S_тр - 3 S_св + S_уз
    assert cls([box(2, 1)]) == [(2, 1, 3), (1, -5, 1)]                            # приближение Бете, z = 6
    assert cls([box(2, 2)]) == [(4, 1, 3), (3, -2, 2), (1, 1, 1)]
    assert cls([hexagon()]) == [(7, 1, 1), (4, -1, 3), (3, 1, 2)]
    for b in ([triangle()], [box(2, 2)], [hexagon()], [rect(2, 3)], [tri(3)]):
        r = TR.sum_rules(TR.symmetrized(b))
        assert r["got"] == (1, 3, 2) and r["ok"] and r["plaquettes_counted"]
    assert TR.sum_rules(TR.symmetrized([box(2, 1)]))["got"] == (1, 3, 0)
    assert not TR.is_invariant([triangle()]) and TR.is_invariant(TR.symmetrized([triangle()]))


CASES = [  # базисный кластер, число неизвестных, (beta J)_c
    ([box(2, 1)], 2, 0.5 * math.log(1.5)),            # Бете
    ([triangle()], 3, 0.5 * math.log(5.0 / 3.0)),     # треугольник: a_c = 3/5
    ([box(2, 2)], 6, 0.5 * math.log(5.0 / 3.0)),      # ромб: совпадает с треугольником
    ([hexagon()], 22, 0.263500586),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("basics,unknowns,bc", CASES)
def test_triangular_lattice(engine, basics, unknowns, bc):
    m = CVM(basics, TR, symmetrize=True, engine=engine, verbose=False)
    assert m.n_unknowns == unknowns and m.pair_types == [2, 2, 2]
    got, _ = critical_point(m, 0.15)
    assert abs(got - bc) < 2e-9
    assert got < exact.BETA_C_TRIANGULAR


def _triangle_state(a, g, z=6):
    """Формулы алгебраического решения для треугольника (cvm-plaquette, кольцо из трех узлов)."""
    A = 1 - a * g; B = 1 - a / g; P = A * B; S = A + B
    kappa = math.sqrt(P / (1 - S)); p = kappa / A; q = kappa / B
    W = 2 + a * g * p * p + (a / g) * q * q
    y_ab = 1 / W; y_aa = a * g * p * p / W; y_bb = (a / g) * q * q / W
    return y_aa - y_bb, 0.5 * math.log((y_aa + y_ab) / (y_bb + y_ab)) - 0.5 * z * math.log(g), 1 - 4 * y_ab


@pytest.mark.parametrize("engine", ENGINES)
def test_triangle_against_algebra(engine):
    m = CVM([triangle()], TR, symmetrize=True, engine=engine, verbose=False)
    mr = CVM([box(2, 2)], TR, symmetrize=True, engine=engine, verbose=False)
    for beta in (0.15, 0.25, 0.30, 0.33):
        a = math.exp(-2 * beta)
        for g in (1.0, 1.02, 1.3, 0.8):
            mm, bh, nn = _triangle_state(a, g)
            r = m.solve(beta, m_fixed=mm)
            assert abs(beta * r.h - bh) < 1e-9 and abs(r.xi[2] - nn) < 1e-9
            rr = mr.solve(beta, m_fixed=mm)                         # ромб дает то же состояние
            assert abs(rr.h - r.h) < 1e-8 and abs(rr.beta_f - r.beta_f) < 1e-11
    assert solve_ok(m, 0.345) is not None and solve_ok(m, 0.348) is None      # beta_g = ln(2)/2 = 0.346574
    assert not mr.is_plaquette and mr.solve(0.2).info["start"] == "cold"


@pytest.mark.parametrize("engine", ENGINES)
def test_triangle_algebraic_start(engine):
    """Алгебраическое решение треугольника вместо холодного старта; разложение по треугольникам большого кластера;
    цепочка треугольник -> ромб 3x3."""
    from cvm_bulk import plaquette, solve_along, default_trajectory, Divergence
    m = CVM([triangle()], TR, symmetrize=True, engine=engine, verbose=False)
    assert m.is_plaquette and abs(plaquette.beta_c(6) - critical_point(m, 0.15)[0]) < 1e-9
    assert abs(plaquette.beta_c(6) - 0.5 * math.log(5 / 3)) < 1e-15 and abs(plaquette.beta_g(6) - 0.5 * math.log(2)) < 1e-15
    for beta, kw in ((0.20, {}), (0.30, {"m0": 0.9}), (0.30, {"m0": -0.9}), (0.24, {"h": 0.05}), (0.32, {"h": -0.002, "m0": 0.9}),
                     (0.27, {"m_fixed": 1e-4}), (0.33, {"m_fixed": -0.6})):
        a = m.solve(beta, **kw); b = m.solve(beta, start="cold", **kw)
        assert a.info["start"] == "algebraic" and b.info["start"] == "cold" and a.iterations == 0 and b.iterations > 0
        assert np.abs(a.xi - b.xi).max() < 1e-9 and abs(a.h - b.h) < 1e-9 and abs(a.beta_f - b.beta_f) < 1e-12
    assert m.initial_state(0.36)[1] == "cold"                     # при beta > beta_g симметричного решения нет
    with pytest.raises(Divergence):
        m.solve(0.36, start="plaquette")
    assert default_trajectory([box(4, 4)], TR) == [[list(t) for t in ([(0, 0), (1, 0), (1, 1)], [(0, 0), (0, 1), (1, 1)])],
                                                   [box(3, 3)], [box(4, 4)]]
    assert len(default_trajectory([box(4, 4)])) == 5 and default_trajectory([box(4, 4)])[0] == [box(2, 2)]   # квадратная
    assert default_trajectory([box(2, 2)], TR)[-1] == [box(2, 2)] and default_trajectory([hexagon()], TR) is None
    m3 = CVM([box(3, 3)], TR, symmetrize=True, engine=engine, verbose=False)
    cold = None
    for h in (0.3, 0.1, 0.03, 0.0):
        cold = m3.solve(0.30, h=h, m0=0.9, start="cold", xi0=None if cold is None else cold.xi)
    p = m3.solve(0.30, m0=0.9, start="plaquette")
    assert p.info["start"] == "plaquette" and np.abs(p.xi - cold.xi).max() < 1e-8
    out = solve_along(TR, 0.30, basics=[box(3, 3)], engine=engine, symmetrize=True, verbose=False)
    assert len(out) == 2 and out[0][1].info["start"] == "algebraic" and out[0][1].iterations == 0
    assert np.abs(out[-1][1].xi - cold.xi).max() < 1e-8
    hx = solve_along(TR, 0.30, basics=[hexagon()], engine=engine, symmetrize=True, verbose=False)   # цепочки нет: разложение
    assert len(hx) == 1 and hx[0][1].info["start"] == "plaquette" and abs(hx[0][1].m - 0.87108166) < 1e-7


def test_fast_tables_triangular():
    for b in ([box(2, 2)], [hexagon()], [rect(2, 4)]):
        fast = CVM(b, TR, symmetrize=True, verbose=False); slow = CVM(b, TR, symmetrize=True, verbose=False, fast_tables=False)
        assert fast.grid and slow.grid is None
        assert np.array_equal(fast.tables.tab, slow.tables.tab) and np.array_equal(fast.size, slow.size)
    assert CVM([rect(2, 4)], TR, symmetrize=True, verbose=False).grid == 5      # образ при повороте на 60: n + 1 узлов
    assert CVM([rect(2, 8)], SQ, verbose=False).grid == 8


@pytest.mark.parametrize("engine", ENGINES)
def test_isotherm_walk(engine):
    """Ход вдоль изотермы от чистой фазы: то же упорядоченное решение, что другими стартами; обе ветви; поле;
    ветвь, которая до h = 0 не доходит (tri(3)); квадратная решетка."""
    from cvm_bulk import field_walk, solve_along, Divergence
    m3 = CVM([box(3, 3)], TR, symmetrize=True, engine=engine, verbose=False)
    ref = m3.solve(0.30, m0=0.9, start="plaquette")
    w = field_walk(m3, 0.30)
    assert w.reached and w.h_end == 0.0 and w.points[0][0] == 0.5 and abs(w.result.m - 0.86962092) < 1e-7
    assert np.abs(w.result.xi - ref.xi).max() < 1e-7 and all(a[1].m > b[1].m for a, b in zip(w.points, w.points[1:]))
    r = m3.solve(0.30, m0=0.9, start="isotherm")
    assert r.info["start"] == "isotherm" and r.info["isotherm"][-1][0] == 0.0 and np.abs(r.xi - ref.xi).max() < 1e-8
    assert abs(m3.solve(0.30, m0=-0.9, start="isotherm").m + ref.m) < 1e-8          # другая ветвь
    f = m3.solve(0.30, h=0.05, start="isotherm"); g = m3.solve(0.30, h=0.05, xi0=ref.xi)
    assert abs(f.m - g.m) < 1e-8 and f.info["isotherm"][-1][0] == 0.05
    assert abs(field_walk(m3, 0.35).result.m - 0.95249685) < 1e-7                    # путь по beta продолжен из кэша
    out = solve_along(TR, 0.30, basics=[box(3, 3)], engine=engine, symmetrize=True, verbose=False, start="isotherm")
    assert len(out) == 1 and out[0][1].info["start"] == "isotherm" and abs(out[0][1].m - ref.m) < 1e-8
    with pytest.raises(ValueError):
        m3.solve(0.30, start="isotherm")                                            # ветвь не задана
    with pytest.raises(ValueError):
        m3.solve(0.30, m_fixed=0.5, start="isotherm")
    if engine != ENGINES[-1]:
        return                                                                      # дальше долгое: только на быстром ядре
    t3 = CVM([tri(3)], TR, symmetrize=True, engine=engine, verbose=False)            # ветвь обрывается в поле
    w = field_walk(t3, 0.26)
    assert not w.reached and 0.3 < w.h_end < 0.45 and w.result.m > 0.8
    with pytest.raises(Divergence):
        t3.solve(0.26, m0=0.9, start="isotherm")
    sq = CVM([rect(3, 3)], SQ, engine=engine, verbose=False)
    a = sq.solve(0.46, m0=0.9, start="isotherm"); b = sq.solve(0.46, m0=0.9, start="plaquette")
    assert abs(a.m - b.m) < 1e-8 and abs(a.beta_f - b.beta_f) < 1e-11


@pytest.mark.parametrize("engine", ENGINES)
def test_single_orientation_clusters(engine):
    """Вытянутые кластеры и большие треугольники в одной ориентации (группы C2 и D3): формулы энтропии,
    критические точки, цепочки от алгебраического решения треугольника."""
    from cvm_bulk import solve_along, default_trajectory, field_walk
    T2, T3 = Lattice(2, "C2", kind="triangular"), Lattice(2, "D3", kind="triangular")
    assert len(T3.ops) == 6 and len(T3.images(tri(4))) == 1 and len(TR.images(tri(4))) == 2 and len(T2.images(rect(2, 5))) == 1
    cls = lambda lat, b: [(len(c), a, n) for c, a, n, _ in lat.classes(b)]
    for n in (3, 4, 5, 6):                                   # S[tri(n)] - 2 S[tri(n-1)] + S[tri(n-2)]
        k = lambda j: j * (j + 1) // 2
        assert cls(T3, [tri(n)]) == [(k(n), 1, 1), (k(n - 1), -2, 1), (k(n - 2), 1, 1)] and T3.sum_rules([tri(n)])["got"] == (1, 3, 2)
    assert cls(T3, [tri(2)]) == [(3, 1, 1), (1, -2, 1)] and T3.sum_rules([tri(2)])["got"] == (1, 3, 1)   # кактус Хусими
    assert cls(T2, [rect(2, 5)]) == [(10, 1, 1), (8, -1, 1), (5, -1, 1), (4, 1, 1)]       # формула полосы
    t = 0.2087121525                                          # t^3 - 4 t^2 - 4 t + 1 = 0
    assert abs(critical_point(CVM([tri(2)], T3, engine=engine, verbose=False), 0.15)[0] - math.atanh(t)) < 1e-8
    for lat, b, bc in ((T3, [tri(3)], 0.5 * math.log(5 / 3)), (T3, [tri(4)], 0.264107), (T2, [rect(2, 3)], 0.261911), (T2, [rect(2, 4)], 0.265165)):
        assert abs(critical_point(CVM(b, lat, engine=engine, verbose=False), 0.20)[0] - bc) < 1e-6
    tw = [[(0, 0), (1, 0), (1, 1)], [(0, 0), (0, 1), (1, 1)]]
    assert default_trajectory([tri(5)], T3) == [tw, [tri(4)], [tri(5)]] and default_trajectory([tri(3)], T3) == [tw, [tri(3)]]
    assert default_trajectory([tri(2)], T3) is None
    assert default_trajectory([rect(2, 5)], T2) == [tw, [rect(2, 3)], [rect(2, 4)], [rect(2, 5)]]
    assert default_trajectory([rect(3, 4)], T2) == [tw, [box(3, 3)], [rect(3, 4)]]
    assert default_trajectory([box(4, 4)], TR) == [tw, [box(3, 3)], [box(4, 4)]]            # все ориентации: прежняя цепочка
    for lat in (T2, T3):                                      # первый уровень точен и при пониженной группе
        m = CVM(tw, lat, engine=engine, verbose=False); a = m.solve(0.30, m0=0.9)
        assert m.is_plaquette and a.iterations == 0 and abs(a.m - 0.87619896) < 1e-7
        assert np.abs(m.kernel.forward(a.xi, m.bare(0.30, 0.0))[1][1:]).max() < 1e-12
    for lat, b, mm in ((T3, [tri(4)], 0.87084418), (T2, [rect(2, 5)], 0.86993230), (T2, [rect(3, 4)], 0.86987608)):
        out = solve_along(lat, 0.30, basics=b, engine=engine, verbose=False)
        assert out[0][1].info["start"] == "algebraic" and abs(out[-1][1].m - mm) < 1e-7
    if engine == ENGINES[-1]:
        w = field_walk(CVM([tri(4)], T3, engine=engine, verbose=False), 0.30)
        assert w.reached and abs(w.result.m - 0.87084418) < 1e-7


@pytest.mark.parametrize("engine", ENGINES)
def test_no_false_convergence(engine):
    """Точка без найденного решения не должна возвращаться как сошедшаяся: допуск "шума округления"
    ограничен сверху (раньше hexagon() при beta = 0.40 давал converged=True с невязкой около 10)."""
    from cvm_bulk import Divergence
    m = CVM([hexagon()], TR, engine=engine)
    try:
        r = m.solve(0.40, verbose=False)
    except Divergence:
        return
    assert r.residual < 1e-6
