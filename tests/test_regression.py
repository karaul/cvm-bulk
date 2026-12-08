"""Регрессия: значения, полученные прежними раздельными программами для 2D и 3D. Запуск: pytest -q"""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cvm_bulk import CVM, Lattice, box, rect, star, cross, remove, from_ascii, critical_point, solve_ok, find_library, moebius

ENGINES = ["numpy"] + (["native"] if find_library() else [])
SQ, CU = Lattice(2, "D4"), Lattice(3, "Oh")
K8 = remove(rect(3, 4), [(0, 0), (0, 3), (2, 0), (2, 3)])

CASES_2D = [  # базисные кластеры, число неизвестных, (beta J)_c
    ([rect(2, 2)], 5, 0.412258),
    ([star(2), rect(2, 2)], 11, 0.419035),
    ([rect(3, 3)], 85, 0.426203),
    ([K8, [(c, r) for r, c in K8]], 63, 0.426165),
    ([cross(4)], 515, 0.429561),
]
CASES_3D = [  # базисные кластеры (до симметризации), K_c; сверено с табл. I в cond-mat/9910294
    ([box(2, 1, 1)], 0.202733), ([box(2, 2, 1)], 0.216932), ([box(2, 2, 2)], 0.218294),
    ([star(3), box(2, 2, 2)], 0.218638),
]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("basics,unknowns,bc", CASES_2D)
def test_square_lattice(engine, basics, unknowns, bc):
    m = CVM(basics, SQ, engine=engine)
    assert m.n_unknowns == unknowns
    assert SQ.sum_rules(basics)["ok"]
    got, _ = critical_point(m, 0.30)
    assert abs(got - bc) < 2e-6


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("basics,kc", CASES_3D)
def test_cubic_lattice(engine, basics, kc):
    m = CVM(basics, CU, engine=engine, symmetrize=True)
    assert CU.sum_rules(m.basics)["ok"]
    got, _ = critical_point(m, 0.15, step=0.005)
    assert abs(got - kc) < 2e-6


@pytest.mark.parametrize("engine", ENGINES)
def test_points(engine):
    m = CVM([cross(4)], SQ, engine=engine)
    assert abs(m.solve(0.30).beta_f - (-0.7905589503)) < 2e-10
    r = m.solve(0.30, h=0.2 / 0.30, m0=0.5)
    assert abs(r.m - 0.73500625) < 2e-8 and abs(r.beta_f - (-0.8863723904)) < 2e-10


@pytest.mark.parametrize("engine", ENGINES)
def test_star_alone_has_no_critical_point(engine):
    bc, info = critical_point(CVM([star(2)], SQ, engine=engine), 0.10, step=0.01)
    assert bc is None and 0.23 <= info[2] <= 0.25           # ветвь теряется у beta J = 0.2357
    bc, info = critical_point(CVM([star(3)], CU, engine=engine), 0.02, step=0.005)
    assert bc is None and 0.139 <= info[2] <= 0.146


def test_moebius_18_point():
    lat = Lattice(3, "D4h")
    got = {len(c): (n, a) for c, a, n, _ in lat.classes([box(3, 3, 2)])}
    assert got == {18: (1, 1), 12: (2, -1), 9: (1, -1), 8: (1, 1), 6: (2, 1), 4: (1, -1)}   # формула (2) статьи


def test_groups_and_shapes():
    assert [len(Lattice(2, g).ops) for g in ("D4", "D2", "D2d", "C1")] == [8, 4, 4, 1]
    assert [len(Lattice(3, g).ops) for g in ("Oh", "D4h", "C1")] == [48, 16, 1]
    k14 = remove(rect(4, 4), [(0, 0), (3, 3)])
    assert Lattice(2, "D2d").is_invariant([k14]) and not SQ.is_invariant([k14])
    assert len(SQ.symmetrized([k14])) == 2 and len(CU.symmetrized([box(3, 3, 2)])) == 3
    assert sorted(from_ascii(".o.\nooo\n.o.")) == sorted(star(2))
    assert sum(a * len(S) for S, a in moebius([star(2)]).items()) == 1


@pytest.mark.skipif(len(ENGINES) < 2, reason="библиотека ядра не собрана")
def test_engines_agree():
    a = CVM([cross(4)], SQ, engine="numpy"); b = CVM([cross(4)], SQ, engine="native")
    ra = a.solve(0.45, h=0.02, m0=0.8); rb = b.solve(0.45, h=0.02, m0=0.8)
    assert np.abs(ra.xi - rb.xi).max() < 1e-9 and abs(ra.beta_f - rb.beta_f) < 1e-11
    th, G, F, mn = a.kernel.forward(ra.xi, a.bare(0.45, 0.02))
    v = np.random.default_rng(1).standard_normal(a.ntypes)
    for op in ("jvp", "back"):
        x, y = getattr(a.kernel, op)(th, v), getattr(b.kernel, op)(th, v)
        assert np.abs(x - y).max() <= 1e-9 * (1 + np.abs(x).max())


def test_fast_tables_equal_reference():
    k14 = remove(rect(4, 4), [(0, 0), (3, 3)])
    for basics, lat in [([cross(4)], SQ), ([k14], Lattice(2, "D2d")), (SQ.symmetrized([K8]), SQ),
                        (CU.symmetrized([star(3), box(2, 2, 2)]), CU), ([box(3, 2, 2)], Lattice(3, "D4h"))]:
        fast = CVM(basics, lat); slow = CVM(basics, lat, fast_tables=False)
        assert fast.grid and slow.grid is None
        assert np.array_equal(fast.tables.tab, slow.tables.tab) and np.array_equal(fast.size, slow.size)
        assert fast.pair_types == slow.pair_types
    m8 = CVM([rect(2, 8)], SQ); assert m8.grid == 8 and m8.n_unknowns == 12542   # сетка 8x8 = 64 бита


@pytest.mark.parametrize("engine", ENGINES)
def test_full_jacobian_newton(engine):
    """solve(method="full"): то же решение, что у метода Ньютона-Крылова; блок четных типов для симметричного
    состояния; заданная намагниченность; сходимость к неустойчивому симметричному решению (седлу)."""
    m = CVM([rect(2, 4)], SQ, engine=engine, verbose=False)
    for beta, kw, unknowns, sym in ((0.40, {}, 36, True), (0.40, {"h": 0.05}, 62, False), (0.46, {"m0": 0.9}, 62, False),
                                    (0.43, {"m_fixed": 1e-4}, 61, False)):
        a = m.solve(beta, **kw); b = m.solve(beta, method="full", **kw)
        assert b.method == "full" and b.converged and b.info["unknowns"] == unknowns and b.info["symmetric"] == sym
        assert b.info["positive_definite"] is True
        assert np.abs(a.xi - b.xi).max() < 1e-9 and abs(a.beta_f - b.beta_f) < 1e-12 and abs(a.h - b.h) < 1e-9
    bc_k, _ = critical_point(m, 0.30); bc_f, _ = critical_point(m, 0.30, method="full")
    # точность K_c ограничена точностью поля: при m = 1e-4 и невязке 1e-11 шум h/m около 1e-7,
    # и деление пополам у самой критической точки идет по шуму (на Linux методы расходятся на 2e-8)
    assert abs(bc_k - bc_f) < 2e-7
    sym = m.solve(0.46); x = sym.xi.copy(); x[1] = 1e-3          # рядом с неустойчивым симметричным решением
    b = m.solve(0.46, xi0=x, method="full")
    assert b.converged and abs(b.m) < 1e-9 and b.info["positive_definite"] is False and b.residual < 1e-10
    assert abs(m.solve(0.46, xi0=x).m) > 0.5                    # метод Ньютона-Крылова уходит к минимуму


@pytest.mark.parametrize("engine", ENGINES)
def test_plaquette_algebraic_start(engine):
    """Алгебраическое решение 2x2 вместо холодного старта: то же решение без итераций; разложение по плакетам
    как начальное приближение большого кластера; выбор старта в solve_along."""
    from cvm_bulk import plaquette, solve_along, default_trajectory, Divergence
    m2 = CVM([rect(2, 2)], SQ, engine=engine, verbose=False)
    assert m2.is_plaquette and abs(plaquette.BETA_C - critical_point(m2, 0.30)[0]) < 1e-9
    for beta, kw in ((0.30, {}), (0.44, {"m0": 0.9}), (0.44, {"m0": -0.9}), (0.40, {"h": 0.05}), (0.46, {"h": -0.002, "m0": 0.9}),
                     (0.43, {"m_fixed": 1e-4}), (0.50, {"m_fixed": -0.6})):
        a = m2.solve(beta, **kw); b = m2.solve(beta, start="cold", **kw)
        assert a.info["start"] == "algebraic" and b.info["start"] == "cold" and a.iterations == 0 and b.iterations > 0
        assert np.abs(a.xi - b.xi).max() < 1e-9 and abs(a.h - b.h) < 1e-9 and abs(a.beta_f - b.beta_f) < 1e-12
    with pytest.raises(Divergence):                              # при beta > beta_g симметричного решения нет: алгебраического
        m2.solve(0.56)                                           # старта нет, холодный не сходится (раньше возвращалась невязка ~1)
    with pytest.raises(Divergence):
        m2.solve(0.56, start="plaquette")
    m5 = CVM([rect(2, 5)], SQ, engine=engine, verbose=False)
    assert not m5.is_plaquette and m5.solve(0.30).info["start"] == "cold"
    for beta, kw, kc in ((0.44, {"m0": 0.0}, {"ordered": False}), (0.46, {"m0": 0.8}, {"ordered": True}), (0.43, {"m_fixed": 1e-4}, {"m_fixed": 1e-4})):
        out = solve_along(SQ, beta, basics=[rect(2, 5)], engine=engine, verbose=False, **kc)
        assert len(out) == 4 and out[0][1].info["start"] == "algebraic" and out[0][1].iterations == 0
        p = m5.solve(beta, start="plaquette", **kw)
        assert p.info["start"] == "plaquette" and np.abs(p.xi - out[-1][1].xi).max() < 1e-9
        one = solve_along(SQ, beta, basics=[rect(2, 5)], engine=engine, verbose=False, start="plaquette", **kc)
        assert len(one) == 1 and np.abs(one[0][1].xi - p.xi).max() < 1e-9
    assert default_trajectory([cross(4)]) is None                 # цепочки нет: берется разложение по плакетам
    out = solve_along(SQ, 0.46, basics=[cross(4)], engine=engine, verbose=False)
    assert len(out) == 1 and out[0][1].info["start"] == "plaquette" and out[0][1].residual < 1e-9 and out[0][1].m > 0.8
    with pytest.raises(ValueError):
        solve_along(SQ, 0.46, basics=[cross(4)], engine=engine, verbose=False, start="chain")
