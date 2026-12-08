"""Алгебраическое решение приближения 2x2 (плакет) на квадратной решетке.

Формулы взяты из пакета cvm-plaquette (cvm_plaquette/model.py, функция state при z = 4, кольцо из четырех
узлов). Вероятность плакета есть произведение парных множителей по кольцу:

    P(s1 s2 s3 s4) = x(s1,s2) x(s2,s3) x(s3,s4) x(s4,s1) / Z,   X = [[p, 1], [1, q]],   Z = tr X^4,
    p (1 - a gamma) = q (1 - a / gamma) = kappa,                a = exp(-2 beta J),
    kappa^2 = P (P + S) / (P + S - S^2),   P = (1 - a gamma)(1 - a / gamma),   S = (1 - a gamma) + (1 - a / gamma).

Здесь gamma - параметр вдоль изотермы: gamma = 1 отвечает m = 0, gamma > 1 дает m > 0, замена gamma -> 1/gamma
меняет знак m и поля. Состояние при заданных (a, gamma) явное. При h = 0 явны и оба решения: симметричное
(gamma = 1) и упорядоченное (gamma на бинодали). При заданном поле h != 0 или заданной намагниченности gamma
находится одномерным поиском корня; итераций по системе уравнений КВМ нет.

Особые точки приближения: критическая a_c = (5 - sqrt 17)/2, то есть beta_c J = 0.412258; ниже
a_g = 1/3 (beta_g J = 0.549306) в интервале 1/gamma_g < gamma < gamma_g решений с положительными
вероятностями нет.

Треугольная решетка (z = 6): то же для элементарного треугольника, кольца из трех узлов (cvm-plaquette, z = 6):

    P(s1 s2 s3) = x(s1,s2) x(s2,s3) x(s3,s1) / Z,   Z = tr X^3,   kappa^2 = P / (1 - S),   beta h содержит -3 ln gamma.

Особые точки: a_c = 3/5 (beta_c J = 0.255413), a_g = 1/2 (beta_g J = 0.346574). Упорядоченное решение при h = 0
явной формулы не имеет: gamma на бинодали находится одномерным поиском корня beta h (gamma) = 0.
Во всех функциях параметр z (4 по умолчанию или 6) выбирает решетку.

Единицы пакета CVM_bulk: J = 1, поле h в единицах J (в формулах стоит beta h).
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import brentq

A_CRITICAL = 0.5 * (5.0 - math.sqrt(17.0))
A_DEGENERACY = 1.0 / 3.0
BETA_C = -0.5 * math.log(A_CRITICAL)
BETA_G = -0.5 * math.log(A_DEGENERACY)
RING = {4: 4, 6: 3}                                  # число узлов элементарного кольца при координационном числе z


def _check_z(z):
    if z not in RING:
        raise ValueError("алгебраическое решение есть при z = 4 (квадратная решетка) и z = 6 (треугольная)")
    return z


def critical_a(z=4):
    """a_c = exp(-2 beta_c J) приближения элементарного кольца."""
    return A_CRITICAL if _check_z(z) == 4 else 0.6


def degeneracy_a(z=4):
    """a_g: ниже него симметричного решения с положительными вероятностями нет."""
    return A_DEGENERACY if _check_z(z) == 4 else 0.5


def beta_c(z=4):
    return -0.5 * math.log(critical_a(z))


def beta_g(z=4):
    return -0.5 * math.log(degeneracy_a(z))
_EDGE = 1e-12


class NoPlaquetteSolution(ValueError):
    """У приближения 2x2 нет решения с положительными вероятностями при этих условиях."""


def state(a, gamma, z=4):
    """Явное решение при заданных a = exp(-2 beta) и gamma (число или массив); z = 4 или 6.

    Возвращает (ok, p, q, m, bh): ok - все вероятности положительны; p, q - парные множители;
    m - намагниченность; bh = beta h. Там, где решения нет, ok ложно, остальное NaN."""
    g = np.asarray(gamma, dtype=float)
    A = 1.0 - a * g; B = 1.0 - a / g; P = A * B; S = A + B
    with np.errstate(divide="ignore", invalid="ignore"):
        w = P * (P + S) / (P + S - S * S) if _check_z(z) == 4 else P / (1.0 - S)
        ok = np.isfinite(w) & (w > 0) & (A > 0) & (B > 0)
        kappa = np.sqrt(np.where(ok, w, np.nan))
        p = kappa / A; q = kappa / B
        W = 2.0 + a * g * p * p + (a / g) * q * q
        y_ab = 1.0 / W; y_aa = a * g * p * p / W; y_bb = (a / g) * q * q / W
        m = y_aa - y_bb
        bh = 0.5 * np.log((y_aa + y_ab) / (y_bb + y_ab)) - 0.5 * z * np.log(g)
    return ok, p, q, m, bh


def _gamma_from_rho(rho):
    return 0.5 * (rho + math.sqrt(rho * rho - 4.0))


def binodal_gamma(a, z=4):
    """gamma > 1 упорядоченного решения при h = 0 (сосуществующая плотная фаза); только при a < a_c.
    При z = 4 формула явная; при z = 6 это последняя смена знака beta h с минуса на плюс на интервале
    от max(1, gamma_g) до 1/a (сетка из 4001 точки и уточнение корня), как в пакете cvm-plaquette."""
    if a >= critical_a(z):
        raise NoPlaquetteSolution("упорядоченного решения нет: температура не ниже критической приближения элементарного кольца")
    if z == 4:
        return _gamma_from_rho((1.0 + 3.0 * a * a + math.sqrt((1.0 - a * a) * (1.0 - 5.0 * a * a))) / (2.0 * a))
    lo = _lowest_gamma(a, z); hi = (1.0 / a) * (1.0 - _EDGE)
    gs = lo + (hi - lo) * np.linspace(1e-9, 1.0, 4001)
    ok, _, _, _, bh = state(a, gs, z)
    idx = np.where(ok[:-1] & ok[1:] & (bh[:-1] < 0) & (bh[1:] >= 0))[0]
    if len(idx) == 0:
        raise NoPlaquetteSolution("упорядоченное решение не найдено")
    i = int(idx[-1])
    return brentq(lambda g: float(state(a, g, z)[4]), float(gs[i]), float(gs[i + 1]), xtol=1e-15)


def degeneracy_gamma(a, z=4):
    """gamma_g >= 1 границы области без решений (вероятность пары AB обращается в нуль); только при a < a_g."""
    return _gamma_from_rho(1.0 / a - 1.0 if _check_z(z) == 4 else 1.0 / a)


def _lowest_gamma(a, z=4):
    """Нижняя граница gamma на ветви m >= 0."""
    return 1.0 if a >= degeneracy_a(z) else degeneracy_gamma(a, z) * (1.0 + _EDGE)


def _gamma_for_m(a, m, z=4):
    """gamma при заданной намагниченности."""
    if m == 0.0:
        if a < degeneracy_a(z):
            raise NoPlaquetteSolution(f"нет решения с m = 0 при beta > beta_g = {beta_g(z):.6f}")
        return 1.0
    if m < 0:
        return 1.0 / _gamma_for_m(a, -m, z)
    lo = _lowest_gamma(a, z); hi = (1.0 / a) * (1.0 - _EDGE)
    f = lambda g: float(state(a, g, z)[3]) - m
    if f(lo) > 0:
        raise NoPlaquetteSolution(f"намагниченность {m:.3g} лежит в области без решений приближения элементарного кольца")
    if f(hi) < 0:
        raise NoPlaquetteSolution(f"намагниченность {m:.3g} слишком близка к 1")
    return brentq(f, lo, hi, xtol=1e-15)


def _gamma_for_field(a, t, branch, z=4):
    """gamma при заданном t = beta h на ветви со знаком намагниченности branch: устойчивое или метастабильное
    решение (поле растет с gamma). Если на этой ветви решения нет (поле за спинодалью), берется другая."""
    if branch < 0:
        return 1.0 / _gamma_for_field(a, -t, +1, z)
    hi = (1.0 / a) * (1.0 - _EDGE)
    f = lambda g: float(state(a, g, z)[4]) - t
    if a >= critical_a(z):                              # изотерма монотонна на всем интервале (a, 1/a)
        lo = a * (1.0 + _EDGE)
        if f(lo) > 0 or f(hi) < 0:
            raise NoPlaquetteSolution(f"поле beta h = {t:.3g} слишком велико")
        return brentq(f, lo, hi, xtol=1e-15)
    gs = np.exp(np.linspace(math.log(_lowest_gamma(a, z)), math.log(hi), 4001))
    ok, _, _, _, bh = state(a, gs, z)
    bh = np.where(ok, bh, np.inf)
    k = int(np.argmin(bh))                           # спинодаль ветви m > 0: минимум поля
    if t < bh[k]:
        return 1.0 / _gamma_for_field(a, -t, +1, z)  # за спинодалью: решение только на другой ветви
    if t > bh[-1]:
        raise NoPlaquetteSolution(f"поле beta h = {t:.3g} слишком велико")
    j = k + int(np.argmax(bh[k:] >= t))
    if j == k:
        return float(gs[k])
    return brentq(f, float(gs[j - 1]), float(gs[j]), xtol=1e-15)


def solution(beta, h=0.0, m0=0.0, m_fixed=None, z=4):
    """Решение приближения элементарного кольца (2x2 при z = 4, треугольник при z = 6) при заданных beta и h
    либо при заданной намагниченности m_fixed.

    Ветвь выбирается, как при итерационном решении с начальной намагниченностью m0: при h = 0 и m0 = 0
    симметричное решение; при h = 0 и m0 != 0 упорядоченное со знаком m0 (выше критической температуры
    симметричное); при h != 0 решение со знаком m0, а если m0 = 0, со знаком поля.
    Возвращает словарь: a, gamma, p, q, m, h (поле в единицах J; при заданной намагниченности оно найдено)."""
    a = math.exp(-2.0 * float(beta))
    if m_fixed is not None:
        g = _gamma_for_m(a, float(m_fixed), z)
    elif h == 0.0:
        if m0 == 0.0 or a >= critical_a(z):
            if a < degeneracy_a(z):
                raise NoPlaquetteSolution(f"нет симметричного решения при beta > beta_g = {beta_g(z):.6f}")
            g = 1.0
        else:
            g = binodal_gamma(a, z) if m0 > 0 else 1.0 / binodal_gamma(a, z)
    else:
        g = _gamma_for_field(a, float(beta) * float(h), +1 if (m0 > 0 or (m0 == 0 and h > 0)) else -1, z)
    ok, p, q, m, bh = state(a, g, z)
    if not bool(ok):
        raise NoPlaquetteSolution("у приближения элементарного кольца нет решения с положительными вероятностями при этих условиях")
    return {"a": a, "gamma": float(g), "p": float(p), "q": float(q), "m": float(m), "h": float(bh) / float(beta)}


def cluster_probabilities(cells, p, q, is_bond=None):
    """Вероятности конфигураций элементарного кольца с узлами cells: плакета (4 узла, 16 конфигураций) или
    треугольника (3 узла, 8 конфигураций); порядок битов как в пакете: бит 0 - спин вверх.
    Связи кольца определяются по геометрии: is_bond(a, b) (Lattice.is_bond); без нее - пары узлов
    на манхэттенском расстоянии 1 (квадратная решетка). Связей должно быть столько же, сколько узлов."""
    cells = [tuple(c) for c in cells]; n = len(cells)
    if n not in (3, 4):
        raise ValueError("элементарное кольцо состоит из трех или четырех узлов")
    if is_bond is None:
        is_bond = lambda a, b: sum(abs(x - y) for x, y in zip(a, b)) == 1
    conf = np.arange(1 << n)
    up = [((conf >> k) & 1) == 0 for k in range(n)]
    w = np.ones(1 << n); bonds = 0
    for i in range(n):
        for j in range(i + 1, n):
            if is_bond(cells[i], cells[j]):
                bonds += 1
                w = w * np.where(up[i] & up[j], p, np.where(~up[i] & ~up[j], q, 1.0))
    if bonds != n:
        raise ValueError("узлы не образуют элементарное кольцо (плакет 2x2 или треугольник)")
    return w / w.sum()
