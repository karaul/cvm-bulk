"""Геометрия КВМ: гиперкубические решетки любой размерности (квадратная d=2, простая кубическая d=3)
и плоская треугольная решетка (z = 6).

Узел - кортеж из d целых. Операция точечной группы - целочисленная матрица d x d (объект Mat),
новый узел есть произведение матрицы на столбец координат. Группа задается именем или явным списком операций.

Гиперкубическая решетка, kind="hypercubic" (по умолчанию). Операции - знаковые перестановки координат.
    d = 2:  "D4"  - полная группа квадрата (8 операций), изотропная решетка;
            "D2"  - отражения в осях и поворот на 180 (4): набор кластеров без поворота на 90;
            "D2d" - отражения в диагоналях и поворот на 180 (4);
            "C1"  - только тождественная операция.
    d = 3:  "Oh"  - полная группа куба (48); "D4h" - операции, сохраняющие ось z (16); "C1".
    любая d: "full" - все знаковые перестановки.

Треугольная решетка, kind="triangular" (только d = 2). Узел (x, y) есть целое число Эйзенштейна x + y w,
w = exp(2 pi i / 3); связи идут по трем направлениям (1,0), (0,1), (1,1), то есть это квадратная решетка
с одной добавленной диагональю. Операции: z -> u z и z -> u conj(z), где u - одна из шести единиц кольца.
    "D6"  - полная группа (12 операций), она же "full"; "C6" - шесть поворотов;
    "D3"  - повороты на 120 и три отражения (6): группа треугольника одной ориентации, для tri(n);
    "C2"  - поворот на 180: группа параллелограмма, для полос одной ориентации; "C1" - только тождественная.
    Вытянутые кластеры (полосы) и большие треугольники берутся в одной ориентации, с группой "C2" или "D3"
    и без симметризации: набор всех ориентаций такого кластера критической точки не дает.

Явный список операций: объекты Mat (см. matrix_op) либо знаковые перестановки в прежней записи
((p_0, s_0), ..., (p_{d-1}, s_{d-1})), где новая координата k равна s_k * старая[p_k].

Объект Lattice дает решателю все, что тому нужно от геометрии: каноническую форму подкластера (тип),
кластеры с коэффициентами Мебиуса, начало координат и по одной связи на каждое направление.
"""
from __future__ import annotations
import itertools
import numpy as np

KINDS = ("hypercubic", "triangular")
TRACE = {"hypercubic": 0, "triangular": -1}     # t в правиле tau^2 = t tau - 1: i (гауссовы числа) и w (Эйзенштейна)


class Mat(tuple):
    """Операция точечной группы: целочисленная матрица d x d, кортеж строк."""
    __slots__ = ()


def matrix_op(rows):
    """Операция из матрицы (список строк или массив numpy)."""
    return Mat(tuple(int(v) for v in row) for row in rows)


def signed_permutations(dim):
    return [tuple(zip(perm, signs)) for perm in itertools.permutations(range(dim))
            for signs in itertools.product((1, -1), repeat=dim)]


def _as_matrix(op, dim):
    """Mat из Mat, массива numpy или знаковой перестановки ((p_k, s_k), ...)."""
    if isinstance(op, Mat):
        return op
    if isinstance(op, np.ndarray):
        return matrix_op(op)
    return Mat(tuple(s * int(j == p) for j in range(dim)) for p, s in op)


def _compose(a, b):
    """Матрица операции "сначала b, затем a"."""
    d = len(a)
    return Mat(tuple(sum(a[i][k] * b[k][j] for k in range(d)) for j in range(d)) for i in range(d))


def _group(dim, name):
    full = signed_permutations(dim)
    ident = tuple((k, 1) for k in range(dim))
    if name == "full" or (dim, name) in ((2, "D4"), (3, "Oh")):
        return full
    if name == "C1":
        return [ident]
    if (dim, name) == (2, "D2"):
        return [op for op in full if op[0][0] == 0]
    if (dim, name) == (2, "D2d"):
        return [op for op in full if op[0][1] == op[1][1]]
    if (dim, name) == (3, "D4h"):
        return [op for op in full if op[2][0] == 2]
    if (dim, name) in ((2, "D6"), (2, "C6")):
        raise ValueError(f"группа {name!r} есть только у треугольной решетки: Lattice(2, {name!r}, kind=\"triangular\")")
    raise ValueError(f"группа {name!r} не определена для размерности {dim}")


def norm(cell, kind="hypercubic"):
    """Квадрат длины вектора: сумма квадратов координат для гиперкубической решетки,
    x^2 - x y + y^2 (норма числа Эйзенштейна) для треугольной."""
    if kind == "triangular":
        x, y = cell
        return x * x - x * y + y * y
    return sum(x * x for x in cell)


def ring_units(t):
    """Единицы кольца Z[tau], tau^2 = t tau - 1: решения a^2 + t a b + b^2 = 1, в порядке роста угла
    поворота начиная с 1. При t = 0 их четыре (1, i, -1, -i), при t = -1 шесть (степени 1 + w)."""
    gen = (0, 1) if t == 0 else (1, 1)                    # поворот на 90 либо на 60 градусов
    out = [(1, 0)]
    while True:
        a, b = out[-1]; c, d = gen
        nxt = (a * c - b * d, a * d + b * c + t * b * d)
        if nxt == (1, 0):
            return out
        out.append(nxt)


def planar_group(t, reflections=True):
    """Точечная группа плоской решетки, заданной кольцом Z[tau] (t = 0: квадратная, t = -1: треугольная):
    все операции z -> u z и, если reflections, z -> u conj(z), где u - единица кольца.
    Умножение на u = a + b tau имеет матрицу [[a, -b], [b, a + t b]], сопряжение - [[1, t], [0, -1]]."""
    rot = [Mat(((a, -b), (b, a + t * b))) for a, b in ring_units(t)]
    conj = Mat(((1, t), (0, -1)))
    return rot + ([_compose(r, conj) for r in rot] if reflections else [])


def _triangular_group(name):
    if name in ("full", "D6"):
        return planar_group(-1)
    if name == "C6":
        return planar_group(-1, reflections=False)
    if name == "D3":                                   # операции D6, переводящие элементарный треугольник в себя
        tri = [(0, 0), (1, 0), (1, 1)]; ref = normalize(tri)
        return [op for op in planar_group(-1) if normalize(apply(op, c) for c in tri) == ref]
    if name == "C2":
        return [Mat(((1, 0), (0, 1))), Mat(((-1, 0), (0, -1)))]
    if name == "C1":
        return [Mat(((1, 0), (0, 1)))]
    raise ValueError(f"группа {name!r} не определена для треугольной решетки (есть D6, C6, D3, C2, C1)")


def apply(op, cell):
    """Образ узла под действием операции (Mat или знаковая перестановка)."""
    if isinstance(op, Mat):
        return tuple(sum(m * x for m, x in zip(row, cell)) for row in op)
    return tuple(s * cell[p] for p, s in op)


def _compile(op):
    """Быстрая функция "узел -> образ" для операции-матрицы."""
    d = len(op)
    if all(sum(v != 0 for v in row) == 1 and sum(row) in (1, -1) for row in op):   # знаковая перестановка
        ps = [(next(j for j in range(d) if row[j]), sum(row)) for row in op]
        if d == 2:
            (p0, s0), (p1, s1) = ps
            return lambda c: (s0 * c[p0], s1 * c[p1])
        if d == 3:
            (p0, s0), (p1, s1), (p2, s2) = ps
            return lambda c: (s0 * c[p0], s1 * c[p1], s2 * c[p2])
        return lambda c: tuple(s * c[p] for p, s in ps)
    if d == 2:
        (a, b), (e, f) = op
        return lambda c: (a * c[0] + b * c[1], e * c[0] + f * c[1])
    return lambda c: tuple(sum(m * x for m, x in zip(row, c)) for row in op)


def normalize(cells):
    """Сдвиг кластера в начало координат; результат - отсортированный кортеж узлов."""
    cells = [tuple(c) for c in cells]
    low = [min(c[k] for c in cells) for k in range(len(cells[0]))]
    return tuple(sorted(tuple(x - l for x, l in zip(c, low)) for c in cells))


def _shift(S, t):
    return frozenset(tuple(x + d for x, d in zip(c, t)) for c in S)


def _embeddings(S, Sp):
    """Число сдвигов t, при которых S лежит в Sp + t. Сдвиг должен переводить выбранный узел S
    в какой-то узел Sp, поэтому перебираются только |Sp| сдвигов."""
    s0 = next(iter(S)); n = 0
    for p in Sp:
        t = tuple(a - b for a, b in zip(p, s0))
        if all(tuple(x + d for x, d in zip(c, t)) in Sp for c in S):
            n += 1
    return n


def moebius(basics, weights=None):
    """Перекрытия базисных кластеров и их коэффициенты Мебиуса (Кикучи-Баркера).

    weights: необязательные веса базисных кластеров, заданные вручную (список той же длины, что basics;
    None на месте кластера означает обычное правило). Коэффициенты перекрытий тогда находятся
    по той же рекурсии, так что каждый небазисный кластер по-прежнему учтен ровно один раз,
    а правила сумм по узлам и связям сохраняются. Это уже не стандартный КВМ.

    Строится замыкание множества трансляций базисных кластеров относительно пересечений;
    коэффициенты находятся из a_alpha = 1 - sum_{beta > alpha} q_{beta alpha} a_beta от больших
    кластеров к меньшим. Возвращает {кластер с точностью до трансляции: a}; каждая ориентация отдельно.
    """
    basics = [frozenset(normalize(b)) for b in basics]
    dim = len(next(iter(basics[0])))
    span = max(max(c[k] for c in b) for b in basics for k in range(dim)) + 1
    T = list(itertools.product(range(-span, span + 1), repeat=dim))
    known = set(basics); frontier = list(known)
    while frontier:
        new = []
        for S in frontier:
            for B in basics:
                for t in T:
                    I = S & _shift(B, t)
                    if I:
                        k = frozenset(normalize(I))
                        if k not in known:
                            known.add(k); new.append(k)
        frontier = new
    forced = {}
    if weights is not None:
        for b, w in zip(basics, weights):
            if w is not None:
                forced[b] = w
    order = sorted(known, key=lambda s: (-len(s), sorted(s)))
    a = {}
    for S in order:
        if S in forced:
            a[S] = forced[S]; continue
        tot = 0
        for Sp in order:
            if len(Sp) > len(S) and a[Sp] != 0:
                tot += a[Sp] * _embeddings(S, Sp)
        a[S] = 1 - tot
    return a


def _directions(dim, kind):
    """По одному вектору на каждое направление связи ближайших соседей."""
    dirs = [tuple(int(k == j) for k in range(dim)) for j in range(dim)]
    return dirs + [(1, 1)] if kind == "triangular" else dirs


def count_bonds(S, kind="hypercubic"):
    S = set(S); dim = len(next(iter(S)))
    return sum(tuple(x + e for x, e in zip(c, v)) in S for c in S for v in _directions(dim, kind))


def count_plaquettes(S, kind="hypercubic"):
    """Число элементарных ячеек в кластере: плакетов 2x2 на гиперкубической решетке,
    элементарных треугольников (обеих ориентаций) на треугольной."""
    S = set(S); dim = len(next(iter(S))); n = 0
    if kind == "triangular":
        for x, y in S:
            n += ((x + 1, y) in S and (x + 1, y + 1) in S) + ((x, y + 1) in S and (x + 1, y + 1) in S)
        return n
    for i, j in itertools.combinations(range(dim), 2):
        for c in S:
            a = tuple(x + (k == i) for k, x in enumerate(c)); b = tuple(x + (k == j) for k, x in enumerate(c))
            ab = tuple(x + (k == j) for k, x in enumerate(a))
            n += a in S and b in S and ab in S
    return n


def sum_rules(coeffs, kind="hypercubic"):
    """Суммы на узел решетки: (узлы, связи, элементарные ячейки). Должно быть (1, d, d(d-1)/2) для
    гиперкубической решетки и (1, 3, 2) для треугольной; правило для ячеек диагностическое: оно
    нарушается, если ни один кластер не содержит ячейки."""
    return (sum(a * len(S) for S, a in coeffs.items()), sum(a * count_bonds(S, kind) for S, a in coeffs.items()),
            sum(a * count_plaquettes(S, kind) for S, a in coeffs.items()))


class Lattice:
    """Решетка размерности dim с точечной группой group (имя или список операций).
    kind: "hypercubic" (по умолчанию: квадратная при dim = 2, простая кубическая при dim = 3)
    или "triangular" (dim = 2, z = 6)."""

    def __init__(self, dim, group="full", kind="hypercubic"):
        if kind not in KINDS:
            raise ValueError(f"неизвестный вид решетки {kind!r}: есть {KINDS}")
        if kind == "triangular" and dim != 2:
            raise ValueError("треугольная решетка определена только при dim = 2")
        self.dim = dim; self.kind = kind
        if isinstance(group, str):
            ops = _triangular_group(group) if kind == "triangular" else _group(dim, group)
            self.group = "D6" if (kind == "triangular" and group == "full") else group
        else:
            ops = list(group); self.group = f"custom({len(ops)})"
        self.ops = [_as_matrix(op, dim) for op in ops]
        self._fns = [_compile(op) for op in self.ops]
        self.name = f"triangular, {self.group}" if kind == "triangular" else f"hypercubic d={dim}, {self.group}"
        self.origin = (0,) * dim
        self.directions = _directions(dim, kind)
        self.bonds = [[self.origin, v] for v in self.directions]
        self.coordination = 2 * len(self.directions)
        self.expected_sums = (1, 3, 2) if kind == "triangular" else (1, dim, dim * (dim - 1) // 2)
        self._cache = {}

    @property
    def is_square(self):
        """Квадратная решетка (для нее есть алгебраическое решение приближения 2x2)."""
        return self.kind == "hypercubic" and self.dim == 2

    def norm(self, cell):
        return norm(cell, self.kind)

    def is_bond(self, a, b):
        """Являются ли узлы a и b ближайшими соседями."""
        return self.norm(tuple(x - y for x, y in zip(a, b))) == 1

    def extent(self, cells):
        """Наибольшая протяженность (число узлов вдоль оси) среди всех образов кластера под действием группы."""
        cells = [tuple(c) for c in cells]; L = 1
        for f in self._fns:
            img = [f(c) for c in cells]
            for ax in range(self.dim):
                L = max(L, 1 + max(c[ax] for c in img) - min(c[ax] for c in img))
        return L

    def canonical(self, cells):
        """Каноническая форма подкластера относительно трансляций и операций группы (его тип)."""
        cells = tuple(sorted(map(tuple, cells)))
        if not cells:
            return ()
        key = self._cache.get(cells)
        if key is None:
            key = min(normalize(f(c) for c in cells) for f in self._fns)
            self._cache[cells] = key
        return key

    def subset_codes(self, cells, L):
        """Типы всех 2^n подкластеров кластера cells сразу (векторно, numpy).

        Подкластер s (битовая маска узлов) кодируется целым числом: его образ под операцией группы
        сдвигается в начало координат и записывается как набор битов на сетке L^d; код типа - минимум
        по операциям группы. Два подкластера одного типа получают один код, и наоборот. Требуется
        L^d <= 64 и L не меньше протяженности любого образа кластера по любой оси (Lattice.extent).
        Код пустого подкластера равен 0."""
        cells = [tuple(c) for c in cells]; n = len(cells); d = self.dim
        assert L ** d <= 64
        U = np.uint64
        s = np.arange(1 << n, dtype=np.int64)
        bits = [(s >> k & 1).astype(bool) for k in range(n)]
        best = None
        for f in self._fns:
            img = [f(c) for c in cells]
            low = [min(c[ax] for c in img) for ax in range(d)]
            img = [tuple(c[ax] - low[ax] for ax in range(d)) for c in img]
            assert max(max(c) for c in img) < L, "сетка L меньше протяженности образа кластера"
            full = np.zeros(1 << n, dtype=U); shift = np.zeros(1 << n, dtype=U)
            for k, c in enumerate(img):
                full |= bits[k].astype(U) << U(sum(c[ax] * L ** ax for ax in range(d)))
            for ax in range(d):
                mn = np.full(1 << n, L, dtype=U)
                for k, c in enumerate(img):
                    np.minimum(mn, np.where(bits[k], U(c[ax]), U(L)), out=mn)
                mn[0] = 0
                shift += mn * U(L ** ax)
            code = full >> shift
            best = code if best is None else np.minimum(best, code)
        return best

    def images(self, cells):
        """Различные образы кластера под действием группы."""
        out = []
        for f in self._fns:
            img = normalize(f(c) for c in cells)
            if img not in out:
                out.append(img)
        return [list(i) for i in out]

    def symmetrized(self, basics):
        """Базисные кластеры вместе со всеми их образами под действием группы."""
        out = []
        for b in basics:
            for img in self.images(b):
                if img not in out:
                    out.append(img)
        return out

    def is_invariant(self, basics):
        """Переходит ли набор базисных кластеров в себя под действием группы."""
        have = {normalize(b) for b in basics}
        return all(normalize(f(c) for c in b) in have for b in basics for f in self._fns)

    def classes(self, basics, weights=None):
        """Классы кластеров с ненулевыми коэффициентами:
        [(представитель, коэффициент одной ориентации или None, число ориентаций, сумма)]."""
        merged = {}
        for S, v in moebius(basics, weights).items():
            if v != 0:
                merged.setdefault(self.canonical(S), []).append(v)
        out = []
        for key in sorted(merged, key=lambda k: (-len(k), k)):
            vals = merged[key]
            if sum(vals) != 0:
                out.append((list(key), vals[0] if len(set(vals)) == 1 else None, len(vals), sum(vals)))
        return out

    def clusters_from_basics(self, basics, weights=None):
        """[(узлы, сумма коэффициентов по ориентациям), ...] - то, что нужно решателю."""
        return [(cells, total) for cells, _, _, total in self.classes(basics, weights)]

    def sum_rules(self, basics, weights=None):
        got = sum_rules(moebius(basics, weights), self.kind)
        return dict(got=got, expected=self.expected_sums, ok=got[:2] == self.expected_sums[:2],
                    plaquettes_counted=got[2] == self.expected_sums[2])
