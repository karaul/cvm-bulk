"""Формы кластеров. Узлы - кортежи целых; в d=2 это (строка, столбец), в d=3 - (x, y, z).

На треугольной решетке узел (x, y) есть число Эйзенштейна x + y w, соседи узла: +-(1,0), +-(0,1), +-(1,1).
В этих координатах box(2, 2) - ромб из двух треугольников, rect(2, n) - параллелограмм 2 x n;
собственные формы треугольной решетки: triangle, tri, hexagon, disk."""
from __future__ import annotations
import itertools


def box(*dims):
    """Параллелепипед: box(2, 2) - квадрат, box(3, 4) - прямоугольник 3x4, box(3, 3, 2) - 18 узлов."""
    return [tuple(c) for c in itertools.product(*(range(n) for n in dims))]


def rect(m, n):
    """Прямоугольник m x n (d = 2)."""
    return box(m, n)


def star(dim):
    """Звезда К1: узел и его 2d ближайших соседей (5 узлов в d=2, 7 в d=3)."""
    c = (1,) * dim
    return [c] + [tuple(x + s * (k == j) for k, x in enumerate(c)) for j in range(dim) for s in (-1, 1)]


def remove(cells, holes):
    holes = {tuple(h) for h in holes}
    return [c for c in cells if tuple(c) not in holes]


def cross(n):
    """Квадрат n x n без четырех углов (d = 2): cross(3) = звезда К1, cross(4) = крест 4x4."""
    return remove(rect(n, n), [(0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)])


def from_ascii(text):
    """Двумерный кластер из рисунка: 'o' - узел, '.' - пусто; верхняя строка рисунка - верхний ряд."""
    rows = [r for r in text.strip().splitlines()]
    return [(len(rows) - 1 - i, j) for i, row in enumerate(rows) for j, ch in enumerate(row.strip()) if ch == "o"]


def to_ascii(cells, indent=""):
    """Рисунок кластера: в d=2 один слой, в d=3 - слои по последней координате."""
    cells = [tuple(c) for c in cells]
    if len(cells[0]) == 2:
        S = set(cells); R = max(r for r, _ in S); C = max(c for _, c in S)
        return "\n".join(indent + "".join("o" if (r, c) in S else "." for c in range(C + 1)) for r in range(R, -1, -1))
    zs = sorted({c[-1] for c in cells}); x0 = min(c[0] for c in cells); y0 = min(c[1] for c in cells)
    X = max(c[0] for c in cells) - x0; Y = max(c[1] for c in cells) - y0; out = []
    for z in zs:
        layer = {(c[0] - x0, c[1] - y0) for c in cells if c[-1] == z}
        out.append(indent + f"z = {z}:")
        out += [indent + "".join("o" if (x, y) in layer else "." for y in range(Y + 1)) for x in range(X, -1, -1)]
    return "\n".join(out)


# ---------------------------------------------------------------- треугольная решетка
def triangle():
    """Элементарный треугольник (вторая ориентация получается симметризацией)."""
    return [(0, 0), (1, 0), (1, 1)]


def tri(n):
    """Треугольник со стороной из n узлов: n(n+1)/2 узлов; tri(2) - элементарный треугольник."""
    return [(x, y) for x in range(n) for y in range(x + 1)]


def trapezoid(n):
    """Трапеция из двух рядов: n узлов в нижнем и n - 1 в верхнем (2n - 1 узлов); trapezoid(2) - треугольник,
    trapezoid(3) - пять узлов. В отличие от параллелограмма 2 x n имеет зеркальную симметрию."""
    return [(x, 0) for x in range(n)] + [(x, 1) for x in range(1, n)]


def disk(N):
    """Узлы с нормой x^2 - x y + y^2 не больше N вокруг центрального узла, сдвинутые в начало координат:
    disk(1) - шестиугольник с центром (7 узлов), disk(3) - 13 узлов, disk(4) - 19 узлов."""
    r = int((4 * N / 3) ** 0.5) + 1
    cells = [(x, y) for x in range(-r, r + 1) for y in range(-r, r + 1) if x * x - x * y + y * y <= N]
    x0 = min(c[0] for c in cells); y0 = min(c[1] for c in cells)
    return sorted((x - x0, y - y0) for x, y in cells)


def hexagon():
    """Шестиугольник с центром: узел и шесть его соседей (аналог звезды К1)."""
    return disk(1)


def to_tikz(cells, scale=None, command="tricluster"):
    """Строка LaTeX с рисунком кластера треугольной решетки: \\tricluster{x1/y1,x2/y2,...}.
    Узлы ставятся в тех же целых координатах в косом базисе, связи между узлами на расстоянии 1
    проводятся автоматически. Определение команды для преамбулы (нужен пакет tikz):

        \\newcommand{\\tricluster}[2][0.5]{%
        \\begin{tikzpicture}[x={(#1cm,0cm)}, y={(-0.5*#1cm,0.866025*#1cm)},
                            baseline={([yshift=-0.6ex]current bounding box.center)}]
          \\foreach \\xa/\\ya in {#2} {\\foreach \\xb/\\yb in {#2} {%
            \\pgfmathtruncatemacro{\\nn}{(\\xa-\\xb)*(\\xa-\\xb)-(\\xa-\\xb)*(\\ya-\\yb)+(\\ya-\\yb)*(\\ya-\\yb)}%
            \\ifnum\\nn=1 \\draw[line width=0.5pt] (\\xa,\\ya)--(\\xb,\\yb);\\fi}}
          \\foreach \\xa/\\ya in {#2} {\\fill (\\xa,\\ya) circle[radius=1.5pt];}
        \\end{tikzpicture}}"""
    cells = sorted(tuple(c) for c in cells)
    opt = f"[{scale}]" if scale is not None else ""
    return "\\" + command + opt + "{" + ",".join(f"{x}/{y}" for x, y in cells) + "}"


def _fits(S, T):
    """Помещается ли кластер S в кластер T сдвигом."""
    S = [tuple(c) for c in S]; T = {tuple(c) for c in T}
    for t in T:
        d = tuple(a - b for a, b in zip(t, S[0]))
        if all(tuple(a + b for a, b in zip(c, d)) in T for c in S):
            return True
    return False


def overlap(A, B):
    """Набор перекрытий двух наборов базисных кластеров: максимальные пересечения кластеров A (во всех сдвигах)
    с кластерами B, с точностью до сдвига. A и B - списки кластеров во всех нужных ориентациях
    (их дает Lattice.symmetrized или CVM.basics).

    Тождество перекрытий: для любых двух наборов энтропии приближений связаны равенством
        s[A + B] = s[A] + s[B] - s[overlap(A, B)],
    откуда в первом порядке ошибка[A + B] = ошибка[A] + ошибка[B] - ошибка[overlap(A, B)].
    Пример: overlap([rect(2, 4)], [[(c[1], c[0]) for c in rect(2, 4)]]) - квадрат 2x2."""
    found = set()
    for a in A:
        a = [tuple(c) for c in a]
        for b in B:
            bs = {tuple(c) for c in b}
            for ca in a:
                for cb in bs:
                    d = tuple(q - p for p, q in zip(ca, cb))
                    inter = [c for c in (tuple(p + q for p, q in zip(x, d)) for x in a) if c in bs]
                    if inter:
                        lo = [min(c[i] for c in inter) for i in range(len(inter[0]))]
                        found.add(tuple(sorted(tuple(p - q for p, q in zip(c, lo)) for c in inter)))
    keep = []
    for S in sorted(found, key=len, reverse=True):
        if not any(_fits(S, T) for T in keep):
            keep.append(S)
    return [list(S) for S in keep]
