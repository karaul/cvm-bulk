"""Траектория: последовательность приближений от малого кластера к целевому.

Решение каждого уровня переносится на следующий через эффективные поля (CVM.start_from), поэтому
расчет идет по одной и той же ветви (например, упорядоченной) и не требует холодного старта для
больших кластеров. Траектория задается во входных данных как список наборов базисных кластеров;
последний набор - целевой. Автоматически она строится только в очевидном случае: один базисный
кластер в виде прямоугольника или параллелепипеда (default_trajectory). Во всех остальных случаях
(кресты, наборы из нескольких кластеров, составные кластеры) траекторию нужно задать явно.
"""
from __future__ import annotations
import time
from .shapes import box
from .solver import CVM, solve_ok, TRIANGLES
from .progress import Progress
from .lattice import normalize


def default_trajectory(basics, lattice=None):
    """Очевидная траектория для одного параллелепипеда a x b (x c).

    Гиперкубическая решетка (lattice не задана или hypercubic): от 2 x 2 (x 2) с ростом сторон по одной,
    начиная с самой короткой недостающей; например 3x4: 2x2 -> 2x3 -> 3x3 -> 3x4, 2x6: 2x2 -> 2x3 -> ... -> 2x6.

    Треугольная решетка: первый уровень всегда элементарный треугольник в обеих ориентациях (алгебраическое
    решение, два треугольника на узел). Дальше по виду кластера и группе решетки:
      - ромб или параллелограмм во всех ориентациях (группа D6 или C6, решать с symmetrize=True): ромбы
        k x k от 3 x 3 до наименьшей стороны, затем рост длинной стороны; например 4x4: треугольник -> 3x3 -> 4x4.
        Ромб 2x2 пропускается: он совпадает с приближением треугольника;
      - полоса одной ориентации (группа C2 или C1, без симметризации): треугольник -> 2x3 -> 2x4 -> ... -> 2xn;
        при ширине 3 и больше: треугольник -> 3x3 -> 3x4 -> ...; полоса 2x2 пропускается по той же причине;
      - большой треугольник tri(n) одной ориентации (группа D3 или C1): треугольник -> tri(4) -> ... -> tri(n);
        tri(3) в одной ориентации совпадает с первым уровнем и в цепочку не входит (кроме случая n = 3).

    Возвращает список наборов базисных кластеров или None, если случай не очевиден."""
    if len(basics) != 1:
        return None
    cells = normalize(basics[0]); dim = len(cells[0])
    dims = [max(c[k] for c in cells) + 1 for k in range(dim)]
    triangular = lattice is not None and lattice.kind == "triangular"
    single = triangular and len(lattice.images(basics[0])) == 1        # кластер одной ориентации
    if triangular and single and dims[0] == dims[1] and dims[0] >= 2:   # большой треугольник одной ориентации
        n = dims[0]
        for flip in (False, True):
            shape = lambda k: [(x, y) for x in range(k) for y in range(x + 1)] if not flip else [(x, y) for y in range(k) for x in range(y + 1)]
            if sorted(cells) == sorted(normalize(shape(n))):
                out = [[list(t) for t in TRIANGLES]]
                if n == 2:
                    return None                    # один треугольник одной ориентации: кактус, цепочки нет
                return out + ([[shape(3)]] if n == 3 else [[shape(k)] for k in range(4, n + 1)])
    if sorted(cells) != sorted(box(*dims)):
        return None
    if triangular and single:                                           # полоса одной ориентации
        if min(dims) < 2:
            return None
        out = [[list(t) for t in TRIANGLES]]; short = min(dims); k0 = dims.index(short)
        cur = [short, short] if short >= 3 else [2, 2]
        if cur != [2, 2]:
            out.append([box(*cur)])
        while cur != dims:
            k = next(k for k in range(2) if cur[k] < dims[k]); cur[k] += 1; out.append([box(*cur)])
        if out[-1] != [box(*dims)]:
            out.append([box(*dims)])
        return out
    if triangular:
        if min(dims) < 2:
            return None
        out = [[list(t) for t in TRIANGLES]]
        if dims == [2, 2]:
            return out + [[box(2, 2)]]
        k0 = min(3, min(dims)); cur = [k0, k0]
        if cur != [2, 2]:
            out.append([box(*cur)])
        while min(cur) < min(dims):
            cur = [cur[0] + 1, cur[1] + 1]; out.append([box(*cur)])
        while cur != dims:
            k = next(k for k in range(2) if cur[k] < dims[k]); cur[k] += 1; out.append([box(*cur)])
        if out[-1] != [box(*dims)]:
            out.append([box(*dims)])
        return out
    cur = [min(2, d) for d in dims]
    out = [[box(*cur)]]
    while cur != dims:
        k = min((k for k in range(dim) if cur[k] < dims[k]), key=lambda k: (cur[k], -dims[k]))
        cur[k] += 1
        out.append([box(*cur)])
    return out


def solve_along(lattice, beta, trajectory=None, basics=None, h=0.0, ordered=True, m0=0.8, engine="numpy",
                symmetrize=False, weights=None, res_ok=1e-7, max_passes=None, verbose=True, models=None, m_fixed=None,
                method="newton", start=None):
    """Решение целевого приближения при заданных beta и h с проходом по траектории.

    trajectory: список наборов базисных кластеров (последний - целевой); None - построить очевидную
                траекторию для basics.
    start:      None - траектория, если она задана или очевидна (она имеет приоритет); если траекторию
                построить нельзя, а решетка квадратная или треугольная, берется алгебраическое решение
                приближения элементарного кольца (2x2 или треугольника), разложенное по плакетам
                (треугольникам) целевого кластера (решается только целевой уровень).
                "chain" - только траектория (ошибка, если она не очевидна); "plaquette" - всегда
                разложение по плакетам, без промежуточных уровней; "isotherm" - ход вдоль изотермы от
                чистой фазы (isotherm.field_walk), тоже один уровень: самый надежный способ для
                упорядоченной фазы больших кластеров.
                Первый уровень траектории, если это 2x2 на квадратной решетке или треугольник на треугольной,
                не решается итерациями:
                для него берется алгебраическое решение.
    verbose:    промежуточный вывод по уровням и внутри долгих решений (True - когда счет длится дольше
                нескольких секунд; "all" - всегда; False - никогда).
    ordered:    True - на первом уровне ищется упорядоченное решение (спуск по полю к h);
                False - парамагнитное (некоррелированный старт с намагниченностью 0).
    m_fixed:    если задано, на каждом уровне намагниченность фиксирована (поле находится после решения,
                h и ordered не используются): подводка от малого кластера для расчетов при заданной
                намагниченности, например для обратной восприимчивости у критической точки.
    method:     метод решения на каждом уровне: "newton", "full" или "natural" (см. CVM.solve).
    models:     необязательный список уже построенных CVM той же длины (чтобы не строить таблицы заново
                при расчете многих точек).
    Возвращает список (модель, решение) по уровням; решение None означает, что уровень не сошелся
    и проход остановлен."""
    if start not in (None, "chain", "plaquette", "isotherm"):
        raise ValueError(f"неизвестный вид начального приближения {start!r}")
    jump = False
    if trajectory is None:
        if basics is None:
            raise ValueError("нужно задать trajectory или basics")
        if start == "isotherm":
            trajectory = [basics]
        elif start != "plaquette":
            trajectory = default_trajectory(basics, lattice)
        if trajectory is None:
            if start == "chain" or not (lattice.is_square or lattice.kind == "triangular"):
                raise ValueError("траектория для этого набора не очевидна: задайте ее явно (trajectory=[...])")
            jump = True; trajectory = [basics]
    elif start == "plaquette":
        jump = True; trajectory = [trajectory[-1]]
    if start == "isotherm":
        if m_fixed is not None or not ordered:
            raise ValueError('start="isotherm" служит для упорядоченного решения в заданном поле (ordered=True, без m_fixed)')
        jump = True; trajectory = [trajectory[-1]]
    out = []; prev = None; xi = None; say = Progress(verbose, "trajectory"); inner = bool(verbose)
    for level, bs in enumerate(trajectory):
        t0 = time.time()
        model = ((models[-1] if jump else models[level]) if models else
                 CVM(bs, lattice, symmetrize=symmetrize, engine=engine, verbose=inner,
                     weights=weights if level == len(trajectory) - 1 else None))
        if jump and start == "isotherm":
            r = solve_ok(model, beta, start="isotherm", h=h, m0=m0, res_ok=res_ok, verbose=inner, method=method)
            note = "walk along the isotherm from the pure phase"
        elif jump:
            kw = {"m_fixed": m_fixed} if m_fixed is not None else {"h": h}
            r = solve_ok(model, beta, start="plaquette", m0=m0 if ordered else 0.0, res_ok=res_ok, max_passes=max_passes,
                         verbose=inner, method=method, **kw)
            note = ("2x2 solution spread over the plaquettes" if lattice.is_square
                    else "triangle solution spread over the triangles")
        elif prev is None and m_fixed is not None:
            r = solve_ok(model, beta, m_fixed=m_fixed, res_ok=res_ok, verbose=inner, method=method)
            note = "first level" + (" (algebraic)" if model.is_plaquette else "")
        elif prev is None:
            r = None
            for hh in ((h,) if (model.is_plaquette or not ordered) else (0.3, 0.1, 0.03, h)):
                r = solve_ok(model, beta, h=max(hh, h), xi0=None if r is None else r.xi, m0=m0 if ordered else 0.0,
                             res_ok=res_ok, verbose=inner, method=method)
                if r is None:
                    break
            note = "first level" + (" (algebraic)" if model.is_plaquette else "")
        else:
            x0 = model.start_from(prev, xi)
            kw = {"m_fixed": m_fixed} if m_fixed is not None else {"h": h}
            r = solve_ok(model, beta, xi0=x0, res_ok=res_ok, max_passes=max_passes, verbose=inner, method=method, **kw)
            note = f"start m = {x0[1]:.6f}, admixture {model.start_mix:.1e}"
        sizes = "+".join(str(len(b)) for b in bs)
        say(f"level {level + 1}/{len(trajectory)} ({sizes} sites, {model.n_unknowns} unknowns): {note}; "
            + (f"m = {abs(r.m):.8f}, beta f = {r.beta_f:.10f}, Newton {r.iterations}, CG {r.n_cg}, max|R| {r.residual:.0e}"
               if r else "no solution"))
        out.append((model, r))
        if r is None:
            break
        prev, xi = model, r.xi
    return out
