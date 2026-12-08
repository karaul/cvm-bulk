"""Решатель КВМ в базисе Адамара: метод Ньютона-Крылова без матрицы якобиана.

Неизвестные - корреляционные факторы xi_nu по типам подкластеров; уравнения
R_nu = Delta eta_nu + beta v_nu = 0, где R_nu - градиент beta f по xi_nu. Внешний шаг Ньютона
xi -> xi + lam d; направление d находится из J d = -R методом сопряженных градиентов, в котором
якобиан участвует только как оператор (прямой проход), а предобусловливателем служит обратный проход.
Шаг lam укорачивается, пока есть theta <= 0 или beta f не убывает.

Кроме того, есть два других метода решения (параметр method функции solve): "full" - метод Ньютона
с собранным якобианом и прямым разложением (Холецкий, при неположительной определенности LU),
и "natural" - естественная итерация.

Начальное приближение (параметр start функции solve): для приближения 2x2 на квадратной решетке берется
алгебраическое решение (модуль plaquette), так что итерации не нужны; для большего кластера то же решение
можно разложить по его плакетам (start="plaquette"); иначе холодный старт либо перенос решения меньшего
приближения (start_from, траектория в chain.py).

Решатель не зависит от размерности решетки: вся геометрия берется из объекта Lattice.
Тяжелая часть (проходы и цикл сопряженных градиентов) вынесена в ядро, см. kernel.py:
    CVM(basics, lattice, engine="numpy")    - все на numpy;
    CVM(basics, lattice, engine="fortran")  - ядро на Фортране (скомпилированная библиотека).
Обозначения: beta = beta*J (в 3D это K), поле h в единицах J.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .kernel import Tables, make_kernel, fwht
from .progress import Progress
from .shapes import box
from .lattice import normalize
from . import plaquette


class Divergence(RuntimeError):
    pass


@dataclass
class Result:
    xi: np.ndarray
    beta: float
    h: float
    iterations: int
    residual: float            # max |R_nu|
    converged: bool
    min_theta: float           # наименьшая вероятность за все итерации (по всем кластерам)
    n_damped: int              # сколько раз пришлось укоротить шаг
    n_cg: int                  # всего проходов сопряженных градиентов
    floor: bool                # True: невязка уперлась в округление (шаг меньше xtol)
    beta_f: float
    method: str = "newton"   # "newton" (Ньютон-Крылов), "full" (Ньютон с собранным якобианом) или "natural"
    history: list = field(default_factory=list)   # (it, max|R|, min theta, проходов CG, lam, beta f)
    info: dict = field(default_factory=dict)      # method="full": размер якобиана, определенность, время

    @property
    def m(self):
        return float(self.xi[1])

    @property
    def passes(self):
        """Работа в сопоставимых единицах: проходы сопряженных градиентов либо шаги естественной итерации
        (один шаг естественной итерации стоит примерно как один проход)."""
        return self.n_cg if self.method == "newton" else self.iterations


TRIANGLES = [[(0, 0), (1, 0), (1, 1)], [(0, 0), (0, 1), (1, 1)]]      # элементарный треугольник в обеих ориентациях


class CVM:
    """Приближение КВМ, заданное списком базисных кластеров (списки узлов) на решетке lattice.

    symmetrize=True: к базисным кластерам добавляются все их образы под действием группы решетки.
    engine: "numpy", "fortran", "c", "native" или "auto" (см. kernel.make_kernel).
    fast_tables=False: таблицы типов строятся перебором подкластеров (медленный эталонный путь).
    weights: веса базисных кластеров, заданные вручную (None на месте кластера - обычное правило);
    коэффициенты перекрытий пересчитываются по рекурсии Мебиуса. Это не стандартный КВМ.
    verbose: True (по умолчанию) - ход долгих операций (построение таблиц, итерации Ньютона) печатается,
    как только операция длится дольше нескольких секунд; "all" - всегда; False - никогда. Это значение
    служит умолчанием для solve, critical_point и start_from этой модели (см. progress.py)."""

    def __init__(self, basics, lattice, name=None, symmetrize=False, engine="numpy", library=None, fast_tables=True, weights=None,
                 verbose=True):
        self.lattice = lattice; self.verbose = verbose
        say = Progress(verbose, "tables")
        if weights is not None and symmetrize:                     # вес кластера переносится на все его образы
            ws = []; out = []
            for b, w in zip(basics, weights):
                for img in lattice.images(b):
                    if img not in out:
                        out.append(img); ws.append(w)
            basics, weights = out, ws
        else:
            basics = lattice.symmetrized(basics) if symmetrize else [list(map(tuple, b)) for b in basics]
        self.basics = basics; self.weights = weights
        self.name = name or f"{len(basics)} basic cluster(s), {lattice.name}"
        canonical = lattice.canonical
        self.clusters = lattice.clusters_from_basics(basics, weights)   # [(узлы, a)], от больших к меньшим
        say(f"Moebius formula ready: {len(self.clusters)} clusters, largest {len(self.clusters[0][0])} sites")
        bkeys = {canonical(b) for b in basics}
        host = [canonical(cells) in bkeys for cells, _ in self.clusters]
        a = [float(coef) for _, coef in self.clusters]
        # Таблицы "подкластер -> тип". Быстрый путь: коды типов считаются векторно на сетке L^d;
        # если сетка не помещается в 64 бита (длинные полосы), типы находятся перебором подкластеров.
        # Сетка должна вмещать любой образ кластера под действием группы (на треугольной решетке поворот
        # на 60 градусов меняет протяженность; для знаковых перестановок она та же, что у самого кластера).
        L = max(lattice.extent(cells) for cells, _ in self.clusters)
        self.grid = L if (fast_tables and L ** lattice.dim <= 64) else None
        self.reg = {}                                              # ключ типа -> номер типа
        if self.grid:
            key = lambda cells: int(lattice.subset_codes(cells, L)[-1]) if cells else 0
        else:
            key = canonical
        self._key = key
        self.reg[key([])] = 0; self.reg[key([lattice.origin])] = 1
        # типы пар ближайших соседей, по одному на направление решетки (при полной симметрии все равны 2)
        self.pair_types = [self.reg.setdefault(key(b), len(self.reg)) for b in lattice.bonds]
        tabs = []
        for cells, _ in self.clusters:
            n = len(cells)
            if self.grid:
                codes = lattice.subset_codes(cells, L)
                uniq, first, inv = np.unique(codes, return_index=True, return_inverse=True)
                ids = np.empty(uniq.size, dtype=np.int64)
                for j in np.argsort(first):                        # новые типы нумеруются в порядке появления
                    ids[j] = self.reg.setdefault(int(uniq[j]), len(self.reg))
                t = ids[inv]
            else:
                t = np.empty(1 << n, dtype=np.int64)
                for s in range(1 << n):
                    t[s] = self.reg.setdefault(canonical([cells[k] for k in range(n) if s >> k & 1]), len(self.reg))
            tabs.append(t)
            say(f"cluster {len(tabs)}/{len(self.clusters)} ({n} sites): types so far {len(self.reg)}")
        self.ntypes = len(self.reg)
        self.n_unknowns = self.ntypes - 1
        w = [np.bincount(t, minlength=self.ntypes).astype(float) for t in tabs]
        self.size = np.zeros(self.ntypes, dtype=int)                # число узлов в подкластере типа
        for t in tabs:
            self.size[t] = np.array([bin(x).count("1") for x in range(256)])[
                np.arange(t.size)[:, None] >> np.arange(0, 64, 8) & 255].sum(axis=1)
        W = sum(a[i] * w[i] for i in range(len(tabs)) if host[i])        # вес типа в поправке eta
        Wavg = sum(w[i] for i in range(len(tabs)) if host[i])            # число размещений типа в базисных
        if not (W[1:] > 0).all():
            raise ValueError("каждый тип должен помещаться в базисный кластер с положительным весом")
        self.tables = Tables(tabs, a, host, W, Wavg, self.ntypes)
        self.set_engine(engine, library)

    def set_engine(self, engine, library=None):
        self.kernel = make_kernel(engine, self.tables, library)
        self.engine = self.kernel.name
        return self

    # ---------------------------------------------------------------- вспомогательное
    def type_of(self, cells):
        """Номер типа подкластера (None, если он не помещается ни в один кластер приближения)."""
        return self.reg.get(self._key([tuple(c) for c in cells]))

    def bare(self, beta, h):
        v = np.zeros(self.ntypes); v[1] = -beta * h
        for p in self.pair_types:                 # -J на каждую связь: z/2 связей на узел
            v[p] -= beta
        return v

    @property
    def is_plaquette(self):
        """Приближение элементарного кольца со стандартными числами учета, для которого есть алгебраическое
        решение (модуль plaquette): 2x2 на квадратной решетке либо элементарный треугольник в обеих
        ориентациях на треугольной."""
        if self.weights is not None:
            return False
        if self.lattice.is_square:
            return len(self.basics) == 1 and sorted(normalize(self.basics[0])) == sorted(box(2, 2))
        if self.lattice.kind == "triangular":
            return {normalize(b) for b in self.basics} == {normalize(b) for b in TRIANGLES}
        return False

    def plaquette_start(self, beta, h=0.0, m0=0.0, m_fixed=None):
        """Начальное приближение из алгебраического решения приближения элементарного кольца (2x2 на квадратной
        решетке, треугольник на треугольной) при тех же beta и h (или при той же намагниченности m_fixed);
        ветвь выбирается по m0, как в plaquette.solution.

        Для самого приближения кольца это точное решение. Для большего кластера решение раскладывается
        по его плакетам (треугольникам): ln theta кластера = сумма ln theta колец - сумма ln theta общих связей
        + сумма ln theta общих узлов (перенос start_from одним шагом, без промежуточных уровней).
        plaquette.NoPlaquetteSolution, если у приближения кольца решения нет."""
        if not (self.lattice.is_square or self.lattice.kind == "triangular"):
            raise ValueError(f"алгебраическое решение есть только для квадратной и треугольной решеток, а здесь {self.lattice.name}: "
                             "задайте start=\"cold\" или начальное приближение xi0")
        small = self if self.is_plaquette else self._plaquette_model()
        sol = plaquette.solution(beta, h=h, m0=m0, m_fixed=m_fixed, z=self.lattice.coordination)
        tabs = small.tables.blocks(small.tables.tab)
        # все базисные кольца: при пониженной группе решетки треугольники двух ориентаций - разные типы
        num = np.zeros(small.ntypes); den = np.zeros(small.ntypes)
        for (cells, _), tab, host in zip(small.clusters, tabs, small.tables.host):
            if host:
                val = fwht(plaquette.cluster_probabilities(cells, sol["p"], sol["q"], self.lattice.is_bond))
                num += np.bincount(tab, weights=val, minlength=small.ntypes); den += np.bincount(tab, minlength=small.ntypes)
        xi4 = num / np.maximum(den, 1)
        xi4[0] = 1.0
        xi = xi4 if small is self else self.start_from(small, xi4)
        if sol["gamma"] == 1.0:                          # симметричное решение: нечетные корреляторы точные нули
            xi[self.size % 2 == 1] = 0.0
        return xi

    def _plaquette_model(self):
        if getattr(self, "_plaquette", None) is None:
            if self.lattice.is_square:
                self._plaquette = CVM([box(2, 2)], self.lattice, name="2x2", engine="numpy", verbose=False)
            else:
                self._plaquette = CVM(TRIANGLES, self.lattice, name="triangle", engine="numpy", verbose=False)
        return self._plaquette

    def initial_state(self, beta, h=0.0, xi0=None, m0=0.0, m_fixed=None, start=None):
        """Начальное приближение и его вид: (xi, "given" | "algebraic" | "plaquette" | "cold").
        Правила описаны в solve (параметр start)."""
        if xi0 is not None:
            return np.array(xi0, dtype=float), "given"
        if start not in (None, "cold", "plaquette"):
            raise ValueError(f"неизвестный вид начального приближения {start!r}")
        fixed = m_fixed is not None
        if start == "plaquette" or (start is None and self.is_plaquette):
            try:
                xi = self.plaquette_start(beta, h=0.0 if fixed else h, m0=m0, m_fixed=m_fixed)
                return xi, "algebraic" if self.is_plaquette else "plaquette"
            except plaquette.NoPlaquetteSolution as ex:
                if start == "plaquette":
                    raise Divergence(f"{self.name}: {ex}")
        return self.cold_start(m_fixed if fixed else m0), "cold"

    def cold_start(self, m0=0.0):
        """Некоррелированное состояние с намагниченностью m0."""
        xi = float(m0) ** self.size
        xi[0] = 1.0
        return xi

    def beta_f(self, xi, beta, h):
        ev = self.kernel.forward(np.asarray(xi, float), self.bare(beta, h))
        return None if ev is None else ev[2]

    def solve_natural(self, beta, h=0.0, xi0=None, m0=0.0, m_fixed=None, tol=1e-10, maxit=2000000, relax=1.0,
                      keep_history=False, verbose=None, start=None):
        """Естественная итерация (в духе Кикучи) в переменных xi.

        Шаг: эффективные поля меньших кластеров берутся с текущего шага, поля базисных кластеров
        подбираются так, чтобы уравнения выполнились: ln theta_new = ln theta - D[(R / W)] для каждого
        базисного кластера (W - вес типа в базисных кластерах), затем нормировка. Согласование одинаковых
        подкластеров в разных местах кластера обеспечивается не множителями Лагранжа, как в исходной схеме,
        а усреднением корреляторов по размещениям типа; неподвижная точка та же, что у метода Ньютона.
        Длина шага выбирается так, чтобы вероятности оставались положительными, а свободная энергия
        убывала (полный шаг lam = 1 есть исходная итерация; для полос шире 2x2 он часто слишком велик).
        relax < 1 - верхняя граница шага. Сходимость линейная и замедляется у критической точки.
        Проверено для наборов с одним базисным кластером (полосы, прямоугольники)."""
        fixed = m_fixed is not None
        if fixed:
            h = 0.0
        xi, start_kind = self.initial_state(beta, h, xi0, m0, m_fixed, start)
        if fixed:
            xi[1] = m_fixed
        bare = self.bare(beta, h); K = self.kernel; T = self.tables
        tabs = T.blocks(T.tab); hosts = [b for b in range(T.nclus) if T.host[b]]
        # суммарный спин конфигурации каждого базисного кластера (бит 1 = спин -1): нужен при фиксированной m
        spin = {b: (len(self.clusters[b][0]) - 2.0 * np.array([bin(x).count("1") for x in range(tabs[b].size)]))
                for b in hosts} if fixed else {}
        say = Progress(self.verbose if verbose is None else verbose,
                       f"natural iteration beta={beta:.6g}" + (f" m={m_fixed:.3g}" if fixed else f" h={h:.3g}"))

        def ev_(x):
            e = K.forward(x, bare)
            if e is None:
                return None
            th_, R_, F_, mn_ = e
            R_[0] = 0.0; g1 = R_[1]
            if fixed:
                R_[1] = 0.0
            return th_, R_, F_, mn_, g1

        cur = ev_(xi)
        if cur is None:
            raise Divergence(f"{self.name}: начальное приближение с неположительными theta")
        th, R, F, mn, g1 = cur
        hist, min_theta, n_damped, lam_prev = [], mn, 0, relax

        def done(it, res, conv):
            return Result(xi, beta, g1 / beta if fixed else h, it, res, conv, min_theta, n_damped, 0, False, F, "natural", hist,
                          {"start": start_kind})

        for it in range(maxit + 1):
            res = float(np.abs(R).max())
            if keep_history:
                hist.append((it, res, mn, 0, lam_prev, F))
            if it % 200 == 0:
                say(f"step {it}: max|R| = {res:.1e}, min theta = {mn:.1e}, beta f = {F:.10f}")
            if res < tol or it == maxit:
                return done(it, res, res < tol)
            rw = R / T.W; rw[0] = 0.0
            num = np.zeros(self.ntypes)
            for b in hosts:
                tb = tabs[b]; lt = np.log(th[T.off[b]:T.off[b + 1]]) - fwht(rw[tb])
                p = np.exp(lt - lt.max()); p /= p.sum()
                if fixed:                                   # однородное поле c подбирается так, чтобы <sigma> = m_fixed
                    S = spin[b]; nb = len(self.clusters[b][0])
                    for _ in range(50):
                        mean = float(p @ S); f = mean / nb - m_fixed
                        if abs(f) < 1e-15:
                            break
                        var = float(p @ (S * S)) - mean * mean
                        q = p * np.exp(-(f * nb / var) * S); p = q / q.sum()
                num += np.bincount(tb, weights=fwht(p), minlength=self.ntypes)
            prop = num / T.Wavg; prop[0] = 1.0
            if fixed:
                prop[1] = m_fixed
            # длина шага: свободная энергия должна убывать (направление шага - направление спуска);
            # у самой точки равновесия, где убыль ниже округления, шаг прежней длины принимается как есть
            d = prop - xi; slope = float(R @ d); new = None
            lam = min(relax, 2.0 * lam_prev) if it % 20 == 0 else lam_prev      # изредка проба более длинного шага
            while lam > 1e-9:
                trial = xi + lam * d
                ev = ev_(trial)
                ok = ev is not None
                if ok:
                    if abs(lam * slope) > 1e-13 * (1 + abs(F)):
                        ok = ev[2] < F                   # beta f должна убывать
                    else:                                # убыль ниже округления: невязка не должна расти
                        ok = np.linalg.norm(ev[1]) <= np.linalg.norm(R)
                        if not ok and lam < 1e-3:        # очень короткий шаг: принять, чтобы не застрять
                            ok = np.linalg.norm(ev[1]) <= 2.0 * np.linalg.norm(R)
                if ok:
                    new = (trial, ev); break
                lam *= 0.5; n_damped += 1
            if new is None:
                if res < 1e-7:                           # дальше только шум округления
                    return done(it, res, True)
                raise Divergence(f"{self.name}: естественная итерация: шаг не найден на итерации {it} (max|R| = {res:.1e})")
            lam_prev = lam
            xi, (th, R, F, mn, g1) = new
            min_theta = min(min_theta, mn)
        raise AssertionError

    # ---------------------------------------------------------------- перенос решения с меньшего кластера
    def cluster_theta(self, cells, xi):
        """Вероятности 2^n конфигураций области cells по решению xi этого приближения: theta = D xi / 2^n.
        Область должна помещаться в один из кластеров приближения (все ее подкластеры должны иметь тип)."""
        cells = [tuple(c) for c in cells]; n = len(cells)
        if self.grid:
            codes = self.lattice.subset_codes(cells, self.grid)
            uniq, inv = np.unique(codes, return_inverse=True)
            ids = np.array([self.reg.get(int(u), -1) for u in uniq], dtype=np.int64)
            t = ids[inv]
        else:
            t = np.array([self.reg.get(self._key([cells[k] for k in range(n) if s >> k & 1]), -1) for s in range(1 << n)])
        if (t < 0).any():
            raise ValueError("область не помещается в кластеры приближения, с которого переносится решение")
        return fwht(np.asarray(xi, float)[t]) / (1 << n)

    def regions_in(self, target):
        """Наибольшие части базисных кластеров этого приближения, помещающиеся в область target
        (целые кластеры, а если они не помещаются - их пересечения с областью), и их перекрытия
        с числами учета c (формула Мебиуса внутри области): [(узлы, c), ...]."""
        target = {tuple(c) for c in target}
        cand = set()
        for b in self.basics:
            for img in self.lattice.images(b):
                for q in img:
                    for p in target:
                        t = tuple(x - y for x, y in zip(p, q))
                        S = frozenset(tuple(x + d for x, d in zip(c, t)) for c in img) & target
                        if S:
                            cand.add(S)                     # часть базисного кластера, попавшая в область
        placed = {S for S in cand if not any(S < Sp for Sp in cand)}      # только наибольшие
        known = set(placed); frontier = list(placed)
        while frontier:
            new = []
            for S in frontier:
                for B in placed:
                    I = S & B
                    if I and I not in known:
                        known.add(I); new.append(I)
            frontier = new
        order = sorted(known, key=lambda S: (-len(S), sorted(S)))
        c = {}
        for S in order:
            c[S] = 1 - sum(c[Sp] for Sp in order if len(Sp) > len(S) and S < Sp)
        return [(sorted(S), v) for S, v in c.items() if v != 0]

    def start_from(self, small, xi_small):
        """Начальное приближение для этого приближения по решению xi_small меньшего приближения small.

        Вероятности каждого базисного кластера строятся как произведение вероятностей помещающихся
        в него кластеров меньшего приближения в степенях c ("старые эффективные поля eta сохранены,
        новые равны нулю"), поэтому они положительны при любом решении. Затем корреляторы усредняются
        по размещениям типа; если после усреднения вероятности редких конфигураций оказываются слабо
        отрицательными, добавляется малая примесь равномерного распределения (ее доля - в self.start_mix). Так расчет начинается на той же ветви (с той же намагниченностью),
        что и решение меньшего приближения."""
        num = np.zeros(self.ntypes); den = np.zeros(self.ntypes)
        tabs = self.tables.blocks(self.tables.tab); say = Progress(self.verbose, "start from smaller cluster")
        for (cells, _), tab, host in zip(self.clusters, tabs, self.tables.host):
            if not host:
                continue
            n = len(cells); regions = small.regions_in(cells)
            say(f"basic cluster of {n} sites: {len(regions)} regions of the smaller approximation")
            covered = set().union(*[set(map(tuple, r)) for r, _ in regions]) if regions else set()
            if covered != {tuple(c) for c in cells}:
                raise ValueError("кластеры меньшего приближения не покрывают базисный кластер")
            pos = {tuple(c): k for k, c in enumerate(cells)}
            sig = np.arange(1 << n, dtype=np.int64); logt = np.zeros(1 << n)
            for rc, c in regions:
                thr = small.cluster_theta(rc, xi_small)
                idx = np.zeros(1 << n, dtype=np.int64)
                for j, cell in enumerate(rc):
                    idx |= ((sig >> pos[tuple(cell)]) & 1) << j
                logt += c * np.log(thr[idx])
            th = np.exp(logt - logt.max()); th /= th.sum()
            num += np.bincount(tab, weights=fwht(th), minlength=self.ntypes)
            den += np.bincount(tab, minlength=self.ntypes)
        xi = num / np.maximum(den, 1); xi[0] = 1.0
        # Усреднение по размещениям может дать слабо отрицательные вероятности редких конфигураций.
        # Они устраняются примесью равномерного распределения с весом t: все корреляторы умножаются на 1 - t.
        worst = 0.0
        for tab, host in zip(tabs, self.tables.host):
            if host:
                worst = min(worst, float(fwht(xi[tab]).min()))          # = M * min theta
        t = min(0.5, -2.0 * worst) if worst < 0 else 0.0
        if t > 0:
            xi[1:] *= 1.0 - t
        self.start_mix = t                                              # доля примеси, для сведения
        return xi

    def entropy_formula(self):
        return " ".join(f"{t:+d} S[{len(c)}]" for c, _, _, t in self.lattice.classes(self.basics, self.weights))

    # ---------------------------------------------------------------- решение
    def solve(self, beta, h=0.0, xi0=None, m0=0.0, m_fixed=None, tol=1e-11, xtol=1e-12, maxit=200, cg_max=500,
              forcing=0.1, keep_history=True, max_passes=None, verbose=None, method="newton", start=None):
        """Равновесие при заданных beta и h, либо при фиксированной намагниченности m_fixed
        (тогда уравнение для xi_1 исключается, а поле находится после решения: h = Delta eta_1 / beta).
        Начальное приближение: xi0, если задано. Иначе по start: None - для приближения 2x2 на квадратной
        решетке алгебраическое решение (итераций тогда не нужно), для остальных холодный старт
        с намагниченностью m0; "plaquette" - алгебраическое решение 2x2, разложенное по плакетам кластера
        (см. plaquette_start); "cold" - холодный старт всегда. Вид старта записан в Result.info["start"].
        Останов: max|R| < tol, либо шаг меньше xtol (Result.floor = True).
        max_passes: предел суммарного числа проходов сопряженных градиентов (иначе Divergence).
        verbose: ход итераций Ньютона (None - как задано для модели).
        method: "newton" - метод Ньютона-Крылова (по умолчанию); "full" - метод Ньютона с собранным
        якобианом и прямым разложением (см. solve_full; cg_max, forcing и max_passes не используются);
        "natural" - естественная итерация (см. solve_natural; xtol, cg_max, forcing не используются).
        start="isotherm": ход вдоль изотермы от чистой фазы (модуль isotherm, функция field_walk): решение
        ведется из сильного поля к заданному h; ветвь выбирается знаком m0 (или поля, если m0 = 0). Надежный
        способ для упорядоченной фазы больших кластеров. Divergence, если ветвь обрывается раньше.
        Ход записан в Result.info["isotherm"] как список (h, m)."""
        if start == "isotherm" and xi0 is None:
            if m_fixed is not None:
                raise ValueError('start="isotherm" задает поле, а не намагниченность: уберите m_fixed')
            sign = 1 if (m0 > 0 or (m0 == 0 and h > 0)) else -1 if (m0 < 0 or h < 0) else 0
            if sign == 0:
                raise ValueError('start="isotherm": задайте ветвь знаком m0 (например m0=0.9)')
            from .isotherm import field_walk
            w = field_walk(self, beta, h=h, sign=sign, method=method, verbose=verbose)
            if not w.reached:
                raise Divergence(f"{self.name}: {w.note}")
            r = self.solve(beta, h=h, xi0=w.result.xi, tol=tol, xtol=xtol, maxit=maxit, cg_max=cg_max, forcing=forcing,
                           keep_history=keep_history, max_passes=max_passes, verbose=verbose, method=method)
            r.info["start"] = "isotherm"; r.info["isotherm"] = [(hh, q.m) for hh, q in w.points]
            r.info["isotherm_passes"] = w.passes
            return r
        if start == "isotherm":
            start = None
        if method == "full":
            return self.solve_full(beta, h=h, xi0=xi0, m0=m0, m_fixed=m_fixed, tol=tol, xtol=xtol, maxit=maxit,
                                   keep_history=keep_history, verbose=verbose, start=start)
        if method == "natural":
            return self.solve_natural(beta, h=h, xi0=xi0, m0=m0, m_fixed=m_fixed, tol=max(tol, 1e-10),
                                      maxit=max_passes or 2000000, keep_history=keep_history, verbose=verbose, start=start)
        if method != "newton":
            raise ValueError(f"неизвестный метод {method!r}")
        fixed = m_fixed is not None
        if fixed:
            h = 0.0
        xi, start_kind = self.initial_state(beta, h, xi0, m0, m_fixed, start)
        if fixed:
            xi[1] = m_fixed
        bare = self.bare(beta, h); K = self.kernel
        say = Progress(self.verbose if verbose is None else verbose,
                       f"solve beta={beta:.6g}" + (f" m={m_fixed:.3g}" if fixed else f" h={h:.3g}"))

        def ev_(x):
            e = K.forward(x, bare)
            if e is None:
                return None
            th_, R_, F_, mn_ = e
            R_[0] = 0.0
            g1 = R_[1]
            if fixed:
                R_[1] = 0.0
            return th_, R_, F_, mn_, g1

        cur = ev_(xi)
        if cur is None:
            raise Divergence(f"{self.name}: начальное приближение с неположительными theta")
        th, R, F, mn, g1 = cur
        hist, min_theta, n_damped, n_cg, lam, ncg = [], mn, 0, 0, 1.0, 0

        def done(it, res, conv, floor):
            return Result(xi, beta, g1 / beta if fixed else h, it, res, conv, min_theta, n_damped, n_cg, floor, F,
                          "newton", hist, {"start": start_kind})

        for it in range(maxit + 1):
            res = float(np.abs(R).max())
            if keep_history:
                hist.append((it, res, mn, ncg, lam, F))
            say(f"Newton {it}: max|R| = {res:.1e}, min theta = {mn:.1e}, CG passes {n_cg}, step {lam:.3g}, beta f = {F:.10f}")
            if res < tol or it == maxit:
                return done(it, res, res < tol, False)
            d, ncg = K.cg(th, R, fixed, forcing, cg_max)
            n_cg += ncg
            if max_passes is not None and n_cg > max_passes:       # бюджет работы на одну точку исчерпан
                raise Divergence(f"{self.name}: больше {max_passes} проходов (max|R| = {res:.1e})")
            if np.abs(d).max() < xtol:             # шаг ниже точности xi: невязка на пределе округления
                return done(it, res, True, True)
            # --- шаг с контролем theta > 0 и убывания beta f
            slope = float(R @ d); lam = 1.0; new = None
            while lam > 1e-12:
                trial = xi + lam * d
                ev = ev_(trial)
                ok = ev is not None
                if ok:
                    if abs(lam * slope) > 1e-11 * (1 + abs(F)):
                        ok = slope < 0 and ev[2] <= F + 1e-4 * lam * slope
                    else:
                        ok = np.linalg.norm(ev[1]) < np.linalg.norm(R)
                if ok:
                    new = (trial, ev); break
                lam *= 0.5; n_damped += 1
            if new is None:
                if res < min(1e-6, max(1e-7, 1e-14 / mn)):    # дальше только шум округления (~ eps / min theta), но не более 1e-6
                    return done(it, res, True, True)
                raise Divergence(f"{self.name}: шаг не найден на итерации {it} (max|R| = {res:.1e})")
            xi, (th, R, F, mn, g1) = new
            min_theta = min(min_theta, mn)
        raise AssertionError


    def solve_full(self, beta, h=0.0, xi0=None, m0=0.0, m_fixed=None, tol=1e-11, xtol=1e-12, maxit=200,
                   keep_history=True, verbose=None, start=None):
        """Метод Ньютона с собранным якобианом и прямым решением линейной системы (solve(..., method="full")).

        На каждой итерации якобиан J = d^2(beta f)/d xi d xi собирается по столбцам (произведение якобиана
        на единичные векторы), раскладывается и система J d = -R решается прямо. Сначала пробуется разложение
        Холецкого на месте; если якобиан не положительно определен (неустойчивое состояние, седло), нижний
        треугольник восстанавливается из верхнего и берется LU-разложение.
        Контроль шага: при положительно определенном якобиане тот же, что в методе Ньютона-Крылова
        (theta > 0 и убывание beta f); иначе требуется убывание нормы невязки, потому что решение тогда
        не минимум, а стационарная точка. Останов тот же: max|R| < tol либо шаг меньше xtol.
        Симметричное состояние (h = 0 и все нечетные корреляторы начального приближения равны нулю)
        решается в блоке четных типов: нечетные корреляторы остаются нулями, якобиан вдвое меньше.
        Память 8 m^2 байт, m - число неизвестных (2x8: 1.2 ГБ; 2x9 только в симметричном случае, 4.7 ГБ).
        Result.info: unknowns, symmetric, positive_definite (по последнему разложению), t_assemble, t_factor."""
        import time
        from scipy.linalg.lapack import dpotrf, dpotrs, dgetrf, dgetrs
        fixed = m_fixed is not None
        if fixed:
            h = 0.0
        xi, start_kind = self.initial_state(beta, h, xi0, m0, m_fixed, start)
        if fixed:
            xi[1] = m_fixed
        bare = self.bare(beta, h); K = self.kernel; nt = self.ntypes
        say = Progress(self.verbose if verbose is None else verbose,
                       f"solve(full) beta={beta:.6g}" + (f" m={m_fixed:.3g}" if fixed else f" h={h:.3g}"))
        odd = self.size % 2 == 1
        symmetric = h == 0.0 and not np.any(xi[odd])
        free = np.ones(nt, dtype=bool); free[0] = False
        if fixed:
            free[1] = False
        if symmetric:
            free &= ~odd
        idx = np.where(free)[0]; m = len(idx)
        need = 8.0 * m * m / 2**30; avail = _available_gb()
        if need > 0.9 * avail:
            raise MemoryError(f"{self.name}: якобиану {m} x {m} нужно {need:.1f} ГБ, доступно {avail:.1f} ГБ; "
                              f'используйте method="newton"')

        def ev_(x):
            e = K.forward(x, bare)
            if e is None:
                return None
            th_, R_, F_, mn_ = e
            R_[0] = 0.0
            g1 = R_[1]
            if fixed:
                R_[1] = 0.0
            if symmetric:
                R_[odd] = 0.0
            return th_, R_, F_, mn_, g1

        cur = ev_(xi)
        if cur is None:
            raise Divergence(f"{self.name}: начальное приближение с неположительными theta")
        th, R, F, mn, g1 = cur
        hist, min_theta, n_damped, lam = [], mn, 0, 1.0
        info = {"start": start_kind, "unknowns": m, "symmetric": bool(symmetric), "positive_definite": None,
                "t_assemble": 0.0, "t_factor": 0.0}

        def done(it, res, conv, floor):
            return Result(xi, beta, g1 / beta if fixed else h, it, res, conv, min_theta, n_damped, 0, floor, F,
                          "full", hist, info)

        for it in range(maxit + 1):
            res = float(np.abs(R).max())
            if keep_history:
                hist.append((it, res, mn, 0, lam, F))
            say(f"Newton {it}: max|R| = {res:.1e}, min theta = {mn:.1e}, step {lam:.3g}, beta f = {F:.10f}")
            if res < tol or it == maxit:
                return done(it, res, res < tol, False)
            # --- якобиан по столбцам; хранение по столбцам, чтобы разложение шло на месте
            t1 = time.time(); last = t1
            J = np.empty((m, m), order="F"); e = np.zeros(nt)
            for k, j in enumerate(idx):
                e[j] = 1.0; J[:, k] = K.jvp(th, e)[idx]; e[j] = 0.0
                if time.time() - last > 30:
                    last = time.time()
                    say(f"  Jacobian {m} x {m}: column {k + 1}, about {(last - t1) / (k + 1) * (m - k - 1):.0f} s left")
            ta = time.time() - t1; t1 = time.time()
            diag = J.diagonal().copy()
            c, bad = dpotrf(J, lower=1, clean=0, overwrite_a=1)
            if bad == 0:
                dsub, _ = dpotrs(c, -R[idx], lower=1); pd = True
            else:                                  # не положительно определен: вернуть матрицу и разложить LU
                if np.shares_memory(c, J):         # разложение шло на месте и испортило нижний треугольник
                    for k in range(m):
                        J[k, k] = diag[k]; J[k + 1:, k] = J[k, k + 1:]
                del c
                c, piv, sing = dgetrf(J, overwrite_a=1)
                if sing > 0:
                    raise Divergence(f"{self.name}: якобиан вырожден на итерации {it} (max|R| = {res:.1e})")
                dsub, _ = dgetrs(c, piv, -R[idx]); pd = False
            tf = time.time() - t1
            info["positive_definite"] = pd; info["t_assemble"] += ta; info["t_factor"] += tf
            say(f"  Jacobian {m} x {m}: assembled {ta:.1f} s, factorized {tf:.1f} s, "
                + ("positive definite (Cholesky)" if pd else "not positive definite (LU)"))
            del J, c
            d = np.zeros(nt); d[idx] = np.asarray(dsub).reshape(-1)
            if not np.isfinite(d).all():
                raise Divergence(f"{self.name}: шаг Ньютона не конечен на итерации {it}")
            if np.abs(d).max() < xtol:             # шаг ниже точности xi: невязка на пределе округления
                return done(it, res, True, True)
            # --- шаг с контролем theta > 0 и убывания beta f (либо нормы невязки, если состояние не минимум)
            slope = float(R @ d); lam = 1.0; new = None
            while lam > 1e-12:
                trial = xi + lam * d
                ev = ev_(trial)
                ok = ev is not None
                if ok:
                    if pd and abs(lam * slope) > 1e-11 * (1 + abs(F)):
                        ok = slope < 0 and ev[2] <= F + 1e-4 * lam * slope
                    else:
                        ok = np.linalg.norm(ev[1]) < np.linalg.norm(R)
                if ok:
                    new = (trial, ev); break
                lam *= 0.5; n_damped += 1
            if new is None:
                if res < min(1e-6, max(1e-7, 1e-14 / mn)):    # дальше только шум округления (~ eps / min theta), но не более 1e-6
                    return done(it, res, True, True)
                raise Divergence(f"{self.name}: шаг не найден на итерации {it} (max|R| = {res:.1e})")
            xi, (th, R, F, mn, g1) = new
            min_theta = min(min_theta, mn)
        raise AssertionError


def _available_gb():
    """Свободная память в ГБ (Linux); бесконечность, если узнать нельзя."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("inf")


def solve_ok(model, beta, res_ok=1e-8, **kw):
    """Решение с проверкой невязки; None, если решения нет."""
    try:
        r = model.solve(beta, **kw)
    except Divergence:
        return None
    return r if r.residual < res_ok else None


def _count(stats, r):
    if stats is not None:
        stats["points"] = stats.get("points", 0) + 1
        if r is not None:
            stats["passes"] = stats.get("passes", 0) + r.passes


def critical_point(model, start, step=0.01, stop=0.60, delta=1e-4, tol=1e-9, verbose=None, method="newton",
                   stats=None, xi0=None):
    """Критическое beta*J: проход от start с продолжением решения при малой фиксированной намагниченности
    delta до смены знака поля h (нуль обратной восприимчивости), затем деление пополам.
    Возвращает (beta_c, None) либо (None, (последнее beta с решением, h/m там, beta потери или None)).
    verbose: промежуточные шаги прохода и деления пополам (None - как задано для модели; True - печать,
    когда поиск длится дольше нескольких секунд; "all" - всегда; False - никогда).
    method: способ решения каждой точки, "newton" или "natural".
    stats: необязательный словарь; в него записываются число решенных точек и суммарное число проходов,
    а при успехе - решение на нижнем конце последнего интервала: stats["beta_lo"], stats["xi_lo"]
    (начальное приближение для дальнейших расчетов у критической точки).
    xi0: начальное приближение в точке start (например, решение меньшего кластера, перенесенное
    CVM.start_from); None - холодный старт."""
    verbose = model.verbose if verbose is None else verbose
    say = Progress(verbose, "critical point")
    inner = bool(verbose)            # внутри точек итерации Ньютона печатаются, только если точка сама считается долго
    xi = xi0; last = None; b = start
    while b < stop + 1e-9:
        r = solve_ok(model, b, m_fixed=delta, xi0=xi, verbose=inner, method=method)
        _count(stats, r)
        if r is None:
            say(f"scan beta = {b:.6f}: no solution" + (f" (last solution at {last[0]:.6f}, h/m = {last[1]:+.6f})" if last else ""))
            return None, (last[0] if last else None, last[1] if last else None, b)
        say(f"scan beta = {b:.6f}: h/m = {r.h / delta:+.6f}, CG passes {r.n_cg}")
        if r.h < 0:
            break
        xi = r.xi; last = (b, r.h / delta); b += step
    else:
        say(f"scan reached beta = {stop}: h/m stays positive, no transition")
        return None, (last[0], last[1], None)
    if last is None:
        raise ValueError("start лежит выше критической точки: при start поле уже отрицательно")
    lo, hi, xlo = last[0], b, xi
    say(f"sign change: beta_c is between {lo:.6f} and {hi:.6f}; bisection to width {tol:.0e}")
    k = 0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi); k += 1
        r = solve_ok(model, mid, m_fixed=delta, xi0=xlo, verbose=inner, method=method)
        _count(stats, r)
        if r is not None and r.h > 0:
            lo, xlo = mid, r.xi
        else:
            hi = mid
        say(f"bisection {k}: beta = {mid:.9f}, " + (f"h/m = {r.h / delta:+.3e}" if r is not None else "no solution")
            + f"; bracket [{lo:.9f}, {hi:.9f}], width {hi - lo:.1e}")
    say(f"beta_c = {0.5 * (lo + hi):.9f}")
    if stats is not None:
        stats["beta_lo"] = lo; stats["xi_lo"] = xlo
    return 0.5 * (lo + hi), None
