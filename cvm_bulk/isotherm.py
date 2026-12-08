"""Ход вдоль изотермы от чистой фазы: надежный способ получить упорядоченное решение.

Внутри бинодали решение при заданной плотности есть смесь "кластер целиком газ" и "кластер целиком жидкость",
ветви изотермы имеют точки поворота, и результат зависит от пути (Russ. J. Phys. Chem. A 97, 947 (2023)).
Холодный старт, перенос с меньшего кластера и разложение по плакетам начинают расчет прямо при h = 0, то есть
внутри этой области, и для больших кластеров могут не сойтись. Здесь путь другой:

    1) горячая точка beta_hot в сильном поле h0 (холодный старт с умеренной намагниченностью);
    2) в поле h0 по beta вверх до заданного: в поле перехода нет, решение меняется гладко;
    3) при заданном beta по полю от h0 к целевому h (обычно к нулю) с продолжением решения;
       предиктор по секущей, шаг по полю делится пополам при отказе итераций или при скачке на другую ветвь.

Это ветвь изотермы, идущая от чистой фазы; ее конец при h = 0 есть точка бинодали. Если ветвь обрывается раньше
(точка поворота), Walk.reached ложно, а Walk.h_end - поле, на котором это произошло.

    from cvm_bulk import field_walk
    w = field_walk(model, 0.30)             # ветвь m > 0 до h = 0
    w.result.m, w.reached, w.points         # решение, дошла ли ветвь, [(h, Result), ...]

То же через решатель: model.solve(beta, m0=0.9, start="isotherm").
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
from .progress import Progress


@dataclass
class Walk:
    """Итог хода вдоль изотермы."""
    beta: float
    points: list = field(default_factory=list)      # [(h, Result), ...] от h0 к цели
    reached: bool = False                            # дошла ли ветвь до целевого поля
    h_end: float = float("nan")                      # поле последней точки
    passes: int = 0                                  # суммарная работа (проходы)
    seconds: float = 0.0
    note: str = ""

    @property
    def result(self):
        """Решение в последней точке хода (None, если не получена и первая)."""
        return self.points[-1][1] if self.points else None


def _try(model, beta, h, xi0, m0, method, res_ok, walk):
    from .solver import Divergence
    try:
        r = model.solve(beta, h=h, xi0=xi0, m0=m0, start="cold" if xi0 is None else None, method=method, verbose=False)
    except Divergence:
        return None
    if r.converged and r.residual < res_ok:
        walk.passes += r.passes
        return r
    return None


def field_walk(model, beta, h=0.0, sign=1, h0=0.5, beta_hot=0.15, m_start=0.5, method="newton", res_ok=1e-6,
               verbose=None, cache=True):
    """Решение приближения model при заданных beta и h на ветви со знаком намагниченности sign (+1 или -1),
    полученное ходом вдоль изотермы от чистой фазы (см. описание модуля).

    h0:       поле, от которого начинается ход (в единицах J); если |h| >= h0, ход по полю не нужен.
    beta_hot: температура горячей точки; m_start: намагниченность холодного старта в ней.
    method:   метод решения каждой точки ("newton", "full", "natural").
    res_ok:   наибольшая невязка, при которой точка принимается.
    cache:    путь по beta в поле h0 запоминается в модели, и следующий вызов с большим beta продолжает его.
    verbose:  печать хода (None - как задано для модели).
    Возвращает Walk."""
    if sign not in (1, -1):
        raise ValueError("sign должен быть +1 или -1")
    beta = float(beta); h = float(h); t0 = time.time()
    if h * sign < 0:
        raise ValueError("целевое поле направлено против ветви: ход от чистой фазы до него не доходит через h = 0")
    say = Progress(model.verbose if verbose is None else verbose, "isotherm")
    walk = Walk(beta=beta); hs = max(float(h0), abs(h)) * sign; b0 = min(float(beta_hot), beta)
    store = model.__dict__.setdefault("_isotherm_paths", {}) if cache else {}
    path = store.setdefault((round(hs, 12), method), {})
    # 1) горячая точка
    known = [b for b in path if b <= beta + 1e-12]
    if known:
        b = max(known); x = path[b]
    else:
        r = _try(model, b0, hs, None, sign * m_start, method, res_ok, walk)
        if r is None:
            walk.note = f"горячая точка beta = {b0}, h = {hs} не получена"; walk.seconds = time.time() - t0
            return walk
        b = b0; x = r.xi; path[b] = x
        say(f"hot point beta = {b:.4f}, h = {hs:+.4f}: m = {r.m:+.6f}")
    # 2) по beta вверх в поле hs
    st = 0.01; r = None
    while b < beta - 1e-12 and st > 1e-5:
        bn = min(b + st, beta); q = _try(model, bn, hs, x, 0.0, method, res_ok, walk)
        if q is None:
            st *= 0.5; continue
        b = round(bn, 12); x = q.xi; r = q; path[b] = x
        say(f"path in beta at h = {hs:+.4f}: beta = {b:.5f}, m = {q.m:+.6f}")
    if b < beta - 1e-12:
        walk.note = f"путь по beta в поле {hs} остановился при beta = {b:.5f}"; walk.seconds = time.time() - t0
        return walk
    r = r or _try(model, beta, hs, x, 0.0, method, res_ok, walk)
    if r is None:
        walk.note = f"точка beta = {beta}, h = {hs} не получена"; walk.seconds = time.time() - t0
        return walk
    walk.points.append((hs, r)); walk.h_end = hs
    # 3) по полю к цели
    cur = hs; fac = 0.5; snap = 2e-3
    while abs(cur - h) > 0 and fac > 1e-3 and snap > 1e-9:
        d = abs(cur - h) * (1 - fac)
        last_step = d <= snap
        hn = h if last_step else h + sign * d
        guess = None
        if len(walk.points) > 1:
            (ha, ra), (hb, rb) = walk.points[-2], walk.points[-1]
            guess = rb.xi + (rb.xi - ra.xi) * ((hn - hb) / (hb - ha)); guess[0] = 1.0
        prev = walk.points[-1][1]
        q = (_try(model, beta, hn, guess, 0.0, method, res_ok, walk) if guess is not None else None) \
            or _try(model, beta, hn, prev.xi, 0.0, method, res_ok, walk)
        # Ветвь должна меняться непрерывно: поправка корректора не больше шага предиктора, иначе это скачок
        # на другую ветвь. Выше критической температуры m -> 0 вместе с h, это не скачок.
        jump = False
        if q is not None and guess is not None:
            jump = np.linalg.norm(q.xi - guess) > 1.0 * np.linalg.norm(guess - prev.xi) + 1e-6
        elif q is not None:
            jump = sign * q.m < 0.5 * sign * prev.m - 1e-9 and abs(hn) > 0.4 * abs(cur)
        if q is None or jump:
            if last_step:
                snap *= 0.1                       # последний шаг к цели слишком велик: подойти ближе
            else:
                fac *= 0.5
            continue
        cur = hn; walk.points.append((cur, q)); walk.h_end = cur; fac = min(0.5, fac * 1.5)
        say(f"beta = {beta:.5f}: h = {cur:+.6f}, m = {q.m:+.8f}")
    walk.reached = cur == h
    if not walk.reached:
        walk.note = f"ветвь от чистой фазы обрывается при h = {cur:+.6f}, m = {walk.points[-1][1].m:+.6f}"
    walk.seconds = time.time() - t0
    say(f"beta = {beta:.5f}: " + (f"reached h = {h:+.4f}, m = {walk.result.m:+.8f}" if walk.reached else walk.note)
        + f"; passes {walk.passes}, {walk.seconds:.0f}s")
    return walk
