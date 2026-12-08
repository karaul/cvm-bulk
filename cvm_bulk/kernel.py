"""Вычислительные ядра: четыре операции, на которые приходится почти все время счета.

    forward(xi, bare) -> (theta, G, F, min theta) или None  - прямой проход xi -> theta -> eta -> невязка;
    jvp(theta, v)     -> J v                                 - произведение якобиана на вектор;
    back(theta, r)    -> предобусловленная невязка           - обратный проход;
    cg(theta, R, fixed, forcing, cg_max) -> (d, число проходов) - шаг Ньютона J d = -R целиком.

NumpyKernel  - эталон на numpy, работает всегда.
NativeKernel - те же операции в скомпилированной библиотеке libcvm_kernel (Фортран, native/cvm_kernel.f90,
               либо двойник на C, native/cvm_kernel.c); внутренний цикл сопряженных градиентов целиком
               выполняется в ядре, Питон в нем не участвует.
Оба ядра получают одни и те же таблицы от геометрии и дают одинаковые результаты с точностью до округления.
"""
from __future__ import annotations
import ctypes, glob, os
import numpy as np


def fwht(x):
    """Быстрое преобразование Уолша-Адамара (ненормированное): y = D x."""
    y = np.array(x, dtype=float); n = y.size; h = 1
    while h < n:
        y = y.reshape(-1, 2, h)
        y = np.concatenate((y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]), axis=1).reshape(-1)
        h *= 2
    return y


class Tables:
    """Сквозная раскладка таблиц всех кластеров - общий вход обоих ядер."""

    def __init__(self, tabs, a, host, W, Wavg, ntypes):
        self.nclus = len(tabs); self.ntypes = int(ntypes)
        self.off = np.zeros(self.nclus + 1, dtype=np.int64)
        self.off[1:] = np.cumsum([t.size for t in tabs])
        self.tab = np.ascontiguousarray(np.concatenate(tabs), dtype=np.int64)
        self.a = np.ascontiguousarray(a, dtype=np.float64)
        self.host = np.ascontiguousarray(host, dtype=np.int32)
        self.W = np.ascontiguousarray(W, dtype=np.float64)
        self.Wavg = np.ascontiguousarray(Wavg, dtype=np.float64)
        self.W[0] = 1.0; self.Wavg[0] = 1.0            # тип 0 (пустой подкластер) в уравнениях не участвует

    def blocks(self, flat):
        return [flat[self.off[b]:self.off[b + 1]] for b in range(self.nclus)]


class NumpyKernel:
    name = "numpy"

    def __init__(self, tables: Tables):
        self.t = tables; self.tabs = tables.blocks(tables.tab)

    def forward(self, xi, bare):
        t = self.t
        th = [fwht(xi[tb]) / tb.size for tb in self.tabs]
        mn = min(float(x.min()) for x in th)
        if not mn > 0:
            return None
        G = bare.copy()
        for a, tb, x in zip(t.a, self.tabs, th):
            G = G + a * np.bincount(tb, weights=fwht(np.log(x)) / x.size, minlength=t.ntypes)
        return np.concatenate(th), G, float(xi @ G), mn

    def jvp(self, theta, v):
        t = self.t; out = np.zeros(t.ntypes)
        for a, tb, th in zip(t.a, self.tabs, t.blocks(theta)):
            out += a * np.bincount(tb, weights=fwht(fwht(v[tb]) / tb.size / th), minlength=t.ntypes) / tb.size
        out[0] = 0.0
        return out

    def back(self, theta, r):
        t = self.t; num = np.zeros(t.ntypes); rw = r / t.W; rw[0] = 0.0
        for hst, tb, th in zip(t.host, self.tabs, t.blocks(theta)):
            if hst:
                g = fwht(rw[tb]); g -= th @ g
                num += np.bincount(tb, weights=fwht(th * g), minlength=t.ntypes)
        out = num / t.Wavg; out[0] = 0.0
        return out

    def cg(self, theta, R, fixed, forcing, cg_max):
        def back(r_):
            z_ = self.back(theta, r_)
            if fixed:
                z_[1] = 0.0
            return z_

        def jvp(p_):
            q_ = self.jvp(theta, p_)
            if fixed:
                q_[1] = 0.0
            return q_

        d = np.zeros(self.t.ntypes); r = -R.copy(); z = back(r); p = z.copy()
        rz = float(r @ z); r0 = float(np.linalg.norm(r)); n = 0
        eta = min(forcing, np.sqrt(r0))
        while n < cg_max:
            Jp = jvp(p); pJp = float(p @ Jp); n += 1
            if pJp <= 0:                           # отрицательная кривизна: состояние неустойчиво
                if n == 1:
                    d = z.copy()
                break
            al = rz / pJp
            d += al * p; r -= al * Jp
            if np.linalg.norm(r) <= eta * r0:
                break
            z = back(r); rz_new = float(r @ z)
            p = z + (rz_new / rz) * p; rz = rz_new
        return d, n


def find_library(path=None):
    """Путь к libcvm_kernel: явный, из переменной CVM_KERNEL_LIB или рядом с этим файлом."""
    for cand in (path, os.environ.get("CVM_KERNEL_LIB")):
        if cand:
            return cand
    here = os.path.dirname(os.path.abspath(__file__))
    found = sorted(glob.glob(os.path.join(here, "libcvm_kernel.*")))
    return found[0] if found else None


class NativeKernel:
    """Ядро из скомпилированной библиотеки (Фортран или C). language: None - любая, "fortran" или "c"."""

    def __init__(self, tables: Tables, path=None, language=None):
        lib_path = find_library(path)
        if lib_path is None:
            raise OSError("библиотека libcvm_kernel не найдена: соберите ее (python3 native/build.py) "
                          "или укажите путь в переменной окружения CVM_KERNEL_LIB")
        lib = ctypes.CDLL(lib_path)
        lib.cvm_kernel_lang.restype = ctypes.c_int
        self.language = {1: "fortran", 2: "c"}[lib.cvm_kernel_lang()]
        if language and language != self.language:
            raise OSError(f"{lib_path} собрана из {self.language}, а запрошено ядро {language}")
        self.name = f"native ({self.language})"; self.path = lib_path
        self.t = tables; self.lib = lib
        I = ctypes.c_int; D = ctypes.c_double
        pl = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS"); pi = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        pd = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        P = ctypes.POINTER
        lib.cvm_forward.argtypes = [I, pl, pl, pd, I, pd, pd, pd, pd, P(D), P(D), P(I)]
        lib.cvm_jvp.argtypes = [I, pl, pl, pd, I, pd, pd, pd]
        lib.cvm_back.argtypes = [I, pl, pl, pi, I, pd, pd, pd, pd, pd]
        lib.cvm_cg.argtypes = [I, pl, pl, pd, pi, I, pd, pd, pd, pd, I, D, I, pd, P(I)]
        for f in (lib.cvm_forward, lib.cvm_jvp, lib.cvm_back, lib.cvm_cg):
            f.restype = None

    @staticmethod
    def _c(x):
        return np.ascontiguousarray(x, dtype=np.float64)

    def forward(self, xi, bare):
        t = self.t; theta = np.empty(t.tab.size); G = np.empty(t.ntypes)
        F = ctypes.c_double(); mn = ctypes.c_double(); ok = ctypes.c_int()
        self.lib.cvm_forward(t.nclus, t.off, t.tab, t.a, t.ntypes, self._c(xi), self._c(bare), theta, G,
                             ctypes.byref(F), ctypes.byref(mn), ctypes.byref(ok))
        return (theta, G, F.value, mn.value) if ok.value else None

    def jvp(self, theta, v):
        t = self.t; out = np.empty(t.ntypes)
        self.lib.cvm_jvp(t.nclus, t.off, t.tab, t.a, t.ntypes, self._c(theta), self._c(v), out)
        return out

    def back(self, theta, r):
        t = self.t; out = np.empty(t.ntypes)
        self.lib.cvm_back(t.nclus, t.off, t.tab, t.host, t.ntypes, t.W, t.Wavg, self._c(theta), self._c(r), out)
        return out

    def cg(self, theta, R, fixed, forcing, cg_max):
        t = self.t; d = np.empty(t.ntypes); n = ctypes.c_int()
        self.lib.cvm_cg(t.nclus, t.off, t.tab, t.a, t.host, t.ntypes, t.W, t.Wavg, self._c(theta), self._c(R),
                        int(bool(fixed)), float(forcing), int(cg_max), d, ctypes.byref(n))
        return d, n.value


def make_kernel(engine, tables, path=None):
    """engine: "numpy" - эталон; "fortran" - библиотека из native/cvm_kernel.f90; "c" - ее двойник на C;
    "native" - любая найденная библиотека; "auto" - библиотека, если есть, иначе numpy."""
    if engine == "numpy":
        return NumpyKernel(tables)
    if engine in ("fortran", "c"):
        return NativeKernel(tables, path, language=engine)
    if engine == "native":
        return NativeKernel(tables, path)
    if engine == "auto":
        try:
            return NativeKernel(tables, path)
        except OSError:
            return NumpyKernel(tables)
    raise ValueError(f"неизвестное ядро {engine!r}")
