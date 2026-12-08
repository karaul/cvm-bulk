"""Промежуточный вывод долгих операций.

verbose = True  (по умолчанию) - строки хода счета печатаются, как только операция длится дольше
                 DELAY секунд (накопленные к этому моменту строки выводятся сразу все); быстрые
                 операции остаются молчаливыми;
verbose = "all" - все строки печатаются сразу;
verbose = False - ничего не печатается.
"""
from __future__ import annotations
import time

DELAY = 5.0          # с какой длительности операция считается долгой, секунд


class Progress:
    def __init__(self, verbose, label, delay=None):
        self.verbose = verbose; self.label = label; self.t0 = time.time()
        self.delay = DELAY if delay is None else delay; self.buffer = []; self.open = verbose == "all"

    def elapsed(self):
        return time.time() - self.t0

    def __call__(self, text):
        if not self.verbose:
            return
        line = f"[{self.label} {self.elapsed():7.1f} s] {text}"
        if not self.open and self.elapsed() >= self.delay:
            self.open = True
            for old in self.buffer:
                print(old, flush=True)
            self.buffer = []
        if self.open:
            print(line, flush=True)
        else:
            self.buffer.append(line)
            if len(self.buffer) > 200:
                self.buffer.pop(0)
