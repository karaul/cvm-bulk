"""Сборка ядра: python3 native/build.py [fortran|c]
Без аргумента берется gfortran, если он есть, иначе gcc (двойник на C с тем же интерфейсом).
Библиотека кладется в cvm_bulk/ рядом с kernel.py, где ее ищет обертка."""
import os, shutil, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
dst = os.path.join(here, "..", "cvm_bulk")
ext = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
lib = os.path.join(dst, "libcvm_kernel." + ext)
want = sys.argv[1] if len(sys.argv) > 1 else ("fortran" if shutil.which("gfortran") else "c")
if want == "fortran":
    cmd = ["gfortran", "-O3", "-shared", "-fPIC", "-J", here, "-o", lib, os.path.join(here, "cvm_kernel.f90")]
else:
    cmd = [os.environ.get("CC", "gcc"), "-O3", "-shared", "-fPIC", "-o", lib, os.path.join(here, "cvm_kernel.c"), "-lm"]
print(" ".join(cmd)); subprocess.check_call(cmd); print("built", os.path.normpath(lib), f"({want})")
