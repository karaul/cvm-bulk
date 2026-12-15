"""cvm_bulk: кластерный вариационный метод для однородной фазы на квадратной, простой кубической
и плоской треугольной решетках.

Геометрия и обертка - на Питоне; тяжелая итерационная часть по выбору - на numpy или в ядре на Фортране."""
from .lattice import Lattice, moebius, sum_rules, normalize, planar_group, matrix_op, norm
from .shapes import box, rect, star, cross, remove, from_ascii, to_ascii, triangle, tri, trapezoid, disk, hexagon, to_tikz, overlap
from .solver import CVM, Result, Divergence, solve_ok, critical_point
from .kernel import fwht, find_library
from .chain import default_trajectory, solve_along
from .isotherm import field_walk, Walk
from .latex import cluster_tikz, entropy_latex, entropy_terms, PREAMBLE as LATEX_PREAMBLE
from . import exact, progress, plaquette

__version__ = "0.4.4"
