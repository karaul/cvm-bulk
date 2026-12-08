"""Эталонные значения."""
import numpy as np

BETA_C_2D = 0.5 * np.log(1 + np.sqrt(2))      # квадратная решетка, Онсагер: 0.440687
K_C_3D = 0.22165                              # простая кубическая решетка, лучшие оценки (см. cond-mat/9910294)


def magnetization_2d(beta):
    """Спонтанная намагниченность модели Изинга на квадратной решетке (Янг)."""
    return float((1 - np.sinh(2 * beta) ** -4) ** 0.125) if beta > BETA_C_2D else 0.0


BETA_C_TRIANGULAR = 0.25 * np.log(3.0)        # треугольная решетка: 0.274653


def magnetization_triangular(beta):
    """Спонтанная намагниченность модели Изинга на треугольной решетке (Поттс, 1952):
    m^8 = 1 - 16 x^6 / ((1 + 3 x^2)(1 - x^2)^3), x = exp(-2 beta)."""
    if beta <= BETA_C_TRIANGULAR:
        return 0.0
    x = np.exp(-2.0 * beta)
    return float((1 - 16 * x ** 6 / ((1 + 3 * x * x) * (1 - x * x) ** 3)) ** 0.125)
