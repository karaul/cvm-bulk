! Ядро КВМ на Фортране: самая тяжелая, итерационная часть расчета.
! Обертка и геометрия остаются на Питоне (пакет cvm_bulk); ядро вызывается через интерфейс C
! (bind(C)), поэтому для обертки безразлично, собрана библиотека из этого файла или из
! двойника native/cvm_kernel.c.
!
! Раскладка данных (общая для всех процедур, индексы с нуля, как в Питоне):
!   nclus          - число кластеров с ненулевым коэффициентом;
!   off(0:nclus)   - начало блока кластера b в сквозных массивах; длина блока M_b = off(b+1)-off(b) = 2**n_b;
!   tab(off(b)+s)  - тип (с нуля) подкластера s кластера b; s - битовая маска занятых узлов;
!   a(b)           - коэффициент Мебиуса (сумма по ориентациям);
!   host(b)        - 1, если кластер базисный;
!   theta          - вероятности конфигураций всех кластеров подряд, в той же раскладке.
!
! Сборка:  gfortran -O3 -shared -fPIC -o libcvm_kernel.so cvm_kernel.f90
module cvm_kernel
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double
  implicit none
  private
  public :: cvm_kernel_lang, cvm_forward, cvm_jvp, cvm_back, cvm_cg

contains

  ! Быстрое преобразование Уолша-Адамара на месте (ненормированное): x <- D x
  subroutine fwht(x, n)
    integer(c_int64_t), intent(in) :: n
    real(c_double), intent(inout) :: x(0:n-1)
    integer(c_int64_t) :: h, i, j
    real(c_double) :: u, v
    h = 1
    do while (h < n)
      do i = 0, n - 1, 2 * h
        do j = i, i + h - 1
          u = x(j); v = x(j + h)
          x(j) = u + v; x(j + h) = u - v
        end do
      end do
      h = 2 * h
    end do
  end subroutine fwht

  function max_block(nclus, off) result(m)
    integer(c_int), intent(in) :: nclus
    integer(c_int64_t), intent(in) :: off(0:nclus)
    integer(c_int64_t) :: m
    integer(c_int) :: b
    m = 0
    do b = 0, nclus - 1
      m = max(m, off(b + 1) - off(b))
    end do
  end function max_block

  ! 1 - Фортран, 2 - C
  function cvm_kernel_lang() bind(C, name="cvm_kernel_lang") result(k)
    integer(c_int) :: k
    k = 1
  end function cvm_kernel_lang

  ! Прямой проход: theta = D xi / 2^n, eta = D ln(theta) / 2^n,
  ! G_nu = bare_nu + sum_b a_b sum_{s в nu} eta_b(s), F = sum_nu xi_nu G_nu, mn = наименьшая theta.
  ! ok = 0, если есть theta <= 0 (тогда G и F не определены).
  subroutine cvm_forward(nclus, off, tab, a, ntypes, xi, bare, theta, g, f, mn, ok) bind(C, name="cvm_forward")
    integer(c_int), value :: nclus, ntypes
    integer(c_int64_t), intent(in) :: off(0:nclus), tab(0:*)
    real(c_double), intent(in) :: a(0:nclus-1), xi(0:ntypes-1), bare(0:ntypes-1)
    real(c_double), intent(inout) :: theta(0:*)
    real(c_double), intent(out) :: g(0:ntypes-1), f, mn
    integer(c_int), intent(out) :: ok
    real(c_double), allocatable :: w(:)
    integer(c_int64_t) :: m, s, o
    integer(c_int) :: b, k
    real(c_double) :: c, lo
    lo = huge(1.0_c_double)
    do b = 0, nclus - 1
      o = off(b); m = off(b + 1) - o
      do s = 0, m - 1
        theta(o + s) = xi(tab(o + s))
      end do
      call fwht(theta(o), m)
      do s = 0, m - 1
        theta(o + s) = theta(o + s) / real(m, c_double)
        if (.not. (theta(o + s) >= lo)) lo = theta(o + s)
      end do
    end do
    mn = lo; f = 0.0_c_double
    if (lo > 0.0_c_double) then
      ok = 1
    else
      ok = 0
      return
    end if
    allocate(w(0:max_block(nclus, off) - 1))
    do k = 0, ntypes - 1
      g(k) = bare(k)
    end do
    do b = 0, nclus - 1
      o = off(b); m = off(b + 1) - o
      c = a(b) / real(m, c_double)
      do s = 0, m - 1
        w(s) = log(theta(o + s))
      end do
      call fwht(w, m)
      do s = 0, m - 1
        g(tab(o + s)) = g(tab(o + s)) + c * w(s)
      end do
    end do
    do k = 0, ntypes - 1
      f = f + xi(k) * g(k)
    end do
    deallocate(w)
  end subroutine cvm_forward

  ! Произведение якобиана на вектор, out = J v, без построения J. w - рабочий массив.
  subroutine jvp_(nclus, off, tab, a, ntypes, theta, v, out, w)
    integer(c_int), intent(in) :: nclus, ntypes
    integer(c_int64_t), intent(in) :: off(0:nclus), tab(0:*)
    real(c_double), intent(in) :: a(0:nclus-1), theta(0:*), v(0:ntypes-1)
    real(c_double), intent(out) :: out(0:ntypes-1)
    real(c_double), intent(inout) :: w(0:*)
    integer(c_int64_t) :: m, s, o
    integer(c_int) :: b, k
    real(c_double) :: c
    do k = 0, ntypes - 1
      out(k) = 0.0_c_double
    end do
    do b = 0, nclus - 1
      o = off(b); m = off(b + 1) - o
      c = a(b) / (real(m, c_double) * real(m, c_double))
      do s = 0, m - 1
        w(s) = v(tab(o + s))
      end do
      call fwht(w, m)
      do s = 0, m - 1
        w(s) = w(s) / theta(o + s)
      end do
      call fwht(w, m)
      do s = 0, m - 1
        out(tab(o + s)) = out(tab(o + s)) + c * w(s)
      end do
    end do
    out(0) = 0.0_c_double
  end subroutine jvp_

  ! Обратный проход (предобусловливатель): невязка делится между размещениями типа в базисных
  ! кластерах, приращения xi усредняются по размещениям. w, rw - рабочие массивы.
  subroutine back_(nclus, off, tab, host, ntypes, wt, wavg, theta, r, out, w, rw)
    integer(c_int), intent(in) :: nclus, ntypes
    integer(c_int64_t), intent(in) :: off(0:nclus), tab(0:*)
    integer(c_int), intent(in) :: host(0:nclus-1)
    real(c_double), intent(in) :: wt(0:ntypes-1), wavg(0:ntypes-1), theta(0:*), r(0:ntypes-1)
    real(c_double), intent(out) :: out(0:ntypes-1)
    real(c_double), intent(inout) :: w(0:*), rw(0:ntypes-1)
    integer(c_int64_t) :: m, s, o
    integer(c_int) :: b, k
    real(c_double) :: mean
    do k = 0, ntypes - 1
      out(k) = 0.0_c_double
      rw(k) = r(k) / wt(k)
    end do
    rw(0) = 0.0_c_double
    do b = 0, nclus - 1
      if (host(b) == 0) cycle
      o = off(b); m = off(b + 1) - o
      do s = 0, m - 1
        w(s) = rw(tab(o + s))
      end do
      call fwht(w, m)
      mean = 0.0_c_double
      do s = 0, m - 1
        mean = mean + theta(o + s) * w(s)
      end do
      do s = 0, m - 1
        w(s) = theta(o + s) * (w(s) - mean)
      end do
      call fwht(w, m)
      do s = 0, m - 1
        out(tab(o + s)) = out(tab(o + s)) + w(s)
      end do
    end do
    do k = 0, ntypes - 1
      out(k) = out(k) / wavg(k)
    end do
    out(0) = 0.0_c_double
  end subroutine back_

  subroutine cvm_jvp(nclus, off, tab, a, ntypes, theta, v, out) bind(C, name="cvm_jvp")
    integer(c_int), value :: nclus, ntypes
    integer(c_int64_t), intent(in) :: off(0:nclus), tab(0:*)
    real(c_double), intent(in) :: a(0:nclus-1), theta(0:*), v(0:ntypes-1)
    real(c_double), intent(out) :: out(0:ntypes-1)
    real(c_double), allocatable :: w(:)
    allocate(w(0:max_block(nclus, off) - 1))
    call jvp_(nclus, off, tab, a, ntypes, theta, v, out, w)
    deallocate(w)
  end subroutine cvm_jvp

  subroutine cvm_back(nclus, off, tab, host, ntypes, wt, wavg, theta, r, out) bind(C, name="cvm_back")
    integer(c_int), value :: nclus, ntypes
    integer(c_int64_t), intent(in) :: off(0:nclus), tab(0:*)
    integer(c_int), intent(in) :: host(0:nclus-1)
    real(c_double), intent(in) :: wt(0:ntypes-1), wavg(0:ntypes-1), theta(0:*), r(0:ntypes-1)
    real(c_double), intent(out) :: out(0:ntypes-1)
    real(c_double), allocatable :: w(:), rw(:)
    allocate(w(0:max_block(nclus, off) - 1), rw(0:ntypes-1))
    call back_(nclus, off, tab, host, ntypes, wt, wavg, theta, r, out, w, rw)
    deallocate(w, rw)
  end subroutine cvm_back

  ! Шаг Ньютона: решение J d = -R методом сопряженных градиентов с обратным проходом в роли
  ! предобусловливателя. fixed = 1: намагниченность (тип 1) фиксирована, ее уравнение исключено.
  ! Останов: |r| <= min(forcing, sqrt|r0|) |r0|, либо cg_max проходов, либо отрицательная кривизна.
  subroutine cvm_cg(nclus, off, tab, a, host, ntypes, wt, wavg, theta, res, fixed, forcing, cg_max, d, ncg) &
      bind(C, name="cvm_cg")
    integer(c_int), value :: nclus, ntypes, fixed, cg_max
    real(c_double), value :: forcing
    integer(c_int64_t), intent(in) :: off(0:nclus), tab(0:*)
    integer(c_int), intent(in) :: host(0:nclus-1)
    real(c_double), intent(in) :: a(0:nclus-1), wt(0:ntypes-1), wavg(0:ntypes-1), theta(0:*), res(0:ntypes-1)
    real(c_double), intent(out) :: d(0:ntypes-1)
    integer(c_int), intent(out) :: ncg
    real(c_double), allocatable :: w(:), r(:), z(:), p(:), jp(:), rw(:)
    real(c_double) :: rz, r0, eta, pjp, rn, rz_new, al, bt
    integer(c_int) :: k, n
    allocate(w(0:max_block(nclus, off) - 1))
    allocate(r(0:ntypes-1), z(0:ntypes-1), p(0:ntypes-1), jp(0:ntypes-1), rw(0:ntypes-1))
    do k = 0, ntypes - 1
      d(k) = 0.0_c_double
      r(k) = -res(k)
    end do
    call back_(nclus, off, tab, host, ntypes, wt, wavg, theta, r, z, w, rw)
    if (fixed /= 0) z(1) = 0.0_c_double
    rz = 0.0_c_double; r0 = 0.0_c_double
    do k = 0, ntypes - 1
      p(k) = z(k)
      rz = rz + r(k) * z(k)
      r0 = r0 + r(k) * r(k)
    end do
    r0 = sqrt(r0)
    eta = min(forcing, sqrt(r0))
    n = 0
    do while (n < cg_max)
      call jvp_(nclus, off, tab, a, ntypes, theta, p, jp, w)
      if (fixed /= 0) jp(1) = 0.0_c_double
      pjp = 0.0_c_double
      do k = 0, ntypes - 1
        pjp = pjp + p(k) * jp(k)
      end do
      n = n + 1
      if (pjp <= 0.0_c_double) then          ! отрицательная кривизна: состояние неустойчиво
        if (n == 1) then
          do k = 0, ntypes - 1
            d(k) = z(k)
          end do
        end if
        exit
      end if
      al = rz / pjp
      rn = 0.0_c_double
      do k = 0, ntypes - 1
        d(k) = d(k) + al * p(k)
        r(k) = r(k) - al * jp(k)
        rn = rn + r(k) * r(k)
      end do
      if (sqrt(rn) <= eta * r0) exit
      call back_(nclus, off, tab, host, ntypes, wt, wavg, theta, r, z, w, rw)
      if (fixed /= 0) z(1) = 0.0_c_double
      rz_new = 0.0_c_double
      do k = 0, ntypes - 1
        rz_new = rz_new + r(k) * z(k)
      end do
      bt = rz_new / rz
      do k = 0, ntypes - 1
        p(k) = z(k) + bt * p(k)
      end do
      rz = rz_new
    end do
    ncg = n
    deallocate(w, r, z, p, jp, rw)
  end subroutine cvm_cg

end module cvm_kernel
