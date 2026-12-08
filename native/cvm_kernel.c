/* Ядро КВМ на C: двойник native/cvm_kernel.f90 с тем же интерфейсом (те же имена и аргументы).
   Нужен там, где нет компилятора Фортрана; обертка на Питоне не различает две библиотеки.

   Раскладка данных (общая для всех процедур):
     nclus        - число кластеров с ненулевым коэффициентом;
     off[0..nclus] - начало блока кластера b в сквозных массивах; его длина M_b = off[b+1]-off[b] = 2^n_b;
     tab[off[b]+s] - тип (с нуля) подкластера s кластера b, s - битовая маска занятых узлов;
     a[b]         - коэффициент Мебиуса (сумма по ориентациям);
     host[b]      - 1, если кластер базисный;
     theta        - вероятности конфигураций всех кластеров подряд, в той же раскладке.            */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int cvm_kernel_lang(void) { return 2; }          /* 1 - Фортран, 2 - C */

static void fwht(double *x, int64_t n)
{
    for (int64_t h = 1; h < n; h *= 2)
        for (int64_t i = 0; i < n; i += 2 * h)
            for (int64_t j = i; j < i + h; j++) {
                double u = x[j], v = x[j + h];
                x[j] = u + v; x[j + h] = u - v;
            }
}

static int64_t max_block(int nclus, const int64_t *off)
{
    int64_t m = 0;
    for (int b = 0; b < nclus; b++) if (off[b + 1] - off[b] > m) m = off[b + 1] - off[b];
    return m;
}

/* Прямой проход: theta = D xi / 2^n, eta = D ln(theta) / 2^n, G_nu = bare_nu + sum_b a_b sum_{s в nu} eta_b(s),
   F = sum_nu xi_nu G_nu, mn = наименьшая theta. ok = 0, если есть theta <= 0 (тогда G и F не определены). */
void cvm_forward(int nclus, const int64_t *off, const int64_t *tab, const double *a, int ntypes,
                 const double *xi, const double *bare, double *theta, double *G, double *F, double *mn, int *ok)
{
    double lo = INFINITY;
    for (int b = 0; b < nclus; b++) {
        int64_t M = off[b + 1] - off[b]; double *th = theta + off[b]; const int64_t *t = tab + off[b];
        for (int64_t s = 0; s < M; s++) th[s] = xi[t[s]];
        fwht(th, M);
        for (int64_t s = 0; s < M; s++) { th[s] /= (double)M; if (!(th[s] >= lo)) lo = th[s]; }
    }
    *mn = lo; *ok = lo > 0.0; *F = 0.0;
    if (!*ok) return;
    double *w = malloc(sizeof(double) * (size_t)max_block(nclus, off));
    memcpy(G, bare, sizeof(double) * (size_t)ntypes);
    for (int b = 0; b < nclus; b++) {
        int64_t M = off[b + 1] - off[b]; const double *th = theta + off[b]; const int64_t *t = tab + off[b];
        double c = a[b] / (double)M;
        for (int64_t s = 0; s < M; s++) w[s] = log(th[s]);
        fwht(w, M);
        for (int64_t s = 0; s < M; s++) G[t[s]] += c * w[s];
    }
    double f = 0.0;
    for (int k = 0; k < ntypes; k++) f += xi[k] * G[k];
    *F = f; free(w);
}

/* Произведение якобиана на вектор: out = J v, без построения J. w - рабочий массив длины max M_b. */
static void jvp_(int nclus, const int64_t *off, const int64_t *tab, const double *a, int ntypes,
                 const double *theta, const double *v, double *out, double *w)
{
    for (int k = 0; k < ntypes; k++) out[k] = 0.0;
    for (int b = 0; b < nclus; b++) {
        int64_t M = off[b + 1] - off[b]; const double *th = theta + off[b]; const int64_t *t = tab + off[b];
        double c = a[b] / ((double)M * (double)M);
        for (int64_t s = 0; s < M; s++) w[s] = v[t[s]];
        fwht(w, M);
        for (int64_t s = 0; s < M; s++) w[s] /= th[s];
        fwht(w, M);
        for (int64_t s = 0; s < M; s++) out[t[s]] += c * w[s];
    }
    out[0] = 0.0;
}

/* Обратный проход (предобусловливатель): невязка делится между размещениями типа в базисных кластерах,
   приращения xi усредняются по размещениям. rw - рабочий массив длины ntypes. */
static void back_(int nclus, const int64_t *off, const int64_t *tab, const int *host, int ntypes,
                  const double *W, const double *Wavg, const double *theta, const double *r,
                  double *out, double *w, double *rw)
{
    for (int k = 0; k < ntypes; k++) { out[k] = 0.0; rw[k] = r[k] / W[k]; }
    rw[0] = 0.0;
    for (int b = 0; b < nclus; b++) {
        if (!host[b]) continue;
        int64_t M = off[b + 1] - off[b]; const double *th = theta + off[b]; const int64_t *t = tab + off[b];
        double mean = 0.0;
        for (int64_t s = 0; s < M; s++) w[s] = rw[t[s]];
        fwht(w, M);
        for (int64_t s = 0; s < M; s++) mean += th[s] * w[s];
        for (int64_t s = 0; s < M; s++) w[s] = th[s] * (w[s] - mean);
        fwht(w, M);
        for (int64_t s = 0; s < M; s++) out[t[s]] += w[s];
    }
    for (int k = 0; k < ntypes; k++) out[k] /= Wavg[k];
    out[0] = 0.0;
}

void cvm_jvp(int nclus, const int64_t *off, const int64_t *tab, const double *a, int ntypes,
             const double *theta, const double *v, double *out)
{
    double *w = malloc(sizeof(double) * (size_t)max_block(nclus, off));
    jvp_(nclus, off, tab, a, ntypes, theta, v, out, w); free(w);
}

void cvm_back(int nclus, const int64_t *off, const int64_t *tab, const int *host, int ntypes,
              const double *W, const double *Wavg, const double *theta, const double *r, double *out)
{
    double *w = malloc(sizeof(double) * (size_t)max_block(nclus, off));
    double *rw = malloc(sizeof(double) * (size_t)ntypes);
    back_(nclus, off, tab, host, ntypes, W, Wavg, theta, r, out, w, rw); free(w); free(rw);
}

/* Шаг Ньютона: решение J d = -R методом сопряженных градиентов с обратным проходом в роли
   предобусловливателя. fixed = 1: намагниченность (тип 1) фиксирована, ее уравнение исключено.
   Останов: |r| <= min(forcing, sqrt|r0|) |r0|, либо cg_max проходов, либо отрицательная кривизна. */
void cvm_cg(int nclus, const int64_t *off, const int64_t *tab, const double *a, const int *host, int ntypes,
            const double *W, const double *Wavg, const double *theta, const double *R,
            int fixed, double forcing, int cg_max, double *d, int *ncg)
{
    size_t T = (size_t)ntypes;
    double *w = malloc(sizeof(double) * (size_t)max_block(nclus, off));
    double *buf = malloc(sizeof(double) * 5 * T);
    double *r = buf, *z = buf + T, *p = buf + 2 * T, *Jp = buf + 3 * T, *rw = buf + 4 * T;
    double rz = 0.0, r0 = 0.0;
    for (int k = 0; k < ntypes; k++) { d[k] = 0.0; r[k] = -R[k]; }
    back_(nclus, off, tab, host, ntypes, W, Wavg, theta, r, z, w, rw);
    if (fixed) z[1] = 0.0;
    for (int k = 0; k < ntypes; k++) { p[k] = z[k]; rz += r[k] * z[k]; r0 += r[k] * r[k]; }
    r0 = sqrt(r0);
    double eta = forcing < sqrt(r0) ? forcing : sqrt(r0);
    int n = 0;
    while (n < cg_max) {
        double pJp = 0.0, rn = 0.0, rz_new = 0.0;
        jvp_(nclus, off, tab, a, ntypes, theta, p, Jp, w);
        if (fixed) Jp[1] = 0.0;
        for (int k = 0; k < ntypes; k++) pJp += p[k] * Jp[k];
        n++;
        if (pJp <= 0.0) {                         /* отрицательная кривизна: состояние неустойчиво */
            if (n == 1) for (int k = 0; k < ntypes; k++) d[k] = z[k];
            break;
        }
        double al = rz / pJp;
        for (int k = 0; k < ntypes; k++) { d[k] += al * p[k]; r[k] -= al * Jp[k]; rn += r[k] * r[k]; }
        if (sqrt(rn) <= eta * r0) break;
        back_(nclus, off, tab, host, ntypes, W, Wavg, theta, r, z, w, rw);
        if (fixed) z[1] = 0.0;
        for (int k = 0; k < ntypes; k++) rz_new += r[k] * z[k];
        double bt = rz_new / rz;
        for (int k = 0; k < ntypes; k++) p[k] = z[k] + bt * p[k];
        rz = rz_new;
    }
    *ncg = n; free(w); free(buf);
}
