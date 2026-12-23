/* Multithreaded sparse Cholesky factorization, see csolvers.py.

   Needs only the standard C library and POSIX threads.  The parts are

     1. memory and threads      task pool with parallel loops
     2. dense kernels           partial Cholesky of a front, SIMD
     3. fill-reducing ordering  nested dissection and minimum degree
     4. symbolic analysis       elimination tree, supernodes
     5. numeric factorization   multifrontal, over the assembly tree
     6. triangular solves
     7. interface

   The SIMD code uses the vector extensions of GCC and Clang instead of
   intrinsics.  On x86-64 the kernels are compiled for SSE2, AVX2 and AVX-512
   and selected at run time, so the library can be cached on a disk shared by
   different machines.

   The factor does not depend on the number of threads: each of its entries is
   computed by the same operations in the same order. */

#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define INLINE static inline __attribute__((always_inline))

/* status codes shared with csolvers.py */
enum { OK = 0, NO_MEMORY = -1, NOT_POSDEF = -2 };

/* ------------------------------------------------------------------------
   1. memory and threads
   ------------------------------------------------------------------------ */

static void *alloc(int64_t n, size_t size)
{
  void *p = NULL;
  size_t bytes = (size_t)(n > 0 ? n : 1) * size;
  if (posix_memalign(&p, 64, bytes) != 0) return NULL;
  return p;
}

/* growing buffer; the old contents are lost */
struct buffer { double *data; int64_t size; };

static double *reserve(struct buffer *b, int64_t n)
{
  if (n > b->size || b->data == NULL) {
    free(b->data);
    b->data = alloc(n, sizeof(double));
    b->size = b->data != NULL ? n : 0;
  }
  return b->data;
}

struct pool;

/* thread and its private work space */
struct worker {
  struct pool *pool;
  struct buffer a, b, l, stack[2];
  int32_t *map;    /* global row -> row of the current front */
  double *dense;   /* zero vector used by the triangular solves */
};

typedef void (*task_fn)(void *ctx, int64_t arg, struct worker *wk);
typedef void (*loop_fn)(void *ctx, int64_t i);

struct task { task_fn fn; void *ctx; int64_t arg; double priority; };

/* parallel loop; lives on the stack of the thread which started it */
struct loop {
  loop_fn fn;
  void *ctx;
  int64_t n, next;
  int helpers;
  struct loop *link;
};

struct pool {
  pthread_mutex_t mutex;
  pthread_cond_t cond;
  struct task *heap;     /* ready tasks, largest priority first */
  int64_t nheap, cap;
  int64_t pending;       /* tasks which are ready or running */
  struct loop *loops;
  int64_t epoch;         /* changes when there is something new to do */
  int sleeping, nthreads, status;
};

static void pool_status(struct pool *p, int status)
{
  int ok = OK;
  __atomic_compare_exchange_n(&p->status, &ok, status, 0,
                              __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

static int pool_failed(struct pool *p)
{
  return __atomic_load_n(&p->status, __ATOMIC_RELAXED) != OK;
}

/* call with the mutex locked */
static void pool_notify(struct pool *p)
{
  __atomic_add_fetch(&p->epoch, 1, __ATOMIC_RELEASE);
  if (p->sleeping > 0) pthread_cond_broadcast(&p->cond);
}

/* returns nonzero if there is no memory; the task is then not queued */
static int pool_push(struct pool *p, task_fn fn, void *ctx, int64_t arg,
                     double priority)
{
  pthread_mutex_lock(&p->mutex);
  if (p->nheap == p->cap) {
    int64_t cap = 2 * p->cap + 64;
    struct task *h = realloc(p->heap, sizeof(struct task) * (size_t)cap);
    if (h == NULL) {
      pthread_mutex_unlock(&p->mutex);
      return 1;
    }
    p->heap = h;
    p->cap = cap;
  }
  int64_t i = p->nheap++;
  while (i > 0 && p->heap[(i - 1) / 2].priority < priority) {
    p->heap[i] = p->heap[(i - 1) / 2];
    i = (i - 1) / 2;
  }
  p->heap[i] = (struct task){fn, ctx, arg, priority};
  p->pending++;
  pool_notify(p);
  pthread_mutex_unlock(&p->mutex);
  return 0;
}

static struct task pool_pop(struct pool *p)
{
  struct task top = p->heap[0], last = p->heap[--p->nheap];
  int64_t i = 0;
  for (;;) {
    int64_t c = 2 * i + 1;
    if (c >= p->nheap) break;
    if (c + 1 < p->nheap && p->heap[c + 1].priority > p->heap[c].priority) c++;
    if (p->heap[c].priority <= last.priority) break;
    p->heap[i] = p->heap[c];
    i = c;
  }
  if (p->nheap > 0) p->heap[i] = last;
  return top;
}

static void loop_run(struct loop *l)
{
  for (;;) {
    int64_t i = __atomic_fetch_add(&l->next, 1, __ATOMIC_RELAXED);
    if (i >= l->n) break;
    l->fn(l->ctx, i);
  }
}

/* fn(ctx, i) for i = 0..n-1; idle threads help if 'par' */
static void parfor(struct worker *wk, int par, int64_t n, loop_fn fn,
                   void *ctx)
{
  struct pool *p = wk->pool;
  if (!par || p->nthreads < 2 || n < 2) {
    for (int64_t i = 0; i < n; i++) fn(ctx, i);
    return;
  }
  struct loop l = {fn, ctx, n, 0, 0, NULL};
  pthread_mutex_lock(&p->mutex);
  l.link = p->loops;
  p->loops = &l;
  pool_notify(p);
  pthread_mutex_unlock(&p->mutex);

  loop_run(&l);

  /* no new helpers after unlinking, then wait for the current ones */
  pthread_mutex_lock(&p->mutex);
  struct loop **q = &p->loops;
  while (*q != &l) q = &(*q)->link;
  *q = l.link;
  pthread_mutex_unlock(&p->mutex);
  for (int spin = 0; __atomic_load_n(&l.helpers, __ATOMIC_ACQUIRE) > 0;)
    if (++spin > 200) sched_yield();
}

static void *worker_main(void *arg)
{
  struct worker *wk = arg;
  struct pool *p = wk->pool;
  pthread_mutex_lock(&p->mutex);
  while (p->pending > 0) {
    if (p->nheap > 0) {
      struct task t = pool_pop(p);
      pthread_mutex_unlock(&p->mutex);
      t.fn(t.ctx, t.arg, wk);
      pthread_mutex_lock(&p->mutex);
      if (--p->pending == 0) pool_notify(p);
      continue;
    }
    struct loop *l = p->loops;
    while (l != NULL && __atomic_load_n(&l->next, __ATOMIC_RELAXED) >= l->n)
      l = l->link;
    if (l != NULL) {
      __atomic_add_fetch(&l->helpers, 1, __ATOMIC_RELAXED);
      pthread_mutex_unlock(&p->mutex);
      loop_run(l);
      __atomic_sub_fetch(&l->helpers, 1, __ATOMIC_RELEASE);
      pthread_mutex_lock(&p->mutex);
      continue;
    }
    /* the gaps between the loops of a front are short: look for new work
       for a while before sleeping */
    int64_t seen = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&p->mutex);
    int found = 0;
    for (int spin = 0; spin < 2000 && !found; spin++) {
      if (spin > 1000) sched_yield();
      found = __atomic_load_n(&p->epoch, __ATOMIC_ACQUIRE) != seen;
    }
    pthread_mutex_lock(&p->mutex);
    while (p->epoch == seen) {
      p->sleeping++;
      pthread_cond_wait(&p->cond, &p->mutex);
      p->sleeping--;
    }
  }
  pthread_mutex_unlock(&p->mutex);
  return NULL;
}

/* run 'fn(ctx, 0)' and all tasks it pushes; returns the status */
static int pool_run(int64_t nthreads, task_fn fn, void *ctx)
{
  struct pool p;
  memset(&p, 0, sizeof(p));
  nthreads = MAX(1, MIN(nthreads, 1024));
  struct worker *wk = calloc((size_t)nthreads, sizeof(*wk));
  pthread_t *th = calloc((size_t)nthreads, sizeof(*th));
  if (wk == NULL || th == NULL) {
    free(wk);
    free(th);
    return NO_MEMORY;
  }
  pthread_mutex_init(&p.mutex, NULL);
  pthread_cond_init(&p.cond, NULL);
  p.nthreads = (int)nthreads;
  if (pool_push(&p, fn, ctx, 0, 0.) != 0) {
    p.status = NO_MEMORY;
  } else {
    int64_t created = 1;
    for (int64_t t = 0; t < nthreads; t++) wk[t].pool = &p;
    /* fewer threads are fine, too: all of them do the same things */
    while (created < nthreads
           && pthread_create(&th[created], NULL, worker_main,
                             &wk[created]) == 0)
      created++;
    worker_main(&wk[0]);
    for (int64_t t = 1; t < created; t++) pthread_join(th[t], NULL);
  }
  for (int64_t t = 0; t < nthreads; t++) {
    free(wk[t].a.data);
    free(wk[t].b.data);
    free(wk[t].l.data);
    free(wk[t].stack[0].data);
    free(wk[t].stack[1].data);
    free(wk[t].map);
    free(wk[t].dense);
  }
  free(p.heap);
  free(wk);
  free(th);
  pthread_cond_destroy(&p.cond);
  pthread_mutex_destroy(&p.mutex);
  return p.status;
}

/* ------------------------------------------------------------------------
   2. dense kernels

   A front is a panel P (nf x k, column-major, the columns to be eliminated)
   and an update matrix C (m x m with m = nf - k, lower triangle).  Blocks
   of NB columns are factored at a time.  Their rows are packed into slices
   of MR rows ('A') and NR rows ('B') and the remaining columns of P and C
   are updated by C -= A B^T, one MR x NR tile at a time.
   ------------------------------------------------------------------------ */

#define NB 192       /* multiple of all MR */
#define ROWS 192     /* rows of a task, multiple of all MR */
#define COLS 240     /* columns of a task, multiple of all NR */
#define MAXMR 24
#define MAXNR 8

/* x[mr x nr] -= a b^T, a and b packed with kc columns */
typedef void (*micro_fn)(int64_t kc, const double *a, const double *b,
                         double *x, int64_t ldx);

struct front {
  double *p, *c;
  int64_t nf, k, m;
  /* the current block of columns b0..b0+nb and its packed copies */
  int64_t b0, nb;
  double *a, *b, *l;
};

struct isa {
  int64_t mr, nr;
  int (*diagonal)(const struct front *f, int64_t nd);
  void (*solve)(const struct front *f, int64_t i0, int64_t i1);
  void (*update)(const struct front *f, int64_t i0, int64_t i1,
                 int64_t j0, int64_t j1);
  int (*small)(const struct front *f);
  void (*gemv)(int64_t m, int64_t k, const double *a, int64_t lda,
               const double *x, double *y);
  void (*gemvt)(int64_t m, int64_t k, const double *a, int64_t lda,
                const double *x, double *y);
};

/* Solve the columns j..j+jw of the tile x (MR x NR); l is slice j / NR of
   the packed diagonal block. */
INLINE void tile_solve(int64_t MR, int64_t NR, int64_t j, int64_t jw,
                       const double *l, double *x)
{
  for (int64_t c = 0; c < jw; c++) {
    double *xc = x + c * MR;
    for (int64_t q = 0; q < c; q++) {
      const double t = l[(j + q) * NR + c];
      const double *xq = x + q * MR;
      for (int64_t r = 0; r < MR; r++) xc[r] -= xq[r] * t;
    }
    const double inv = 1. / l[(j + c) * NR + c];
    for (int64_t r = 0; r < MR; r++) xc[r] *= inv;
  }
}

/* rows i*MR.. of the block: X = X L^-T, packed into 'a' on the way */
INLINE void solve_slices(int64_t MR, int64_t NR, micro_fn micro,
                         const struct front *f, int64_t i0, int64_t i1)
{
  const int64_t n = f->nf - f->b0, ld = f->nf;
  double *x0 = f->p + f->b0 * (ld + 1);
  double x[MAXMR * MAXNR] __attribute__((aligned(64)));
  for (int64_t i = i0; i < i1; i++) {
    double *a = f->a + i * MR * f->nb;
    const int64_t mr = MIN(MR, n - i * MR);
    for (int64_t j = 0; j < f->nb; j += NR) {
      const int64_t jw = MIN(NR, f->nb - j);
      const double *l = f->l + j * f->nb;
      if (mr < MR || jw < NR)
        for (int64_t r = 0; r < MR * NR; r++) x[r] = 0.;
      for (int64_t c = 0; c < jw; c++) {
        const double *s = x0 + i * MR + (j + c) * ld;
        if (mr == MR)
          for (int64_t r = 0; r < MR; r++) x[c * MR + r] = s[r];
        else
          for (int64_t r = 0; r < mr; r++) x[c * MR + r] = s[r];
      }
      if (j > 0) micro(j, a, l, x, MR);
      tile_solve(MR, NR, j, jw, l, x);
      for (int64_t c = 0; c < jw; c++) {
        double *s = x0 + i * MR + (j + c) * ld, *t = a + (j + c) * MR;
        for (int64_t r = 0; r < MR; r++) t[r] = x[c * MR + r];
        for (int64_t r = 0; r < mr; r++) s[r] = x[c * MR + r];
      }
    }
  }
}

/* Factor the first nd rows of the block, nd >= nb, and fill 'l'.  Returns
   0 or 1 + the column of the bad pivot. */
INLINE int diagonal_block(int64_t MR, int64_t NR, micro_fn micro,
                          const struct front *f, int64_t nd)
{
  const int64_t ld = f->nf, nb = f->nb;
  double *x0 = f->p + f->b0 * (ld + 1);
  double x[MAXMR * MAXNR] __attribute__((aligned(64)));
  for (int64_t j = 0; j < nb; j += NR) {
    const int64_t jw = MIN(NR, nb - j);
    double *l = f->l + j * nb;
    for (int64_t q = 0; q < j + jw; q++)
      for (int64_t c = 0; c < NR; c++)
        l[q * NR + c] = c < jw && q < j ? x0[j + c + q * ld] : 0.;
    /* contribution of the previous columns */
    if (j > 0)
      for (int64_t i = j / MR; i * MR < nd; i++) {
        for (int64_t r = 0; r < MR * NR; r++) x[r] = 0.;
        micro(j, f->a + i * MR * nb, l, x, MR);
        for (int64_t c = 0; c < jw; c++)
          for (int64_t r = MAX(0, j + c - i * MR);
               r < MIN(MR, nd - i * MR); r++)
            x0[i * MR + r + (j + c) * ld] += x[c * MR + r];
      }
    for (int64_t c = j; c < j + jw; c++) {
      double *xc = x0 + c * ld;
      for (int64_t q = j; q < c; q++) {
        const double *xq = x0 + q * ld, t = xq[c];
        for (int64_t r = c; r < nd; r++) xc[r] -= xq[r] * t;
      }
      if (!(xc[c] > 0.) || !(xc[c] <= 1.7e308)) return (int)(f->b0 + c + 1);
      const double d = sqrt(xc[c]), inv = 1. / d;
      xc[c] = d;
      for (int64_t r = c + 1; r < nd; r++) xc[r] *= inv;
      for (int64_t r = c; r < j + jw; r++) l[c * NR + r - j] = xc[r];
    }
    for (int64_t i = j / MR; i * MR < nd; i++)
      for (int64_t c = j; c < j + jw; c++)
        for (int64_t r = 0; r < MR; r++) {
          const int64_t g = i * MR + r;
          f->a[(i * nb + c) * MR + r] = g < nd && g >= c ? x0[g + c * ld] : 0.;
        }
  }
  return 0;
}

/* Update by the slices i0..i1 of 'a' and j0..j1 of 'b'.  Slice i has the
   rows b0 + i * MR.. and slice j the columns b0 + nb + j * NR.. */
INLINE void update_tiles(int64_t MR, int64_t NR, micro_fn micro,
                         const struct front *f, int64_t i0, int64_t i1,
                         int64_t j0, int64_t j1)
{
  double x[MAXMR * MAXNR] __attribute__((aligned(64)));
  for (int64_t j = j0; j < j1; j++) {
    const int64_t c0 = f->b0 + f->nb + j * NR, c1 = MIN(c0 + NR, f->nf);
    const double *b = f->b + j * NR * f->nb;
    for (int64_t i = i0; i < i1; i++) {
      const int64_t r0 = f->b0 + i * MR, r1 = MIN(r0 + MR, f->nf);
      const double *a = f->a + i * MR * f->nb;
      if (r1 <= c0) continue;
      if (r0 >= c0 + NR - 1 && r1 == r0 + MR && c1 == c0 + NR
          && (c1 <= f->k || c0 >= f->k)) {
        if (c0 >= f->k)
          micro(f->nb, a, b, f->c + (r0 - f->k) + (c0 - f->k) * f->m, f->m);
        else
          micro(f->nb, a, b, f->p + r0 + c0 * f->nf, f->nf);
        continue;
      }
      for (int64_t r = 0; r < MR * NR; r++) x[r] = 0.;
      micro(f->nb, a, b, x, MR);
      for (int64_t c = c0; c < c1; c++) {
        double *y = c < f->k ? f->p + c * f->nf
                             : f->c + (c - f->k) * f->m - f->k;
        for (int64_t r = MAX(r0, c); r < r1; r++)
          y[r] += x[(c - c0) * MR + r - r0];
      }
    }
  }
}

/* y[c..n] -= sum of k columns of x, scaled by the row c of x */
INLINE void small_update(int64_t n, int64_t c, int64_t k, const double *x,
                         int64_t ldx, double *y)
{
  int64_t q = 0;
  for (; q + 4 <= k; q += 4) {
    const double *x0 = x + q * ldx, *x1 = x0 + ldx, *x2 = x1 + ldx,
                 *x3 = x2 + ldx;
    const double t0 = x0[c], t1 = x1[c], t2 = x2[c], t3 = x3[c];
    for (int64_t r = c; r < n; r++)
      y[r] -= x0[r] * t0 + x1[r] * t1 + x2[r] * t2 + x3[r] * t3;
  }
  for (; q < k; q++) {
    const double *x0 = x + q * ldx, t0 = x0[c];
    for (int64_t r = c; r < n; r++) y[r] -= x0[r] * t0;
  }
}

/* small fronts: no packing */
INLINE int small_front(const struct front *f)
{
  for (int64_t c = 0; c < f->k; c++) {
    double *y = f->p + c * f->nf;
    small_update(f->nf, c, c, f->p, f->nf, y);
    if (!(y[c] > 0.) || !(y[c] <= 1.7e308)) return (int)(c + 1);
    const double d = sqrt(y[c]), inv = 1. / d;
    y[c] = d;
    for (int64_t r = c + 1; r < f->nf; r++) y[r] *= inv;
  }
  for (int64_t c = 0; c < f->m; c++)
    small_update(f->m, c, f->k, f->p + f->k, f->nf, f->c + c * f->m);
  return 0;
}

/* y -= A x */
INLINE void gemv_(int64_t m, int64_t k, const double *a, int64_t lda,
                  const double *x, double *restrict y)
{
  int64_t q = 0;
  for (; q + 4 <= k; q += 4) {
    const double *a0 = a + q * lda, *a1 = a0 + lda, *a2 = a1 + lda,
                 *a3 = a2 + lda;
    const double t0 = x[q], t1 = x[q + 1], t2 = x[q + 2], t3 = x[q + 3];
    for (int64_t r = 0; r < m; r++)
      y[r] -= a0[r] * t0 + a1[r] * t1 + a2[r] * t2 + a3[r] * t3;
  }
  for (; q < k; q++) {
    const double *a0 = a + q * lda, t0 = x[q];
    for (int64_t r = 0; r < m; r++) y[r] -= a0[r] * t0;
  }
}

/* y -= A^T x; the sums are split in 8 for SIMD */
INLINE void gemvt_(int64_t m, int64_t k, const double *a, int64_t lda,
                   const double *x, double *restrict y)
{
  for (int64_t q = 0; q < k; q++) {
    const double *a0 = a + q * lda;
    double s[8] = {0.}, t = 0.;
    int64_t r = 0;
    for (; r + 8 <= m; r += 8)
      for (int i = 0; i < 8; i++) s[i] += a0[r + i] * x[r + i];
    for (; r < m; r++) t += a0[r] * x[r];
    y[q] -= t + ((s[0] + s[4]) + (s[2] + s[6]))
              + ((s[1] + s[5]) + (s[3] + s[7]));
  }
}

/* Instantiate the kernels for vectors of VL doubles and tiles of MV vectors
   times NR columns. */
#define DEFINE_ISA(NAME, TARGET, VL, MV, NR)                                 \
TARGET static void micro_##NAME(int64_t kc, const double *a,                 \
                                const double *b, double *x, int64_t ldx)     \
{                                                                            \
  typedef double vec __attribute__((vector_size(VL * 8), aligned(8),         \
                                    may_alias));                             \
  vec s[NR][MV];                                                             \
  for (int j = 0; j < NR; j++) {                                             \
    __builtin_prefetch(x + j * ldx, 1);                                      \
    __builtin_prefetch(x + j * ldx + VL * MV - 1, 1);                        \
    for (int i = 0; i < MV; i++) s[j][i] = (vec){0.};                        \
  }                                                                          \
  for (int64_t q = 0; q < kc; q++) {                                         \
    for (int j = 0; j < NR; j++)                                             \
      for (int i = 0; i < MV; i++)                                           \
        s[j][i] += ((const vec *)a)[i] * b[j];                               \
    a += VL * MV;                                                            \
    b += NR;                                                                 \
  }                                                                          \
  for (int j = 0; j < NR; j++)                                               \
    for (int i = 0; i < MV; i++)                                             \
      ((vec *)(x + j * ldx))[i] -= s[j][i];                                  \
}                                                                            \
TARGET static int diagonal_##NAME(const struct front *f, int64_t nd)         \
{ return diagonal_block(VL * MV, NR, micro_##NAME, f, nd); }                 \
TARGET static void solve_##NAME(const struct front *f, int64_t i0,           \
                                int64_t i1)                                  \
{ solve_slices(VL * MV, NR, micro_##NAME, f, i0, i1); }                      \
TARGET static void update_##NAME(const struct front *f, int64_t i0,          \
                                 int64_t i1, int64_t j0, int64_t j1)         \
{ update_tiles(VL * MV, NR, micro_##NAME, f, i0, i1, j0, j1); }              \
TARGET static int small_##NAME(const struct front *f)                        \
{ return small_front(f); }                                                   \
TARGET static void gemv_##NAME(int64_t m, int64_t k, const double *a,        \
                               int64_t lda, const double *x, double *y)      \
{ gemv_(m, k, a, lda, x, y); }                                               \
TARGET static void gemvt_##NAME(int64_t m, int64_t k, const double *a,       \
                                int64_t lda, const double *x, double *y)     \
{ gemvt_(m, k, a, lda, x, y); }                                              \
static const struct isa isa_##NAME = {                                       \
  VL * MV, NR, diagonal_##NAME, solve_##NAME, update_##NAME, small_##NAME,   \
  gemv_##NAME, gemvt_##NAME                                                  \
};

#if defined(__aarch64__)
/* 24 accumulators: Apple cores finish 4 fused multiply-adds per cycle */
DEFINE_ISA(base, , 2, 4, 6)
#else
DEFINE_ISA(base, , 2, 2, 4)
#endif
#if defined(__x86_64__)
DEFINE_ISA(avx2, __attribute__((target("avx2,fma"))), 4, 2, 6)
DEFINE_ISA(avx512, __attribute__((target("avx512f,avx2,fma"))), 8, 3, 8)
#endif

/* level: 0 = baseline, 1 = at most AVX2, 2 = the best supported */
static const struct isa *select_isa(int64_t level)
{
#if defined(__x86_64__)
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    if (level >= 2 && __builtin_cpu_supports("avx512f")) return &isa_avx512;
    if (level >= 1) return &isa_avx2;
  }
#endif
  (void)level;
  return &isa_base;
}

struct front_loop { const struct isa *isa; struct front *f; int64_t i0; };

static void loop_solve(void *ctx, int64_t t)
{
  const struct front_loop *c = ctx;
  const int64_t w = ROWS / c->isa->mr / 2, i0 = c->i0 + t * w;
  const int64_t n = (c->f->nf - c->f->b0 + c->isa->mr - 1) / c->isa->mr;
  c->isa->solve(c->f, i0, MIN(i0 + w, n));
}

static void loop_pack(void *ctx, int64_t t)
{
  const struct front_loop *c = ctx;
  const struct front *f = c->f;
  const int64_t nr = c->isa->nr, n = f->nf - f->b0 - f->nb;
  for (int64_t j = t * (COLS / nr); j < (t + 1) * (COLS / nr); j++) {
    if (j * nr >= n) break;
    const int64_t w = MIN(nr, n - j * nr);
    double *b = f->b + j * nr * f->nb;
    const double *s = f->p + f->b0 + f->nb + j * nr + f->b0 * f->nf;
    for (int64_t q = 0; q < f->nb; q++)
      for (int64_t r = 0; r < nr; r++)
        b[q * nr + r] = r < w ? s[r + q * f->nf] : 0.;
  }
}

static void loop_update(void *ctx, int64_t t)
{
  const struct front_loop *c = ctx;
  const struct front *f = c->f;
  const int64_t mr = c->isa->mr, nr = c->isa->nr, n = f->nf - f->b0;
  /* t counts the blocks of ROWS x COLS touching the lower triangle */
  for (int64_t r = f->nb / ROWS * ROWS; r < n; r += ROWS) {
    const int64_t bottom = MIN(r + ROWS, n) - f->nb;
    const int64_t nc = (bottom + COLS - 1) / COLS;
    if (t < nc) {
      const int64_t ncols = (n - f->nb + nr - 1) / nr;
      c->isa->update(f, MAX(r, f->nb / mr * mr) / mr,
                     (MIN(r + ROWS, n) + mr - 1) / mr,
                     t * (COLS / nr), MIN((t + 1) * (COLS / nr), ncols));
      return;
    }
    t -= nc;
  }
}

/* Partial factorization of a front.  Returns 0, the 1-based column of a bad
   pivot or NO_MEMORY. */
static int factor_front(const struct isa *isa, struct front *f,
                        struct worker *wk, int par)
{
  if ((double)f->nf * (double)f->nf * (double)f->k < 20000. || f->k < 3)
    return isa->small(f);
  const int64_t mr = isa->mr, nr = isa->nr, nf = f->nf;
  const int64_t nbmax = MIN(NB, f->k);
  f->a = reserve(&wk->a, (nf + mr) * nbmax);
  f->b = reserve(&wk->b, (nf + nr) * nbmax);
  f->l = reserve(&wk->l, (nbmax + nr) * nbmax);
  if (f->a == NULL || f->b == NULL || f->l == NULL) return NO_MEMORY;
  for (f->b0 = 0; f->b0 < f->k; f->b0 += NB) {
    f->nb = MIN(NB, f->k - f->b0);
    const int64_t n = nf - f->b0, i0 = (f->nb + mr - 1) / mr;
    const int info = isa->diagonal(f, MIN(n, i0 * mr));
    if (info != 0) return info;
    struct front_loop c = {isa, f, i0};
    const int64_t rest = n - f->nb;
    if (rest == 0) continue;
    if (n > i0 * mr) {
      const int64_t w = ROWS / 2;
      parfor(wk, par, (n - i0 * mr + w - 1) / w, loop_solve, &c);
    }
    parfor(wk, par, (rest + COLS - 1) / COLS, loop_pack, &c);
    int64_t blocks = 0;
    for (int64_t r = f->nb / ROWS * ROWS; r < n; r += ROWS)
      blocks += (MIN(r + ROWS, n) - f->nb + COLS - 1) / COLS;
    parfor(wk, par, blocks, loop_update, &c);
  }
  return 0;
}

/* ------------------------------------------------------------------------
   3. fill-reducing ordering
   ------------------------------------------------------------------------ */

/* undirected graph without loops; both (i, j) and (j, i) are stored */
struct graph {
  int64_t n;
  int64_t *ptr;    /* n + 1 */
  int32_t *adj;
  int32_t *ew;     /* edge weights */
  int32_t *vw;     /* vertex weights */
  int64_t weight;  /* sum of vw */
};

static void graph_free(struct graph *g)
{
  if (g == NULL) return;
  free(g->ptr);
  free(g->adj);
  free(g->ew);
  free(g->vw);
  free(g);
}

static struct graph *graph_new(int64_t n, int64_t nnz)
{
  struct graph *g = calloc(1, sizeof(*g));
  if (g == NULL) return NULL;
  g->n = n;
  g->ptr = alloc(n + 1, sizeof(int64_t));
  g->adj = alloc(nnz, sizeof(int32_t));
  g->ew = alloc(nnz, sizeof(int32_t));
  g->vw = alloc(n, sizeof(int32_t));
  if (!g->ptr || !g->adj || !g->ew || !g->vw) {
    graph_free(g);
    return NULL;
  }
  g->ptr[0] = 0;
  return g;
}

/* Approximate minimum degree ordering, following

     P. Amestoy, T. Davis, I. Duff, An approximate minimum degree ordering
     algorithm, SIAM J. Matrix Anal. Appl. 17 (1996)

   with weighted vertices, element absorption (also aggressive), mass
   elimination and merging of indistinguishable variables.

   In the quotient graph a vertex is a variable or an element (an eliminated
   vertex).  The list of a variable has its 'ne' elements first and then
   variables; the list of an element has variables only. */

struct amd {
  int64_t n, free, size;
  int64_t *pos, *mark, stamp;
  int32_t *iw, *len, *ne, *nv, *deg, *head, *next, *prev, *last, *link;
};

/* move the lists to the start of the work space */
static int amd_compact(struct amd *d)
{
  int32_t *iw = alloc(d->size, sizeof(int32_t));
  if (iw == NULL) return NO_MEMORY;
  int64_t q = 0;
  for (int64_t i = 0; i < d->n; i++) {
    if (d->len[i] <= 0) continue;
    memcpy(iw + q, d->iw + d->pos[i], sizeof(int32_t) * (size_t)d->len[i]);
    d->pos[i] = q;
    q += d->len[i];
  }
  free(d->iw);
  d->iw = iw;
  d->free = q;
  return OK;
}

static void amd_unlink(struct amd *d, int32_t i)
{
  if (d->prev[i] >= 0) d->next[d->prev[i]] = d->next[i];
  else d->head[d->deg[i]] = d->next[i];
  if (d->next[i] >= 0) d->prev[d->next[i]] = d->prev[i];
}

static void amd_link(struct amd *d, int32_t i)
{
  const int32_t h = d->head[d->deg[i]];
  d->next[i] = h;
  d->prev[i] = -1;
  if (h >= 0) d->prev[h] = i;
  d->head[d->deg[i]] = i;
}

/* order[0..n]: vertices in the order of elimination */
static int amd_order(const struct graph *g, int32_t *order)
{
  const int64_t n = g->n, nnz = g->ptr[n];
  const int64_t total = g->weight;
  struct amd s, *d = &s;
  int status = NO_MEMORY;
  memset(d, 0, sizeof(*d));
  d->n = n;
  d->size = 2 * nnz + n + 1;
  int64_t *mem8 = alloc(2 * n, sizeof(int64_t));
  int32_t *mem4 = alloc(9 * n + total + 1, sizeof(int32_t));
  int32_t *hhead = NULL, *hnext = NULL;
  uint32_t *hash = NULL;
  d->iw = alloc(d->size, sizeof(int32_t));
  hhead = alloc(3 * n, sizeof(int32_t));
  if (!mem8 || !mem4 || !d->iw || !hhead) goto done;
  hnext = hhead + n;
  hash = (uint32_t *)hhead + 2 * n;
  d->pos = mem8;
  d->mark = mem8 + n;
  d->len = mem4;
  d->ne = mem4 + n;
  d->nv = mem4 + 2 * n;     /* weight; 0 = absorbed; < 0 = in new element */
  d->deg = mem4 + 3 * n;
  d->next = mem4 + 4 * n;
  d->prev = mem4 + 5 * n;
  d->last = mem4 + 6 * n;   /* vertices merged into i: linked list */
  d->link = mem4 + 7 * n;
  int32_t *elem = mem4 + 8 * n;  /* 1 if i is an element */
  d->head = mem4 + 9 * n;
  int32_t *deg = d->deg, *nv = d->nv, *len = d->len, *ne = d->ne;
  int64_t *pos = d->pos, *w = d->mark;

  for (int64_t i = 0; i <= total; i++) d->head[i] = -1;
  memcpy(d->iw, g->adj, sizeof(int32_t) * (size_t)nnz);
  d->free = nnz;
  for (int64_t i = 0; i < n; i++) {
    int64_t e = 0;
    for (int64_t p = g->ptr[i]; p < g->ptr[i + 1]; p++) e += g->vw[g->adj[p]];
    pos[i] = g->ptr[i];
    len[i] = (int32_t)(g->ptr[i + 1] - g->ptr[i]);
    ne[i] = 0;
    nv[i] = g->vw[i];
    deg[i] = (int32_t)MIN(e, total);
    d->last[i] = (int32_t)i;
    d->link[i] = -1;
    elem[i] = 0;
    w[i] = 0;
    hhead[i] = -1;
  }
  for (int64_t i = n - 1; i >= 0; i--) amd_link(d, (int32_t)i);

  int64_t stamp = 1, left = total, mindeg = 0, out = 0;
  while (left > 0) {
    while (d->head[mindeg] < 0) mindeg++;
    const int32_t p = d->head[mindeg];
    amd_unlink(d, p);

    /* form the new element: variables of p and of its elements */
    int64_t need = len[p] - ne[p];
    for (int64_t q = 0; q < ne[p]; q++) need += len[d->iw[pos[p] + q]];
    if (d->free + need > d->size && amd_compact(d) != OK) goto done;
    int32_t *iw = d->iw;
    const int32_t nvp = nv[p];
    left -= nvp;
    nv[p] = -nvp;
    const int64_t start = d->free;
    int64_t end = start, degp = 0;
    for (int64_t q = 0; q <= ne[p]; q++) {
      const int32_t e = q < ne[p] ? iw[pos[p] + q] : p;
      const int64_t a = pos[e] + (e == p ? ne[p] : 0), b = pos[e] + len[e];
      for (int64_t t = a; t < b; t++) {
        const int32_t i = iw[t];
        if (nv[i] <= 0) continue;
        degp += nv[i];
        amd_unlink(d, i);
        nv[i] = -nv[i];
        iw[end++] = i;
      }
      if (e != p) {  /* absorbed */
        len[e] = 0;
        elem[e] = 0;
      }
    }
    pos[p] = start;
    len[p] = (int32_t)(end - start);
    ne[p] = 0;
    elem[p] = 1;
    d->free = end;

    /* w[e] - stamp = weight of the variables of e outside of p */
    int64_t wmax = 0;
    for (int64_t t = start; t < end; t++) {
      const int32_t i = iw[t], nvi = -nv[i];
      for (int64_t q = pos[i]; q < pos[i] + ne[i]; q++) {
        const int32_t e = iw[q];
        if (!elem[e]) continue;
        if (w[e] < stamp) {
          w[e] = stamp + deg[e];
          wmax = MAX(wmax, deg[e]);
        }
        w[e] -= nvi;
      }
    }

    /* update the lists and the degrees */
    for (int64_t t = start; t < end; t++) {
      const int32_t i = iw[t], nvi = -nv[i];
      const int64_t a = pos[i], b = a + len[i], m = a + ne[i];
      int64_t q = a, dg = 0;
      uint32_t h = 0;
      for (int64_t r = a; r < m; r++) {
        const int32_t e = iw[r];
        if (!elem[e]) continue;
        const int64_t outside = w[e] - stamp;
        if (outside > 0) {
          dg += outside;
          iw[q++] = e;
          h += (uint32_t)e;
        } else {  /* aggressive absorption */
          elem[e] = 0;
          len[e] = 0;
        }
      }
      const int64_t nelem = q - a;
      for (int64_t r = m; r < b; r++) {
        const int32_t j = iw[r];
        if (nv[j] <= 0) continue;  /* absorbed, eliminated or in p */
        dg += nv[j];
        iw[q++] = j;
        h += (uint32_t)j;
      }
      if (q == a) {  /* adjacent to p only: eliminate together with p */
        nv[p] += nv[i];
        left -= nvi;
        degp -= nvi;
        nv[i] = 0;
        len[i] = 0;
        d->link[d->last[p]] = i;
        d->last[p] = d->last[i];
        continue;
      }
      deg[i] = (int32_t)MIN((int64_t)deg[i], dg);
      /* p becomes the first element; there is room, because p itself or
         one of the elements absorbed by p was dropped above */
      iw[q] = iw[a + nelem];
      iw[a + nelem] = iw[a];
      iw[a] = p;
      ne[i] = (int32_t)(nelem + 1);
      len[i] = (int32_t)(q + 1 - a);
      h %= (uint32_t)n;
      hash[i] = h;
      hnext[i] = hhead[h];
      hhead[h] = i;
    }
    stamp += wmax + 1;

    /* merge the variables with identical lists */
    for (int64_t t = start; t < end; t++) {
      if (nv[iw[t]] == 0) continue;
      const uint32_t h = hash[iw[t]];
      int32_t i = hhead[h];
      hhead[h] = -1;
      for (; i >= 0 && hnext[i] >= 0; i = hnext[i]) {
        for (int64_t q = pos[i] + 1; q < pos[i] + len[i]; q++)
          w[iw[q]] = stamp;
        int32_t before = i;
        for (int32_t j = hnext[i]; j >= 0; j = hnext[j]) {
          int same = len[j] == len[i] && ne[j] == ne[i];
          for (int64_t q = pos[j] + 1; same && q < pos[j] + len[j]; q++)
            same = w[iw[q]] == stamp;
          if (same) {
            nv[i] += nv[j];
            nv[j] = 0;
            len[j] = 0;
            d->link[d->last[i]] = j;
            d->last[i] = d->last[j];
            hnext[before] = hnext[j];
          } else {
            before = j;
          }
        }
        stamp++;
      }
    }

    /* put the variables back to the degree lists */
    int64_t q = start;
    for (int64_t t = start; t < end; t++) {
      const int32_t i = iw[t], nvi = -nv[i];
      if (nvi == 0) continue;
      nv[i] = nvi;
      int64_t dg = MIN((int64_t)deg[i] + degp - nvi, left - nvi);
      deg[i] = (int32_t)MAX(dg, 0);
      amd_link(d, i);
      mindeg = MIN(mindeg, deg[i]);
      iw[q++] = i;
    }
    d->free = q;
    len[p] = (int32_t)(q - start);
    deg[p] = (int32_t)degp;
    if (len[p] == 0) elem[p] = 0;
    nv[p] = 0;
    for (int32_t i = p; i >= 0; i = d->link[i]) order[out++] = i;
  }
  status = OK;
done:
  free(mem8);
  free(mem4);
  free(hhead);
  free(d->iw);
  return status;
}

/* binary heap of vertices with the largest gain first */
struct heap { int32_t *item, *where; int64_t *key; int64_t n; };

static void heap_place(struct heap *h, int64_t i, int32_t v)
{
  h->item[i] = v;
  h->where[v] = (int32_t)i;
}

static void heap_fix(struct heap *h, int64_t i)
{
  const int32_t v = h->item[i];
  const int64_t key = h->key[v];
  while (i > 0 && h->key[h->item[(i - 1) / 2]] < key) {
    heap_place(h, i, h->item[(i - 1) / 2]);
    i = (i - 1) / 2;
  }
  for (;;) {
    int64_t c = 2 * i + 1;
    if (c >= h->n) break;
    if (c + 1 < h->n && h->key[h->item[c + 1]] > h->key[h->item[c]]) c++;
    if (h->key[h->item[c]] <= key) break;
    heap_place(h, i, h->item[c]);
    i = c;
  }
  heap_place(h, i, v);
}

static void heap_insert(struct heap *h, int32_t v, int64_t key)
{
  h->key[v] = key;
  h->item[h->n] = v;
  heap_fix(h, h->n++);
}

static void heap_remove(struct heap *h, int32_t v)
{
  const int64_t i = h->where[v];
  if (i < 0) return;
  h->where[v] = -1;
  if (i != --h->n) {
    h->item[i] = h->item[h->n];
    heap_fix(h, i);
  }
}

/* Vertex separator: part[v] is 0 or 1 for the sides and 2 for the separator.
   There are no edges between the sides.  The only operation is moving a
   vertex v of the separator to the side a, which pulls the neighbors of v on
   the other side to the separator: the weight of the separator decreases by
   gain = vw[v] - (weight of the pulled neighbors). */
struct split {
  const struct graph *g;
  int8_t *part;
  int64_t w[3];
  int64_t *other[2];   /* weight of the neighbors of v on side 0 and 1 */
  struct heap h[2];    /* candidates for moving to side 0 and 1 */
  int32_t *locked, *log, *list;
  int64_t nlog;
  int32_t pass;
  void *mem4, *mem8;
};

static int split_init(struct split *s, const struct graph *g, int8_t *part)
{
  const int64_t n = g->n;
  memset(s, 0, sizeof(*s));
  s->g = g;
  s->part = part;
  int64_t *m8 = s->mem8 = alloc(4 * n, sizeof(int64_t));
  int32_t *m4 = s->mem4 = alloc(9 * n, sizeof(int32_t));
  if (!m8 || !m4) {
    free(m8);
    free(m4);
    return NO_MEMORY;
  }
  s->other[0] = m8;
  s->other[1] = m8 + n;
  s->h[0].key = m8 + 2 * n;
  s->h[1].key = m8 + 3 * n;
  s->h[0].item = m4;
  s->h[1].item = m4 + n;
  s->h[0].where = m4 + 2 * n;
  s->h[1].where = m4 + 3 * n;
  s->locked = m4 + 4 * n;
  s->list = m4 + 5 * n;       /* n */
  s->log = m4 + 6 * n;        /* 3 n */
  for (int64_t i = 0; i < n; i++) {
    s->h[0].where[i] = s->h[1].where[i] = -1;
    s->locked[i] = 0;
  }
  return OK;
}

static void split_free(struct split *s)
{
  free(s->mem4);
  free(s->mem8);
}

static void split_weights(struct split *s)
{
  s->w[0] = s->w[1] = s->w[2] = 0;
  for (int64_t v = 0; v < s->g->n; v++) s->w[s->part[v]] += s->g->vw[v];
}

static void split_scan(struct split *s, int32_t v)
{
  int64_t o[3] = {0, 0, 0};
  for (int64_t p = s->g->ptr[v]; p < s->g->ptr[v + 1]; p++)
    o[s->part[s->g->adj[p]]] += s->g->vw[s->g->adj[p]];
  s->other[0][v] = o[0];
  s->other[1][v] = o[1];
}

static void split_offer(struct split *s, int32_t v)
{
  if (s->locked[v] == s->pass) return;
  heap_insert(&s->h[0], v, s->g->vw[v] - s->other[1][v]);
  heap_insert(&s->h[1], v, s->g->vw[v] - s->other[0][v]);
}

/* move v from the separator to the side a; pulled vertices are logged */
static void split_move(struct split *s, int32_t v, int a)
{
  const struct graph *g = s->g;
  const int b = 1 - a;
  heap_remove(&s->h[0], v);
  heap_remove(&s->h[1], v);
  s->locked[v] = s->pass;
  s->part[v] = (int8_t)a;
  s->w[2] -= g->vw[v];
  s->w[a] += g->vw[v];
  s->log[s->nlog++] = v;
  for (int64_t p = g->ptr[v]; p < g->ptr[v + 1]; p++) {
    const int32_t u = g->adj[p];
    if (s->part[u] == 2) {
      s->other[a][u] += g->vw[v];
      if (s->h[b].where[u] >= 0) {
        s->h[b].key[u] -= g->vw[v];
        heap_fix(&s->h[b], s->h[b].where[u]);
      }
    } else if (s->part[u] == b) {
      s->part[u] = 2;
      s->w[b] -= g->vw[u];
      s->w[2] += g->vw[u];
      s->log[s->nlog++] = -1 - u;
      split_scan(s, u);
      for (int64_t q = g->ptr[u]; q < g->ptr[u + 1]; q++) {
        const int32_t t = g->adj[q];
        if (s->part[t] != 2) continue;
        s->other[b][t] -= g->vw[u];
        if (s->h[a].where[t] >= 0) {
          s->h[a].key[t] += g->vw[u];
          heap_fix(&s->h[a], s->h[a].where[t]);
        }
      }
      split_offer(s, u);
    }
  }
}

/* smaller is better: weight of the separator, balance as a tie-breaker */
static double split_score(const struct split *s, int64_t limit)
{
  const double big = (double)MAX(s->w[0], s->w[1]);
  const double small = (double)MIN(s->w[0], s->w[1]);
  double score = (double)s->w[2] * (1. + .2 * (big - small)
                                    / (double)s->g->weight);
  if (big > (double)limit) score += 10. * (big - (double)limit);
  return score + 1e-3 * (big - small) / (double)s->g->weight;
}

/* Fiduccia-Mattheyses refinement with hill climbing */
static void split_refine(struct split *s, int passes)
{
  const struct graph *g = s->g;
  const int64_t limit = (int64_t)(.6 * (double)g->weight) + 1;
  const int64_t patience = MAX(30, MIN(300, g->n / 50));
  int64_t nlist = 0;
  split_weights(s);
  for (int64_t v = 0; v < g->n; v++)
    if (s->part[v] == 2) s->list[nlist++] = (int32_t)v;
  for (int pass = 0; pass < passes; pass++) {
    s->pass++;
    s->nlog = 0;
    s->h[0].n = s->h[1].n = 0;
    for (int64_t i = 0; i < nlist; i++) {
      split_scan(s, s->list[i]);
      split_offer(s, s->list[i]);
    }
    const double first = split_score(s, limit);
    double best = first;
    int64_t nbest = 0, idle = 0;
    int64_t wbest[3] = {s->w[0], s->w[1], s->w[2]};
    /* a vertex is logged when it is pulled and when it is moved */
    while (idle < patience && (s->h[0].n > 0 || s->h[1].n > 0)) {
      int a = s->w[0] <= s->w[1] ? 0 : 1;
      if (s->h[a].n == 0) a = 1 - a;
      const int b = 1 - a;
      if (s->h[b].n > 0) {
        const int32_t vb = s->h[b].item[0];
        if (s->h[b].key[vb] > s->h[a].key[s->h[a].item[0]]
            && s->w[b] + g->vw[vb] <= limit)
          a = b;
      }
      split_move(s, s->h[a].item[0], a);
      const double score = split_score(s, limit);
      if (score < best) {
        best = score;
        nbest = s->nlog;
        memcpy(wbest, s->w, sizeof(wbest));
        idle = 0;
      } else {
        idle++;
      }
    }
    /* empty the heaps, return to the best state */
    for (int a = 0; a < 2; a++) {
      for (int64_t i = 0; i < s->h[a].n; i++)
        s->h[a].where[s->h[a].item[i]] = -1;
      s->h[a].n = 0;
    }
    int8_t *part = s->part;
    int64_t end = s->nlog;
    while (end > nbest) {
      /* undo the last move: the pulled vertices follow the moved one */
      int64_t i = end - 1;
      while (s->log[i] < 0) i--;
      const int8_t a = part[s->log[i]];
      for (int64_t q = i + 1; q < end; q++)
        part[-1 - s->log[q]] = (int8_t)(1 - a);
      part[s->log[i]] = 2;
      end = i;
    }
    memcpy(s->w, wbest, sizeof(wbest));
    /* new list of the separator */
    int64_t m = 0;
    for (int64_t i = 0; i < nlist; i++)
      if (part[s->list[i]] == 2) s->list[m++] = s->list[i];
    s->pass++;  /* 'locked' marks the vertices already in the list */
    for (int64_t i = 0; i < m; i++) s->locked[s->list[i]] = s->pass;
    for (int64_t i = 0; i < nbest; i++) {
      if (s->log[i] >= 0) continue;
      const int32_t u = -1 - s->log[i];
      if (part[u] != 2 || s->locked[u] == s->pass) continue;
      s->locked[u] = s->pass;
      s->list[m++] = u;
    }
    nlist = m;
    if (!(best < first)) break;
  }
}

static uint32_t rnd(uint64_t *state)
{
  *state = *state * 6364136223846793005u + 1442695040888963407u;
  return (uint32_t)(*state >> 33);
}

/* separator of a small graph: grow a side from random vertices */
static int split_initial(const struct graph *g, int8_t *best, uint64_t *seed)
{
  struct split s;
  int8_t *part = alloc(g->n, 1);
  if (part == NULL || split_init(&s, g, part) != OK) {
    free(part);
    return NO_MEMORY;
  }
  const int64_t limit = (int64_t)(.6 * (double)g->weight) + 1;
  double score = -1.;
  for (int trial = 0; trial < 12; trial++) {
    memset(part, 1, (size_t)g->n);
    split_weights(&s);
    s.pass++;
    s.nlog = 0;
    s.h[0].n = s.h[1].n = 0;
    while (s.w[0] < s.w[1]) {
      if (s.h[0].n == 0) {  /* start, or a new connected component */
        int32_t v = (int32_t)(rnd(seed) % (uint32_t)g->n);
        while (part[v] != 1) v = (int32_t)((v + 1) % g->n);
        part[v] = 2;
        s.w[1] -= g->vw[v];
        s.w[2] += g->vw[v];
        split_scan(&s, v);
        split_offer(&s, v);
      }
      split_move(&s, s.h[0].item[0], 0);
    }
    for (int a = 0; a < 2; a++) {
      for (int64_t i = 0; i < s.h[a].n; i++) s.h[a].where[s.h[a].item[i]] = -1;
      s.h[a].n = 0;
    }
    split_refine(&s, 6);
    const double t = split_score(&s, limit);
    if (score < 0. || t < score) {
      score = t;
      memcpy(best, part, (size_t)g->n);
    }
  }
  split_free(&s);
  free(part);
  return OK;
}

/* heavy edge matching; cmap: vertex -> coarse vertex */
static struct graph *coarsen(const struct graph *g, int32_t *cmap,
                             int64_t maxvw)
{
  const int64_t n = g->n;
  int32_t *order = alloc(n, sizeof(int32_t));
  int32_t *mate = alloc(n, sizeof(int32_t));
  int64_t *slot = NULL;
  struct graph *c = NULL;
  int64_t count[66] = {0};
  if (!order || !mate) goto done;
  /* vertices of small degree first: they have few choices */
  for (int64_t v = 0; v < n; v++)
    count[MIN(g->ptr[v + 1] - g->ptr[v], 64) + 1]++;
  for (int i = 0; i < 65; i++) count[i + 1] += count[i];
  for (int64_t v = 0; v < n; v++) {
    order[count[MIN(g->ptr[v + 1] - g->ptr[v], 64)]++] = (int32_t)v;
    cmap[v] = -1;
  }
  int32_t nc = 0;
  for (int64_t i = 0; i < n; i++) {
    const int32_t v = order[i];
    if (cmap[v] >= 0) continue;
    int32_t m = v, heavy = 0;
    for (int64_t p = g->ptr[v]; p < g->ptr[v + 1]; p++) {
      const int32_t u = g->adj[p];
      if (cmap[u] < 0 && g->ew[p] > heavy
          && (int64_t)g->vw[u] + g->vw[v] <= maxvw) {
        heavy = g->ew[p];
        m = u;
      }
    }
    mate[v] = m;
    mate[m] = v;
    cmap[v] = cmap[m] = nc;
    order[nc++] = v;  /* nc <= i: does not overwrite unread entries */
  }
  slot = alloc(nc, sizeof(int64_t));
  c = graph_new(nc, g->ptr[n]);
  if (slot == NULL || c == NULL) {
    graph_free(c);
    c = NULL;
    goto done;
  }
  for (int64_t i = 0; i < nc; i++) slot[i] = -1;
  int64_t q = 0;
  for (int32_t i = 0; i < nc; i++) {
    const int64_t start = q;
    const int32_t v[2] = {order[i], mate[order[i]]};
    c->vw[i] = 0;
    for (int t = 0; t < (v[0] == v[1] ? 1 : 2); t++) {
      c->vw[i] += g->vw[v[t]];
      for (int64_t p = g->ptr[v[t]]; p < g->ptr[v[t] + 1]; p++) {
        const int32_t u = cmap[g->adj[p]];
        if (u == i) continue;
        if (slot[u] >= start) {
          c->ew[slot[u]] += g->ew[p];
        } else {
          slot[u] = q;
          c->adj[q] = u;
          c->ew[q++] = g->ew[p];
        }
      }
    }
    c->ptr[i + 1] = q;
  }
  c->weight = g->weight;
done:
  free(order);
  free(mate);
  free(slot);
  return c;
}

/* multilevel vertex separator */
static int find_separator(const struct graph *g, int8_t *part, uint64_t seed)
{
  enum { LEVELS = 64, COARSEST = 100 };
  const struct graph *graphs[LEVELS];
  int32_t *cmap[LEVELS];
  int nlevel = 0, status = OK;
  graphs[0] = g;
  while (nlevel + 1 < LEVELS && graphs[nlevel]->n > COARSEST) {
    const struct graph *f = graphs[nlevel];
    cmap[nlevel] = alloc(f->n, sizeof(int32_t));
    struct graph *c = cmap[nlevel] == NULL ? NULL
      : coarsen(f, cmap[nlevel], MAX(2, 3 * g->weight / (2 * COARSEST)));
    if (c == NULL) {
      free(cmap[nlevel]);
      status = NO_MEMORY;
      break;
    }
    graphs[++nlevel] = c;
    if ((double)c->n > .95 * (double)f->n) break;
  }
  int8_t *fine = NULL, *coarse = NULL;
  if (status == OK) {
    coarse = alloc(g->n, 1);
    fine = alloc(g->n, 1);
    status = coarse != NULL && fine != NULL
      ? split_initial(graphs[nlevel], coarse, &seed) : NO_MEMORY;
  }
  for (int l = nlevel; l > 0; l--) {
    const struct graph *f = graphs[l - 1];
    if (status == OK) {
      struct split s;
      for (int64_t v = 0; v < f->n; v++) fine[v] = coarse[cmap[l - 1][v]];
      status = split_init(&s, f, fine);
      if (status == OK) {
        split_refine(&s, 6);
        split_free(&s);
      }
      int8_t *t = fine;
      fine = coarse;
      coarse = t;
    }
    free(cmap[l - 1]);
    graph_free((struct graph *)graphs[l]);
  }
  if (status == OK) memcpy(part, coarse, (size_t)g->n);
  free(fine);
  free(coarse);
  return status;
}

#define LEAF 200  /* smaller graphs are ordered by minimum degree */

/* nested dissection of a subgraph: writes order[0..n] */
struct dissect {
  struct graph *g;
  int32_t *label;    /* vertices in the original graph */
  int32_t *order;
  uint64_t seed;
};

static void dissect_free(struct dissect *d)
{
  if (d == NULL) return;
  graph_free(d->g);
  free(d->label);
  free(d);
}

/* subgraph induced by the vertices with part[v] == a */
static struct dissect *subgraph(const struct dissect *d, const int8_t *part,
                                int a, int32_t *local)
{
  const struct graph *g = d->g;
  int64_t n = 0, nnz = 0;
  for (int64_t v = 0; v < g->n; v++)
    if (part[v] == a) {
      local[v] = (int32_t)n++;
      nnz += g->ptr[v + 1] - g->ptr[v];
    }
  struct dissect *s = calloc(1, sizeof(*s));
  if (s == NULL) return NULL;
  s->g = graph_new(n, nnz);
  s->label = alloc(n, sizeof(int32_t));
  if (!s->g || !s->label) {
    dissect_free(s);
    return NULL;
  }
  int64_t q = 0, i = 0;
  s->g->weight = 0;
  for (int64_t v = 0; v < g->n; v++) {
    if (part[v] != a) continue;
    for (int64_t p = g->ptr[v]; p < g->ptr[v + 1]; p++)
      if (part[g->adj[p]] == a) {
        s->g->adj[q] = local[g->adj[p]];
        s->g->ew[q++] = 1;
      }
    s->g->vw[i] = g->vw[v];
    s->g->weight += g->vw[v];
    s->label[i++] = d->label[v];
    s->g->ptr[i] = q;
  }
  return s;
}

static void dissect_task(void *ctx, int64_t arg, struct worker *wk)
{
  struct dissect *d = ctx, *sub[2] = {NULL, NULL};
  struct graph *g = d->g;
  const int64_t n = g->n;
  int8_t *part = NULL;
  int32_t *local = NULL;
  int status = OK;
  if (pool_failed(wk->pool)) goto done;
  int64_t count[3] = {0, 0, 0};
  if (n > LEAF && arg == 0) {
    part = alloc(n, 1);
    local = alloc(n, sizeof(int32_t));
    status = part && local ? find_separator(g, part, d->seed) : NO_MEMORY;
    if (status != OK) goto done;
    for (int64_t v = 0; v < n; v++) count[part[v]]++;
  }
  /* no useful separator, e.g., a dense graph */
  if (count[0] == 0 || count[1] == 0 || 2 * count[2] > n) {
    status = amd_order(g, d->order);
    if (status == OK)
      for (int64_t i = 0; i < n; i++) d->order[i] = d->label[d->order[i]];
    goto done;
  }
  int32_t *o = d->order + count[0] + count[1];
  for (int64_t v = 0; v < n; v++)
    if (part[v] == 2) *o++ = d->label[v];
  for (int a = 0; a < 2; a++) {
    sub[a] = subgraph(d, part, a, local);
    if (sub[a] == NULL) {
      status = NO_MEMORY;
      goto done;
    }
    sub[a]->order = d->order + (a == 0 ? 0 : count[0]);
    sub[a]->seed = d->seed * 2 + (uint64_t)a + 1;
  }
  graph_free(d->g);  /* not needed by the subtrees */
  d->g = NULL;
  for (int a = 0; a < 2; a++) {
    if (sub[a]->g->n > 2000) {
      if (pool_push(wk->pool, dissect_task, sub[a], 0,
                    (double)sub[a]->g->n) != 0) {
        status = NO_MEMORY;
        goto done;
      }
    } else {
      dissect_task(sub[a], 0, wk);
    }
    sub[a] = NULL;  /* freed by the task */
  }
done:
  if (status != OK) pool_status(wk->pool, status);
  dissect_free(sub[0]);
  dissect_free(sub[1]);
  dissect_free(d);
  free(part);
  free(local);
}

static uint64_t mix(uint64_t x)
{
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
  return x ^ (x >> 31);
}

enum { NATURAL = 0, MINDEG = 1, DISSECT = 2, AUTO = 3 };

/* Order the graph of a symmetric matrix: perm[new] = old.  Vertices with the
   same neighbors, e.g., the components of a vector at a node, are merged and
   nearly dense rows are moved to the end. */
static int fill_reducing_order(int64_t n, const int64_t *ptr,
                               const int32_t *idx, int method,
                               int64_t nthreads, int32_t *perm)
{
  int status = NO_MEMORY;
  uint64_t *hash = alloc(n, sizeof(uint64_t));
  int32_t *rep = alloc(n, sizeof(int32_t));    /* vertex -> its group */
  int32_t *head = alloc(n, sizeof(int32_t));   /* members of a group */
  int32_t *next = alloc(n, sizeof(int32_t));
  int32_t *seen = alloc(n, sizeof(int32_t));
  int32_t *order = alloc(n, sizeof(int32_t));
  struct dissect *d = calloc(1, sizeof(*d));
  int64_t nd = 0, ng = 0, nnz = 0;
  if (!hash || !rep || !head || !next || !seen || !order || !d) goto done;

  const double dense = MAX(16., 10. * sqrt((double)n));
  for (int64_t v = 0; v < n; v++) {
    hash[v] = mix((uint64_t)v + 1);
    for (int64_t p = ptr[v]; p < ptr[v + 1]; p++)
      if (idx[p] != v) hash[v] += mix((uint64_t)idx[p] + 1);
    seen[v] = -1;
    rep[v] = -1;
    if ((double)(ptr[v + 1] - ptr[v]) > dense) {
      rep[v] = -2;
      perm[n - ++nd] = (int32_t)v;
    }
  }
  for (int64_t v = 0; v < n; v++) {
    if (rep[v] != -1) continue;
    const int32_t c = (int32_t)ng++;
    rep[v] = c;
    head[c] = (int32_t)v;
    next[v] = -1;
    int32_t tail = (int32_t)v;
    int marked = 0;
    for (int64_t p = ptr[v]; p < ptr[v + 1]; p++) {
      const int32_t u = idx[p];
      if (u <= v || rep[u] != -1 || hash[u] != hash[v]
          || ptr[u + 1] - ptr[u] != ptr[v + 1] - ptr[v]) continue;
      if (!marked)
        for (int64_t q = ptr[v]; q < ptr[v + 1]; q++)
          seen[idx[q]] = (int32_t)v;
      seen[v] = (int32_t)v;
      marked = 1;
      int same = 1;
      for (int64_t q = ptr[u]; same && q < ptr[u + 1]; q++)
        same = seen[idx[q]] == v;
      if (!same) continue;
      rep[u] = c;
      next[tail] = u;
      next[u] = -1;
      tail = u;
    }
  }
  for (int64_t c = 0; c < ng; c++) nnz += ptr[head[c] + 1] - ptr[head[c]];
  d->g = graph_new(ng, nnz);
  d->label = alloc(ng, sizeof(int32_t));
  if (!d->g || !d->label) goto done;
  for (int64_t v = 0; v < n; v++) seen[v] = -1;
  int64_t q = 0;
  for (int64_t c = 0; c < ng; c++) {
    d->label[c] = (int32_t)c;
    d->g->vw[c] = 0;
    for (int32_t v = head[c]; v >= 0; v = next[v]) d->g->vw[c]++;
    seen[c] = (int32_t)c;
    for (int64_t p = ptr[head[c]]; p < ptr[head[c] + 1]; p++) {
      const int32_t u = rep[idx[p]];
      if (u < 0 || seen[u] == c) continue;
      seen[u] = (int32_t)c;
      d->g->adj[q] = u;
      d->g->ew[q++] = 1;
    }
    d->g->ptr[c + 1] = q;
  }
  d->g->weight = n - nd;
  d->order = order;
  d->seed = 1;
  status = OK;
  if (ng > 0) {
    if (method == MINDEG) {
      status = amd_order(d->g, order);
    } else {
      struct dissect *root = d;
      d = NULL;  /* freed by the task */
      status = pool_run(nthreads, dissect_task, root);
    }
  }
  if (status == OK) {
    q = 0;
    for (int64_t i = 0; i < ng; i++)
      for (int32_t v = head[order[i]]; v >= 0; v = next[v]) perm[q++] = v;
  }
done:
  free(hash);
  free(rep);
  free(head);
  free(next);
  free(seen);
  free(order);
  dissect_free(d);
  return status;
}

/* ------------------------------------------------------------------------
   4. symbolic analysis

   The matrix is given by the pattern of both triangles in compressed form;
   as it is symmetric, columns and rows are the same thing.
   ------------------------------------------------------------------------ */

struct symbolic {
  int64_t n, ns;         /* size, number of supernodes */
  int32_t *perm, *iperm; /* perm[new] = old */
  int64_t *start;        /* columns of supernode s: start[s]..start[s + 1] */
  int64_t *rowptr;       /* rows below the diagonal block: rows[rowptr[s]].. */
  int32_t *rows;         /* sorted */
  int32_t *parent;       /* assembly tree, -1 for the roots; postordered */
  int32_t *size;         /* number of supernodes in the subtree */
  int64_t *panel;        /* offset of the panel of s in the factor */
  double *work;          /* operations in the subtree */
  double flops;
  int64_t nnz;
};

void csolvers_symbolic_free(struct symbolic *s)
{
  if (s == NULL) return;
  free(s->perm);
  free(s->iperm);
  free(s->start);
  free(s->rowptr);
  free(s->rows);
  free(s->parent);
  free(s->size);
  free(s->panel);
  free(s->work);
  free(s);
}

/* Postorder of a forest: post[k] = k-th node.  The children of a node are
   visited in the order of the linked lists. */
static void postorder(int64_t n, const int32_t *head, const int32_t *next,
                      const int32_t *parent, const int32_t *roots,
                      int64_t nroots, int32_t *post, int32_t *cur)
{
  int64_t k = 0;
  memcpy(cur, head, sizeof(int32_t) * (size_t)n);
  for (int64_t r = 0; r < nroots; r++) {
    int32_t v = roots[r];
    for (;;) {
      while (cur[v] >= 0) {
        const int32_t c = cur[v];
        cur[v] = next[c];
        v = c;
      }
      post[k++] = v;
      if (v == roots[r]) break;
      v = parent[v];
    }
  }
}

static int cmp_int32(const void *a, const void *b)
{
  const int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
  return (x > y) - (x < y);
}

/* sort nonnegative integers; tmp has room for n */
static void sort_rows(int32_t *x, int64_t n, int32_t *tmp)
{
  if (n <= 24) {
    for (int64_t i = 1; i < n; i++) {
      const int32_t v = x[i];
      int64_t j = i;
      for (; j > 0 && x[j - 1] > v; j--) x[j] = x[j - 1];
      x[j] = v;
    }
    return;
  }
  if (n < 512) {
    qsort(x, (size_t)n, sizeof(int32_t), cmp_int32);
    return;
  }
  for (int shift = 0; shift < 32; shift += 8) {  /* radix sort */
    int64_t count[257] = {0};
    for (int64_t i = 0; i < n; i++) count[((x[i] >> shift) & 255) + 1]++;
    for (int i = 0; i < 256; i++) count[i + 1] += count[i];
    for (int64_t i = 0; i < n; i++)
      tmp[count[(x[i] >> shift) & 255]++] = x[i];
    memcpy(x, tmp, sizeof(int32_t) * (size_t)n);
  }
}

/* elimination tree of the permuted matrix (J. Liu) */
static void elimination_tree(int64_t n, const int64_t *ptr,
                             const int32_t *idx, const int32_t *perm,
                             const int32_t *iperm, int32_t *parent,
                             int32_t *root)
{
  for (int64_t j = 0; j < n; j++) {
    parent[j] = root[j] = -1;
    for (int64_t p = ptr[perm[j]]; p < ptr[perm[j] + 1]; p++) {
      int32_t i = iperm[idx[p]];
      while (i >= 0 && i < j) {  /* with path compression */
        const int32_t t = root[i];
        root[i] = (int32_t)j;
        if (t < 0) parent[i] = (int32_t)j;
        i = t;
      }
    }
  }
}

/* Number of entries in the columns of the factor, diagonal included; the
   matrix has to be postordered.  J. Gilbert, E. Ng, B. Peyton, An efficient
   algorithm to compute row and column counts for sparse Cholesky
   factorization, SIAM J. Matrix Anal. Appl. 15 (1994). */
static void column_counts(int64_t n, const int64_t *ptr, const int32_t *idx,
                          const int32_t *perm, const int32_t *iperm,
                          const int32_t *parent, int64_t *count, int32_t *tmp)
{
  int32_t *first = tmp, *seen = tmp + n, *leaf = tmp + 2 * n,
          *set = tmp + 3 * n;
  for (int64_t j = 0; j < n; j++) {
    first[j] = seen[j] = leaf[j] = -1;
    set[j] = (int32_t)j;
    count[j] = 0;
  }
  for (int32_t j = 0; j < n; j++) {
    if (first[j] < 0) count[j] = 1;  /* leaf of the tree */
    for (int32_t i = j; i >= 0 && first[i] < 0; i = parent[i]) first[i] = j;
  }
  for (int32_t j = 0; j < n; j++) {
    if (parent[j] >= 0) count[parent[j]]--;
    for (int64_t p = ptr[perm[j]]; p < ptr[perm[j] + 1]; p++) {
      const int32_t i = iperm[idx[p]];
      if (i <= j || first[j] <= seen[i]) continue;
      /* j is a leaf of the i-th row subtree */
      seen[i] = first[j];
      count[j]++;
      const int32_t before = leaf[i];
      leaf[i] = j;
      if (before < 0) continue;
      /* least common ancestor with the previous leaf */
      int32_t q = before;
      while (q != set[q]) q = set[q];
      for (int32_t t = before; t != q;) {
        const int32_t u = set[t];
        set[t] = q;
        t = u;
      }
      count[q]--;
    }
    if (parent[j] >= 0) set[j] = parent[j];
  }
  for (int64_t j = 0; j < n; j++)
    if (parent[j] >= 0) count[parent[j]] += count[j];
}

static int analyze(int64_t n, const int64_t *ptr, const int32_t *idx,
                   int64_t method, const int32_t *perm, int64_t nthreads,
                   struct symbolic **out)
{
  int status = NO_MEMORY;
  struct symbolic *s = calloc(1, sizeof(*s));
  int32_t *tree = alloc(10 * n, sizeof(int32_t));
  int64_t *count = alloc(n, sizeof(int64_t));
  int64_t *zeros = alloc(n, sizeof(int64_t));
  int32_t *mark = alloc(n, sizeof(int32_t));
  int32_t *rows = NULL;
  *out = NULL;
  if (!s || !tree || !count || !zeros || !mark) goto done;
  s->n = n;
  s->perm = alloc(n, sizeof(int32_t));
  s->iperm = alloc(n, sizeof(int32_t));
  if (!s->perm || !s->iperm) goto done;
  if (method < 0) memcpy(s->perm, perm, sizeof(int32_t) * (size_t)n);
  else if (method == NATURAL)
    for (int64_t i = 0; i < n; i++) s->perm[i] = (int32_t)i;
  else {
    status = fill_reducing_order(n, ptr, idx, (int)method, nthreads, s->perm);
    if (status != OK) goto done;
    status = NO_MEMORY;
  }
  for (int64_t i = 0; i < n; i++) s->iperm[s->perm[i]] = (int32_t)i;

  /* postorder the elimination tree */
  int32_t *parent = tree, *head = tree + n, *next = tree + 2 * n,
          *roots = tree + 3 * n, *post = tree + 4 * n, *tmp = tree + 5 * n;
  elimination_tree(n, ptr, idx, s->perm, s->iperm, parent, tmp);
  int64_t nroots = 0;
  for (int64_t j = 0; j < n; j++) head[j] = -1;
  for (int64_t j = n - 1; j >= 0; j--) {
    if (parent[j] < 0) continue;
    next[j] = head[parent[j]];
    head[parent[j]] = (int32_t)j;
  }
  for (int64_t j = 0; j < n; j++)
    if (parent[j] < 0) roots[nroots++] = (int32_t)j;
  postorder(n, head, next, parent, roots, nroots, post, tmp);
  for (int64_t k = 0; k < n; k++) {
    tmp[n + k] = s->perm[post[k]];
    mark[post[k]] = (int32_t)k;
  }
  for (int64_t k = 0; k < n; k++) {
    s->perm[k] = tmp[n + k];
    s->iperm[s->perm[k]] = (int32_t)k;
    next[k] = parent[post[k]] < 0 ? -1 : mark[parent[post[k]]];
  }
  memcpy(parent, next, sizeof(int32_t) * (size_t)n);
  column_counts(n, ptr, idx, s->perm, s->iperm, parent, count, tmp);

  /* Fundamental supernodes, identified by their last column.  The arrays
     below are indexed by the supernode: 'len' columns, 'count' of the first
     column as the size of the front. */
  int32_t *super = next, *nchild = tmp, *len = tmp + n, *up = tmp + 2 * n,
          *order = tmp + 3 * n, *into = tmp + 4 * n;
  for (int64_t j = 0; j < n; j++) nchild[j] = 0;
  for (int64_t j = 0; j < n; j++) if (parent[j] >= 0) nchild[parent[j]]++;
  int64_t ns = 0;
  for (int64_t j = 0; j < n; j++) {
    if (j > 0 && parent[j - 1] == j && count[j - 1] == count[j] + 1
        && nchild[j] == 1) {
      len[ns - 1]++;
    } else {
      len[ns] = 1;
      count[ns] = count[j];  /* ns <= j */
      post[ns++] = (int32_t)j;  /* first column */
    }
    super[j] = (int32_t)(ns - 1);
  }
  for (int64_t t = 0; t < ns; t++) {
    const int32_t p = parent[post[t] + len[t] - 1];
    up[t] = p < 0 ? -1 : super[p];
    head[t] = -1;
    zeros[t] = 0;
    into[t] = (int32_t)t;
  }

  /* Merge children into their parents when it creates few zeros: larger
     supernodes are faster.  The limits are those of CHOLMOD.  The parent has
     a larger index, so the children are final when a parent is visited. */
  for (int64_t t = 0; t < ns; t++) {
    const int32_t p = up[t];
    /* children of t with the largest fronts first */
    for (;;) {
      int32_t best = -1, prev = -1;
      double least = 0.;
      for (int32_t c = head[t], q = -1; c >= 0; q = c, c = roots[c]) {
        const double kc = len[c], k = kc + len[t];
        const double m = (double)(count[t] - len[t]);
        const double total = k * (k + 1.) / 2. + k * m;
        const double z = (double)(zeros[c] + zeros[t])
          + kc * (double)(len[t] + count[t] - len[t] + kc - count[c]);
        if (best >= 0 && z >= least) continue;
        const double f = z / total;
        if (k <= 4. || (k <= 16. && f < .8) || (k <= 48. && f < .1)
            || f < .05) {
          best = c;
          prev = q;
          least = z;
        }
      }
      if (best < 0) break;
      if (prev < 0) head[t] = roots[best]; else roots[prev] = roots[best];
      zeros[t] = (int64_t)least;
      len[t] += len[best];
      count[t] += len[best];
      into[best] = (int32_t)t;
      /* the children of the merged child */
      for (int32_t c = head[best]; c >= 0;) {
        const int32_t q = roots[c];
        roots[c] = head[t];
        head[t] = c;
        c = q;
      }
    }
    if (p >= 0) {
      roots[t] = head[p];
      head[p] = (int32_t)t;
    }
  }

  /* number the merged supernodes; the largest update matrix first, which
     reduces the memory of the stack */
  int64_t m = 0, nr = 0;
  for (int64_t t = 0; t < ns; t++) {
    if (into[t] != t) continue;
    int32_t list = -1;
    for (int32_t c = head[t]; c >= 0;) {
      const int32_t q = roots[c];
      int32_t *at = &list;
      while (*at >= 0 && count[*at] - len[*at] > count[c] - len[c])
        at = &roots[*at];
      roots[c] = *at;
      *at = c;
      up[c] = (int32_t)t;
      c = q;
    }
    head[t] = list;
    m++;
  }
  for (int64_t t = 0; t < ns; t++)
    if (into[t] == t && up[t] < 0) nchild[nr++] = (int32_t)t;
  postorder(ns, head, roots, up, nchild, nr, order, mark);

  s->ns = m;
  s->start = alloc(m + 1, sizeof(int64_t));
  s->rowptr = alloc(m + 1, sizeof(int64_t));
  s->panel = alloc(m + 1, sizeof(int64_t));
  s->parent = alloc(m, sizeof(int32_t));
  s->size = alloc(m, sizeof(int32_t));
  s->work = alloc(m, sizeof(double));
  if (!s->start || !s->rowptr || !s->panel || !s->parent || !s->size
      || !s->work) goto done;
  s->start[0] = s->rowptr[0] = s->panel[0] = 0;
  for (int64_t k = 0; k < m; k++) mark[order[k]] = (int32_t)k;
  for (int64_t k = 0; k < m; k++) {
    const int32_t t = order[k];
    const int64_t q = len[t], r = count[t] - len[t];
    s->start[k + 1] = s->start[k] + q;
    s->rowptr[k + 1] = s->rowptr[k] + r;
    s->panel[k + 1] = s->panel[k] + q * (q + r);
    s->parent[k] = up[t] < 0 ? -1 : mark[up[t]];
    s->size[k] = 1;
    s->work[k] = 0.;
    s->nnz += q * (q + 1) / 2 + q * r;
  }
  for (int64_t k = 0; k < m; k++) {
    const double q = (double)(s->start[k + 1] - s->start[k]);
    const double r = (double)(s->rowptr[k + 1] - s->rowptr[k]);
    const double w = q * q * q / 3. + q * q * r + q * r * r;
    s->flops += w;
    s->work[k] += w + 50. * (q + r);  /* with some overhead */
    if (s->parent[k] >= 0) {
      s->work[s->parent[k]] += s->work[k];
      s->size[s->parent[k]] += s->size[k];
    }
  }

  /* number the columns: those of a merged child precede the parent's */
  for (int64_t t = ns - 1; t >= 0; t--)
    if (into[t] != t) into[t] = into[into[t]];
  for (int64_t k = 0; k < m; k++) count[k] = s->start[k];
  for (int64_t j = 0; j < n; j++) {
    const int64_t k = mark[into[super[j]]];
    tmp[count[k]++] = s->perm[j];
  }
  for (int64_t k = 0; k < n; k++) {
    s->perm[k] = tmp[k];
    s->iperm[tmp[k]] = (int32_t)k;
  }

  /* rows of the supernodes: union of the rows of the children and the
     entries of the matrix */
  s->rows = rows = alloc(s->rowptr[m], sizeof(int32_t));
  if (rows == NULL) goto done;
  for (int64_t k = 0; k < m; k++) head[k] = -1;
  for (int64_t j = 0; j < n; j++) mark[j] = -1;
  for (int64_t k = 0; k < m; k++) {
    const int64_t end = s->start[k + 1];
    int64_t q = s->rowptr[k];
    for (int64_t j = s->start[k]; j < end; j++)
      for (int64_t p = ptr[s->perm[j]]; p < ptr[s->perm[j] + 1]; p++) {
        const int32_t i = s->iperm[idx[p]];
        if (i < end || mark[i] == k) continue;
        mark[i] = (int32_t)k;
        rows[q++] = i;
      }
    for (int32_t c = head[k]; c >= 0; c = next[c])
      for (int64_t p = s->rowptr[c]; p < s->rowptr[c + 1]; p++) {
        const int32_t i = rows[p];
        if (i < end || mark[i] == k) continue;
        mark[i] = (int32_t)k;
        rows[q++] = i;
      }
    sort_rows(rows + s->rowptr[k], q - s->rowptr[k], tmp);
    if (s->parent[k] >= 0) {
      next[k] = head[s->parent[k]];
      head[s->parent[k]] = (int32_t)k;
    }
  }
  status = OK;
done:
  free(tree);
  free(count);
  free(zeros);
  free(mark);
  if (status == OK) *out = s;
  else csolvers_symbolic_free(s);
  return status;
}

/* Analyze the pattern.  'method' is an ordering or -1 to use the given
   'perm' (perm[new] = old). */
int64_t csolvers_analyze(int64_t n, const int64_t *ptr, const int32_t *idx,
                         int64_t method, const int32_t *perm,
                         int64_t nthreads, struct symbolic **out)
{
  if (method != AUTO) return analyze(n, ptr, idx, method, perm, nthreads, out);
  /* Minimum degree is fast.  Try nested dissection, too, if the operations
     it is expected to save take longer than the ordering itself. */
  int status = analyze(n, ptr, idx, MINDEG, NULL, nthreads, out);
  if (status != OK || (*out)->flops < 2e4 * (double)ptr[n]) return status;
  struct symbolic *other = NULL;
  status = analyze(n, ptr, idx, DISSECT, NULL, nthreads, &other);
  if (status == OK && other->flops < (*out)->flops) {
    csolvers_symbolic_free(*out);
    *out = other;
  } else {
    csolvers_symbolic_free(other);
  }
  if (status != OK) {
    csolvers_symbolic_free(*out);
    *out = NULL;
  }
  return status;
}

/* ------------------------------------------------------------------------
   5. numeric factorization

   The fronts are processed from the leaves of the assembly tree to the
   roots.  The update matrices of the children are added to the front of the
   parent.  Small subtrees are tasks of one thread, which keeps the update
   matrices on a stack; each front above them is a task on its own, started
   when the last of its children is done, and idle threads help with its
   dense operations.
   ------------------------------------------------------------------------ */

struct numeric {
  const struct symbolic *sym;
  const struct isa *isa;
  const int64_t *ptr;
  const int32_t *idx;
  const double *val;
  double *panels;
  double **update;     /* update matrices passed to the fronts above */
  int32_t *pending;    /* unfinished children of the fronts above */
  int32_t *child, *sibling;  /* in decreasing order */
  int8_t *above;
  int64_t bad;         /* column of a nonpositive pivot */
};

static void bad_pivot(struct numeric *f, struct worker *wk, int64_t column)
{
  pthread_mutex_lock(&wk->pool->mutex);
  if (f->bad < 0) f->bad = column;
  pthread_mutex_unlock(&wk->pool->mutex);
  pool_status(wk->pool, NOT_POSDEF);
}

struct assemble {
  const double *u;      /* update matrix of the child */
  const int32_t *rel;   /* its rows in the front */
  int64_t mc, width;
  const struct front *f;
};

static void loop_assemble(void *ctx, int64_t t)
{
  const struct assemble *a = ctx;
  const struct front *f = a->f;
  const int64_t mc = a->mc;
  for (int64_t j = t * a->width; j < MIN((t + 1) * a->width, mc); j++) {
    const int64_t c = a->rel[j];
    double *y = c < f->k ? f->p + c * f->nf
                         : f->c + (c - f->k) * f->m - f->k;
    const double *u = a->u + j * mc;
    int64_t i = j;
    while (i < mc) {
      /* the rows often come in contiguous runs */
      const int64_t r = a->rel[i];
      if (i + 8 <= mc && a->rel[i + 7] == r + 7) {
        int64_t e = i + 8;
        while (e + 8 <= mc && a->rel[e + 7] == r + (e + 7 - i)) e += 8;
        const double *s = u + i;
        double *d = y + r;
        for (int64_t q = 0; q < e - i; q++) d[q] += s[q];
        i = e;
      } else {
        const int64_t e = MIN(i + 8, mc);
        for (; i < e; i++) y[a->rel[i]] += u[i];
      }
    }
  }
}

/* assemble and factor the front of s; c has to be zero in the lower part.
   'u' are the update matrices of the children in the order of the lists. */
static int process_front(struct numeric *num, int64_t s, double **u,
                         double *c, struct worker *wk, int par)
{
  const struct symbolic *y = num->sym;
  const int64_t begin = y->start[s], end = y->start[s + 1];
  const int32_t *rows = y->rows + y->rowptr[s];
  struct front f;
  f.k = end - begin;
  f.m = y->rowptr[s + 1] - y->rowptr[s];
  f.nf = f.k + f.m;
  f.p = num->panels + y->panel[s];
  f.c = c;
  memset(f.p, 0, sizeof(double) * (size_t)(f.nf * f.k));
  int32_t *map = wk->map;
  for (int64_t j = begin; j < end; j++) map[j] = (int32_t)(j - begin);
  for (int64_t i = 0; i < f.m; i++) map[rows[i]] = (int32_t)(f.k + i);
  for (int64_t j = begin; j < end; j++) {
    double *x = f.p + (j - begin) * f.nf;
    const int64_t v = y->perm[j];
    for (int64_t p = num->ptr[v]; p < num->ptr[v + 1]; p++) {
      const int64_t i = y->iperm[num->idx[p]];
      if (i >= j) x[map[i]] += num->val[p];
    }
  }
  int64_t t = 0;
  for (int32_t q = num->child[s]; q >= 0; q = num->sibling[q], t++) {
    const int64_t mc = y->rowptr[q + 1] - y->rowptr[q];
    if (mc == 0) continue;
    const int32_t *r = y->rows + y->rowptr[q];
    int32_t *rel = (int32_t *)reserve(&wk->l, mc / 2 + 1);
    if (rel == NULL) return NO_MEMORY;
    for (int64_t i = 0; i < mc; i++) rel[i] = map[r[i]];
    struct assemble a = {u[t], rel, mc, 32, &f};
    parfor(wk, par && mc > 400, (mc + 31) / 32, loop_assemble, &a);
  }
  const int info = factor_front(num->isa, &f, wk, par);
  if (info > 0) {
    bad_pivot(num, wk, y->perm[begin + info - 1]);
    return NOT_POSDEF;
  }
  return info;
}

static int worker_map(struct worker *wk, int64_t n)
{
  if (wk->map == NULL) wk->map = alloc(n, sizeof(int32_t));
  return wk->map == NULL ? NO_MEMORY : OK;
}

static void clear_lower(double *c, int64_t m)
{
  for (int64_t j = 0; j < m; j++)
    memset(c + j * m + j, 0, sizeof(double) * (size_t)(m - j));
}

/* The subtree of 'root' by one thread.  The update matrices are on two
   stacks, for the odd and the even levels of the tree: when a front is
   assembled, its children are on the top of the other stack and can be
   popped without moving the new update matrix. */
static int process_subtree(struct numeric *num, int64_t root,
                           struct worker *wk)
{
  const struct symbolic *y = num->sym;
  const int64_t first = root + 1 - y->size[root], n = y->size[root];
  int64_t top[2] = {0, 0}, peak[2] = {0, 0}, most = 0;
  int8_t *level = alloc(n, 1);
  double **u = NULL;
  int status = NO_MEMORY;
  if (level == NULL) return NO_MEMORY;
  level[n - 1] = 0;
  for (int64_t s = root - 1; s >= first; s--)
    level[s - first] = !level[y->parent[s] - first];
  for (int pass = 0; pass < 2; pass++) {
    for (int64_t s = first; s <= root; s++) {
      const int l = level[s - first];
      const int64_t m = y->rowptr[s + 1] - y->rowptr[s];
      int64_t nc = 0, below = top[!l];
      for (int32_t q = num->child[s]; q >= 0; q = num->sibling[q], nc++) {
        const int64_t mc = y->rowptr[q + 1] - y->rowptr[q];
        below -= mc * mc;
        if (pass == 1) u[nc] = wk->stack[!l].data + below;
      }
      if (pass == 0) {
        most = MAX(most, nc);
      } else {
        double *c = wk->stack[l].data + top[l];
        if (pool_failed(wk->pool)) {
          status = OK;  /* already reported */
          goto done;
        }
        clear_lower(c, m);
        status = process_front(num, s, u, c, wk, 0);
        if (status != OK) goto done;
      }
      top[!l] = below;
      top[l] += m * m;
      peak[l] = MAX(peak[l], top[l]);
    }
    if (pass == 0) {
      u = alloc(most, sizeof(double *));
      if (u == NULL || reserve(&wk->stack[0], peak[0]) == NULL
          || reserve(&wk->stack[1], peak[1]) == NULL) goto done;
      top[0] = top[1] = 0;
    }
  }
  /* pass the update matrix of the root to its parent */
  const int64_t m = y->rowptr[root + 1] - y->rowptr[root];
  if (y->parent[root] >= 0 && m > 0) {
    double *c = alloc(m * m, sizeof(double));
    if (c == NULL) {
      status = NO_MEMORY;
      goto done;
    }
    for (int64_t j = 0; j < m; j++)
      memcpy(c + j * m + j, wk->stack[0].data + j * m + j,
             sizeof(double) * (size_t)(m - j));
    num->update[root] = c;
  }
  status = OK;
done:
  free(level);
  free(u);
  return status;
}

static int process_above(struct numeric *num, int64_t s, struct worker *wk)
{
  const struct symbolic *y = num->sym;
  const int64_t m = y->rowptr[s + 1] - y->rowptr[s];
  int64_t nc = 0;
  for (int32_t q = num->child[s]; q >= 0; q = num->sibling[q]) nc++;
  double **u = alloc(nc, sizeof(double *));
  /* calloc: pages of the unused upper triangle are never touched */
  double *c = calloc((size_t)(m > 0 ? m * m : 1), sizeof(double));
  int status = NO_MEMORY;
  nc = 0;
  if (u != NULL && c != NULL) {
    for (int32_t q = num->child[s]; q >= 0; q = num->sibling[q])
      u[nc++] = num->update[q];
    status = process_front(num, s, u, c, wk, 1);
  }
  for (int32_t q = num->child[s]; q >= 0; q = num->sibling[q]) {
    free(num->update[q]);
    num->update[q] = NULL;
  }
  free(u);
  if (status == OK && y->parent[s] >= 0) num->update[s] = c;
  else free(c);
  return status;
}

static void numeric_task(void *ctx, int64_t s, struct worker *wk)
{
  struct numeric *num = ctx;
  const struct symbolic *y = num->sym;
  if (!pool_failed(wk->pool)) {
    int status = worker_map(wk, y->n);
    if (status == OK)
      status = num->above[s] ? process_above(num, s, wk)
                             : process_subtree(num, s, wk);
    if (status != OK) pool_status(wk->pool, status);
  }
  /* the fronts above first: they release memory and are on the critical path */
  const int32_t p = y->parent[s];
  if (p >= 0 && __atomic_sub_fetch(&num->pending[p], 1, __ATOMIC_ACQ_REL) == 0)
    if (pool_push(wk->pool, numeric_task, ctx, p, 1e30 * y->work[p]) != 0)
      pool_status(wk->pool, NO_MEMORY);
}

/* the first task: start the subtrees and the fronts without children */
static void numeric_start(void *ctx, int64_t arg, struct worker *wk)
{
  struct numeric *num = ctx;
  const struct symbolic *y = num->sym;
  (void)arg;
  for (int64_t s = y->ns - 1; s >= 0; s--) {
    const int32_t p = y->parent[s];
    if (num->above[s] ? num->child[s] >= 0 : p >= 0 && !num->above[p])
      continue;
    if (pool_push(wk->pool, numeric_task, ctx, s, y->work[s]) != 0) {
      pool_status(wk->pool, NO_MEMORY);
      return;
    }
  }
}

/* Supernodes above the subtrees given to one thread.  'grain' subtrees per
   thread balance the load. */
static void mark_above(const struct symbolic *y, int64_t nthreads,
                       double grain, double least, int8_t *above)
{
  double total = 0.;
  for (int64_t s = 0; s < y->ns; s++)
    if (y->parent[s] < 0) total += y->work[s];
  const double limit = MAX(least, total / (grain * (double)nthreads));
  for (int64_t s = 0; s < y->ns; s++)
    above[s] = nthreads > 1 && y->work[s] > limit;
}

/* lists of children in decreasing order */
static void children(const struct symbolic *y, int32_t *child,
                     int32_t *sibling)
{
  for (int64_t s = 0; s < y->ns; s++) child[s] = -1;
  for (int64_t s = 0; s < y->ns; s++) {
    if (y->parent[s] < 0) continue;
    sibling[s] = child[y->parent[s]];
    child[y->parent[s]] = (int32_t)s;
  }
}

/* A = L L^T with 'panels' of size csolvers_info(sym, 2).  Returns OK,
   NO_MEMORY or NOT_POSDEF; 'bad' is then a column with a bad pivot. */
int64_t csolvers_factor(const struct symbolic *y, const int64_t *ptr,
                        const int32_t *idx, const double *val,
                        double *panels, int64_t nthreads, int64_t level,
                        int64_t *bad)
{
  const int64_t ns = y->ns;
  struct numeric num = {y, select_isa(level), ptr, idx, val, panels,
                        NULL, NULL, NULL, NULL, NULL, -1};
  int status = NO_MEMORY;
  num.update = calloc((size_t)(ns + 1), sizeof(double *));
  num.pending = calloc((size_t)(ns + 1), sizeof(int32_t));
  num.child = alloc(ns, sizeof(int32_t));
  num.sibling = alloc(ns, sizeof(int32_t));
  num.above = alloc(ns, 1);
  if (num.update && num.pending && num.child && num.sibling && num.above) {
    if (y->flops < 1e6) nthreads = 1;  /* less than starting the threads */
    mark_above(y, nthreads, 16., 1e6, num.above);
    children(y, num.child, num.sibling);
    for (int64_t s = 0; s < ns; s++)
      for (int32_t q = num.child[s]; q >= 0; q = num.sibling[q])
        num.pending[s]++;
    status = ns == 0 ? OK : pool_run(nthreads, numeric_start, &num);
    for (int64_t s = 0; s < ns; s++) free(num.update[s]);
  }
  free(num.update);
  free(num.pending);
  free(num.child);
  free(num.sibling);
  free(num.above);
  *bad = num.bad;
  return status;
}

/* ------------------------------------------------------------------------
   6. triangular solves

   Several right-hand sides are divided between the threads.  For a single
   one, the subtrees are tasks and the supernodes above them are processed
   one after another with parallel matrix-vector products.
   ------------------------------------------------------------------------ */

struct solve {
  const struct symbolic *sym;
  const struct isa *isa;
  const double *panels;
  double *x;           /* permuted right-hand side */
  double **update;     /* contributions of the subtrees to the rows above */
  int8_t *above;
  const double *in;
  double *out;
  int64_t nrhs, *next;  /* next column to be solved */
};

struct gemv_loop {
  const struct isa *isa;
  int64_t m, k, lda;
  const double *a, *x;
  double *y;
};

static void loop_gemv(void *ctx, int64_t t)
{
  const struct gemv_loop *g = ctx;
  const int64_t i = 512 * t;
  g->isa->gemv(MIN(512, g->m - i), g->k, g->a + i, g->lda, g->x, g->y + i);
}

static void loop_gemvt(void *ctx, int64_t t)
{
  const struct gemv_loop *g = ctx;
  const int64_t i = 8 * t;
  g->isa->gemvt(g->m, MIN(8, g->k - i), g->a + i * g->lda, g->lda, g->x,
                g->y + i);
}

#define TRI 64            /* block size of the dense triangular solves */
#define PAR_GEMV 60000    /* entries worth waking up the threads */

/* L y = x for the columns of s; z += the contributions to the rows below,
   with z indexed by the global row */
static void forward(const struct solve *v, int64_t s, double *z,
                    double *tmp, struct worker *wk, int par)
{
  const struct symbolic *y = v->sym;
  const int64_t k = y->start[s + 1] - y->start[s];
  const int64_t m = y->rowptr[s + 1] - y->rowptr[s], nf = k + m;
  const double *l = v->panels + y->panel[s];
  const int32_t *rows = y->rows + y->rowptr[s];
  double *x = v->x + y->start[s];
  for (int64_t i = 0; i < m; i++) tmp[k + i] = 0.;
  for (int64_t i = 0; i < k; i++) tmp[i] = x[i];
  for (int64_t b = 0; b < k; b += TRI) {
    const int64_t e = MIN(b + TRI, k);
    for (int64_t j = b; j < e; j++) {
      const double t = tmp[j] /= l[j * nf + j];
      for (int64_t i = j + 1; i < e; i++) tmp[i] -= l[j * nf + i] * t;
    }
    struct gemv_loop g = {v->isa, nf - e, e - b, nf, l + b * nf + e,
                          tmp + b, tmp + e};
    parfor(wk, par && g.m * g.k > PAR_GEMV, (g.m + 511) / 512, loop_gemv, &g);
  }
  for (int64_t i = 0; i < k; i++) x[i] = tmp[i];
  for (int64_t i = 0; i < m; i++) z[rows[i]] += tmp[k + i];
}

/* L^T y = x for the columns of s */
static void backward(const struct solve *v, int64_t s, double *tmp,
                     struct worker *wk, int par)
{
  const struct symbolic *y = v->sym;
  const int64_t k = y->start[s + 1] - y->start[s];
  const int64_t m = y->rowptr[s + 1] - y->rowptr[s], nf = k + m;
  const double *l = v->panels + y->panel[s];
  const int32_t *rows = y->rows + y->rowptr[s];
  double *x = v->x + y->start[s];
  for (int64_t i = 0; i < k; i++) tmp[i] = x[i];
  for (int64_t i = 0; i < m; i++) tmp[k + i] = v->x[rows[i]];
  for (int64_t b = (k - 1) / TRI * TRI; b >= 0; b -= TRI) {
    const int64_t e = MIN(b + TRI, k);
    struct gemv_loop g = {v->isa, nf - e, e - b, nf, l + b * nf + e,
                          tmp + e, tmp + b};
    parfor(wk, par && g.m * g.k > PAR_GEMV, (g.k + 7) / 8, loop_gemvt, &g);
    for (int64_t j = e - 1; j >= b; j--) {
      double t = tmp[j];
      for (int64_t i = j + 1; i < e; i++) t -= l[j * nf + i] * tmp[i];
      tmp[j] = t / l[j * nf + j];
    }
  }
  for (int64_t i = 0; i < k; i++) x[i] = tmp[i];
}

static int solve_space(struct worker *wk, int64_t n)
{
  if (wk->dense == NULL) wk->dense = calloc((size_t)(n + 1), sizeof(double));
  return wk->dense == NULL || reserve(&wk->a, n) == NULL ? NO_MEMORY : OK;
}

/* the contributions z[...] of the finished supernodes are added when the
   columns of s are reached */
static void add_dense(double *x, double *z, int64_t begin, int64_t end)
{
  for (int64_t i = begin; i < end; i++) {
    x[i] += z[i];
    z[i] = 0.;
  }
}

static void forward_task(void *ctx, int64_t root, struct worker *wk)
{
  struct solve *v = ctx;
  const struct symbolic *y = v->sym;
  if (pool_failed(wk->pool)) return;
  const int64_t m = y->rowptr[root + 1] - y->rowptr[root];
  const int32_t *rows = y->rows + y->rowptr[root];
  double *u = alloc(m, sizeof(double));
  if (u == NULL || solve_space(wk, y->n) != OK) {
    free(u);
    pool_status(wk->pool, NO_MEMORY);
    return;
  }
  double *z = wk->dense;
  for (int64_t s = root + 1 - y->size[root]; s <= root; s++) {
    add_dense(v->x, z, y->start[s], y->start[s + 1]);
    forward(v, s, z, wk->a.data, wk, 0);
  }
  /* rows outside of the subtree are rows of its root */
  for (int64_t i = 0; i < m; i++) {
    u[i] = z[rows[i]];
    z[rows[i]] = 0.;
  }
  v->update[root] = u;
}

static void backward_task(void *ctx, int64_t root, struct worker *wk)
{
  struct solve *v = ctx;
  if (solve_space(wk, v->sym->n) != OK) {
    pool_status(wk->pool, NO_MEMORY);
    return;
  }
  for (int64_t s = root; s > root - v->sym->size[root]; s--)
    backward(v, s, wk->a.data, wk, 0);
}

/* push a task for each subtree */
static void solve_subtrees(void *ctx, struct worker *wk, task_fn fn)
{
  struct solve *v = ctx;
  const struct symbolic *y = v->sym;
  for (int64_t s = 0; s < y->ns; s++) {
    if (v->above[s] || (y->parent[s] >= 0 && !v->above[y->parent[s]]))
      continue;
    if (pool_push(wk->pool, fn, ctx, s, y->work[s]) != 0) {
      pool_status(wk->pool, NO_MEMORY);
      return;
    }
  }
}

static void forward_start(void *ctx, int64_t arg, struct worker *wk)
{
  (void)arg;
  solve_subtrees(ctx, wk, forward_task);
}

/* the supernodes above the subtrees, then the subtrees backward */
static void backward_start(void *ctx, int64_t arg, struct worker *wk)
{
  struct solve *v = ctx;
  const struct symbolic *y = v->sym;
  (void)arg;
  if (solve_space(wk, y->n) != OK) {
    pool_status(wk->pool, NO_MEMORY);
    return;
  }
  double *z = wk->dense;
  for (int64_t s = 0; s < y->ns; s++) {
    if (v->above[s]) {
      add_dense(v->x, z, y->start[s], y->start[s + 1]);
      forward(v, s, z, wk->a.data, wk, 1);
    } else if (v->update[s] != NULL) {
      const int32_t *rows = y->rows + y->rowptr[s];
      for (int64_t i = 0; i < y->rowptr[s + 1] - y->rowptr[s]; i++)
        z[rows[i]] += v->update[s][i];
    }
  }
  for (int64_t s = y->ns - 1; s >= 0; s--)
    if (v->above[s]) backward(v, s, wk->a.data, wk, 1);
  solve_subtrees(ctx, wk, backward_task);
}

/* several right-hand sides: one after another by each thread */
static void columns_task(void *ctx, int64_t arg, struct worker *wk)
{
  struct solve v = *(struct solve *)ctx;
  const struct symbolic *y = v.sym;
  if (arg < 0) return;
  double *x = alloc(y->n, sizeof(double));
  if (x == NULL || solve_space(wk, y->n) != OK) {
    free(x);
    pool_status(wk->pool, NO_MEMORY);
    return;
  }
  v.x = x;
  for (;;) {
    const int64_t c = __atomic_fetch_add(v.next, 1, __ATOMIC_RELAXED);
    if (c >= v.nrhs) break;
    for (int64_t i = 0; i < y->n; i++) x[i] = v.in[c * y->n + y->perm[i]];
    for (int64_t s = 0; s < y->ns; s++) {
      add_dense(x, wk->dense, y->start[s], y->start[s + 1]);
      forward(&v, s, wk->dense, wk->a.data, wk, 0);
    }
    for (int64_t s = y->ns - 1; s >= 0; s--)
      backward(&v, s, wk->a.data, wk, 0);
    for (int64_t i = 0; i < y->n; i++) v.out[c * y->n + y->perm[i]] = x[i];
  }
  free(x);
}

static void columns_start(void *ctx, int64_t arg, struct worker *wk)
{
  (void)arg;
  for (int t = 0; t < wk->pool->nthreads; t++)
    if (pool_push(wk->pool, columns_task, ctx, t, 0.) != 0) {
      pool_status(wk->pool, NO_MEMORY);
      return;
    }
}

/* out = A^-1 in, both n x nrhs and column-major */
int64_t csolvers_solve(const struct symbolic *y, const double *panels,
                       const double *in, double *out, int64_t nrhs,
                       int64_t nthreads, int64_t level)
{
  const int64_t n = y->n;
  int64_t next = 0;
  struct solve v = {y, select_isa(level), panels, NULL, NULL, NULL, in, out,
                    nrhs, &next};
  int status = NO_MEMORY;
  if (n == 0 || nrhs == 0) return OK;
  if (y->nnz < 50000) nthreads = 1;
  if (nthreads == 1 || nrhs > 1)
    return pool_run(MIN(nthreads, nrhs), columns_start, &v);
  v.x = alloc(n, sizeof(double));
  v.update = calloc((size_t)y->ns, sizeof(double *));
  v.above = alloc(y->ns, 1);
  if (v.x && v.update && v.above) {
    mark_above(y, nthreads, 16., 0., v.above);
    for (int64_t i = 0; i < n; i++) v.x[i] = in[y->perm[i]];
    status = pool_run(nthreads, forward_start, &v);
    if (status == OK) status = pool_run(nthreads, backward_start, &v);
    for (int64_t i = 0; i < n; i++) out[y->perm[i]] = v.x[i];
    for (int64_t s = 0; s < y->ns; s++) free(v.update[s]);
  }
  free(v.x);
  free(v.update);
  free(v.above);
  return status;
}

/* ------------------------------------------------------------------------
   7. interface, see also csolvers_analyze, _symbolic_free, _factor, _solve
   ------------------------------------------------------------------------ */

/* number of 0: supernodes, 1: entries in the factor, 2: stored entries,
   3: floating point operations of the factorization */
double csolvers_info(const struct symbolic *y, int64_t what)
{
  if (what == 0) return (double)y->ns;
  if (what == 1) return (double)y->nnz;
  if (what == 2) return (double)y->panel[y->ns];
  return y->flops;
}

void csolvers_perm(const struct symbolic *y, int32_t *perm)
{
  memcpy(perm, y->perm, sizeof(int32_t) * (size_t)y->n);
}

/* Compare the triangles of a matrix with sorted indices.  Returns 0 if they
   are equal up to 'tol', 1 if only the patterns differ (the additional
   entries are at most 'tol'), 2 if the matrix is not symmetric. */
int64_t csolvers_symmetry(int64_t n, const int64_t *ptr, const int32_t *idx,
                          const double *val, double tol)
{
  int64_t result = 0;
  int64_t *next = alloc(n, sizeof(int64_t));
  if (next == NULL) return NO_MEMORY;
  for (int64_t j = 0; j < n; j++) next[j] = ptr[j];
  /* next[i]: first entry of the column i which is not yet matched; the
     entries (j, i), j < i, are matched by (i, j) in the order of j */
  for (int64_t j = 0; j < n && result < 2; j++) {
    int64_t p = next[j];
    for (; p < ptr[j + 1] && idx[p] < j; p++) {  /* left unmatched */
      result = MAX(result, fabs(val[p]) <= tol ? 1 : 2);
    }
    for (; p < ptr[j + 1]; p++) {
      const int64_t i = idx[p];
      if (i == j) continue;
      while (next[i] < ptr[i + 1] && idx[next[i]] < j) {
        result = MAX(result, fabs(val[next[i]]) <= tol ? 1 : 2);
        next[i]++;
      }
      if (next[i] < ptr[i + 1] && idx[next[i]] == j) {
        if (!(fabs(val[next[i]] - val[p]) <= tol)) result = 2;
        next[i]++;
      } else {
        result = MAX(result, fabs(val[p]) <= tol ? 1 : 2);
      }
    }
  }
  free(next);
  return result;
}
