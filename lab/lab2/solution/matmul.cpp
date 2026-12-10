// =====================================================================
//  Lab 2 - Memory optimizations
//  Exercise 2: The matrix product: the order of the loops  --  SOLUTION
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -fno-tree-vectorize matmul.cpp -o matmul && ./matmul
//  Read its instructions on Compiler Explorer (https://godbolt.org):
//  compiler x86-64 gcc 16.2, the same options. The server has g++ 16
//  too: the instructions are almost the same.
// =====================================================================

// =====================================================================
//  ANSWERS (orders of magnitude; the numbers depend on the machine)
//
//  (a) matmul_ijk: 3.1 cycles per iteration for n = 100, 5.6 for
//      n = 1000 (Intel Xeon Gold 6126, 3.5 GHz). In its innermost loop,
//      a[i * n + k] follows the memory (a row of A); b[k * n + j] jumps
//      by n doubles (a column of B): a new cache line at every
//      iteration and, for n = 1000, a new page too.
//      n = 100: the three matrices (234 KB) are in the L2 cache, and
//      the 100 lines of a column stay in the L1 cache. Only the chain
//      of the sum counts: 4 cycles on this server (3 on the Zen 2 core
//      of the lecture), less here because the dot products are short:
//      the core starts each one before the end of the previous one
//      (chapter 2).
//      n = 1000: a column touches 1000 lines, 62.5 KB, more than the L1
//      cache: one miss per iteration, served by the L2 cache. These
//      loads do not depend on each other, so their misses overlap, and
//      the loss stays moderate. The 1000 pages of a column are still
//      covered by the TLB.
//
//  (c) Cycles per iteration for n = 1000, from the fastest:
//        i,k,j  2.1     k,i,j  2.2     j,i,k  5.3     i,j,k  5.6
//        j,k,i  25.7    k,j,i  26.2
//      Innermost loop on j (i,k,j and k,i,j): B and C are walked by
//      rows, the element of A is always the same. Every access follows
//      the memory, and no value travels from one iteration to the next.
//      Innermost loop on k (i,j,k and j,i,k): A by rows, B by columns,
//      the element of C is a sum kept in a register. One walk jumps,
//      and the chain of the sum is there: 4 cycles on this server (3
//      on the Zen 2 core of the lecture).
//      Innermost loop on i (j,k,i and k,j,i): A and C by columns, the
//      element of B is always the same. Two walks jump by 8000 bytes,
//      more than a page: two new lines and two new pages at every
//      iteration. The second level of the TLB of this processor holds
//      1536 pages (2048 on the Zen 2 core of the lecture): one pass of
//      the innermost loop goes through 2000 pages, and each iteration
//      waits for a page walk.
//
//  (d) The loop of matmul_ikj (gcc 16.2) has three loads and one store
//      per iteration:
//        movsd xmm0, [rcx]        ; a[i * n + k], at EACH iteration
//        mulsd xmm0, [rsi+rax]    ; times b[k * n + j]
//        addsd xmm0, [rdx+rax]    ; plus c[i * n + j]
//        movsd [rdx+rax], xmm0    ; store c[i * n + j]
//      The element of A is loaded again each time because the store
//      into c could have changed it: nothing says that c and a are not
//      the same memory (aliasing, chapter 2). A core performs two loads
//      per cycle: three loads cost at least 1.5 cycles per iteration.
//      matmul_ikj_local keeps the element in a register: two loads and
//      one store are left. Measured: 2.11 -> 1.83 for n = 1000, and
//      2.18 -> 1.92 for n = 100.
//
//  (e) The order j, k, i (k, j, i is almost as fast: it is the mirror
//      image of k, i, j). In Fortran the elements of a column follow
//      each other in memory: with the innermost loop on i, C(i,j) and
//      A(i,k) are walked along a column, and B(k,j) does not change.
//      The order j, k, i is the mirror image of our order i, k, j.
// =====================================================================

#include <algorithm> // std::min, std::max
#include <chrono>    // timing
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <vector>    // std::vector

const int NMEASUREMENTS = 1; // one measurement only: this program is long

// ---------------------------------------------------------------------
//  Timing helper (provided): returns the current time in seconds.
// ---------------------------------------------------------------------
double now()
{
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------
//  Name of the processor (provided).
// ---------------------------------------------------------------------
void print_processor()
{
  unsigned int r[13] = {0};
  for (unsigned int k = 0; k < 3; k++)
    __get_cpuid(0x80000002 + k, &r[4 * k], &r[4 * k + 1], &r[4 * k + 2],
                &r[4 * k + 3]);
  printf("processor: %s\n", (const char *) r);
}

// ---------------------------------------------------------------------
//  Frequency of the core, in GHz (provided): a chain of COUNT
//  multiplications of integers, 3 cycles each (Lab 1).
// ---------------------------------------------------------------------
double frequency()
{
  const long COUNT = 50000000;
  double best = 1e30;
  for (int t = 0; t < 3; t++) {
    long x = 1, three = 3, count = COUNT;
    double t0 = now();
    __asm__ volatile("1: imul %[three], %[x]\n dec %[count]\n jnz 1b"
                     : [x] "+r"(x), [count] "+r"(count)
                     : [three] "r"(three) : "cc");
    double elapsed = now() - t0;
    best = std::min(best, elapsed);
  }
  return 3.0 * COUNT / best / 1e9;
}

// ---------------------------------------------------------------------
//  Measurement (provided): executes work() nreps times in a row,
//  NMEASUREMENTS times, keeps the smallest duration, and returns it in
//  cycles per element (here an element is one iteration of the
//  innermost loop).
// ---------------------------------------------------------------------
template <class Work>
double cycles_per_element(Work work, long nreps, long elements, double ghz)
{
  double best = 1e30;
  for (int t = 0; t < NMEASUREMENTS; t++) {
    double t0 = now();
    for (long r = 0; r < nreps; r++)
      work();
    double elapsed = now() - t0;
    best = std::min(best, elapsed);
  }
  return best * ghz * 1e9 / ((double) nreps * elements);
}

// ---------------------------------------------------------------------
//  C = A x B for n x n matrices stored row after row (provided): the
//  three loops in the order i, j, k, as in the lecture.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_ijk(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int k = 0; k < n; k++)
        s = s + a[i * n + k] * b[k * n + j];
      c[i * n + j] = s;
    }
}

// ---------------------------------------------------------------------
//  Question (b): the same product with the loops in the five other
//  orders. In matmul_jik the sum of an element is still a local variable;
//  in the four others C is set to zero first (provided), and the
//  innermost loop adds one product to one element of C.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_jik(const double *a, const double *b, double *c, int n)
{
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      double s = 0.0;
      for (int k = 0; k < n; k++)
        s = s + a[i * n + k] * b[k * n + j];
      c[i * n + j] = s;
    }
}

__attribute__((noinline, noipa))
void matmul_ikj(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++)
      for (int j = 0; j < n; j++)
        c[i * n + j] = c[i * n + j] + a[i * n + k] * b[k * n + j];
}

__attribute__((noinline, noipa))
void matmul_kij(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int k = 0; k < n; k++)
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        c[i * n + j] = c[i * n + j] + a[i * n + k] * b[k * n + j];
}

__attribute__((noinline, noipa))
void matmul_jki(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int j = 0; j < n; j++)
    for (int k = 0; k < n; k++)
      for (int i = 0; i < n; i++)
        c[i * n + j] = c[i * n + j] + a[i * n + k] * b[k * n + j];
}

__attribute__((noinline, noipa))
void matmul_kji(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int k = 0; k < n; k++)
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++)
        c[i * n + j] = c[i * n + j] + a[i * n + k] * b[k * n + j];
}

// ---------------------------------------------------------------------
//  Question (d): matmul_ikj again, with the element of A that the
//  innermost loop uses read once, into a local variable.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_ikj_local(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++) {
      double aik = a[i * n + k]; // read once
      for (int j = 0; j < n; j++)
        c[i * n + j] = c[i * n + j] + aik * b[k * n + j];
    }
}

// ---------------------------------------------------------------------
//  Helper (provided): runs one version on a small product, and compares
//  its result with the result of matmul_ijk.
// ---------------------------------------------------------------------
typedef void (*Matmul)(const double *, const double *, double *, int);

void check(const char *name, Matmul f)
{
  const int n = 52;
  std::vector<double> a(n * n), b(n * n), c(n * n, 0.0), ref(n * n);
  for (int i = 0; i < n * n; i++) {
    a[i] = 1.0 + (i % 7) * 0.25;
    b[i] = 2.0 - (i % 5) * 0.125;
  }
  matmul_ijk(a.data(), b.data(), ref.data(), n);
  f(a.data(), b.data(), c.data(), n);
  bool same = true, zero = true;
  for (int i = 0; i < n * n; i++) {
    if (c[i] != ref[i]) same = false;
    if (c[i] != 0.0) zero = false;
  }
  if (zero)
    printf("  [%s] C is zero: function not written yet?\n", name);
  else
    printf("  [%s] %s\n", name, same ? "OK" : "WRONG");
}

int main()
{
  const int SMALL = 100;  // three matrices of 78 KB
  const int LARGE = 1000; // three matrices of 7.6 MB

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const char *names[7] = {"matmul_ijk", "matmul_jik", "matmul_ikj",
                          "matmul_kij", "matmul_jki", "matmul_kji",
                          "matmul_ikj_local"};
  Matmul versions[7] = {matmul_ijk, matmul_jik, matmul_ikj, matmul_kij,
                        matmul_jki, matmul_kji, matmul_ikj_local};
  for (int v = 1; v < 7; v++)
    check(names[v], versions[v]);

  // (provided) the matrices: numbers between 1 and 2, without a pattern
  std::vector<double> va(LARGE * LARGE), vb(LARGE * LARGE);
  std::vector<double> vc(LARGE * LARGE, 0.0);
  double *a = va.data(), *b = vb.data(), *c = vc.data();
  unsigned int seed = 2026;
  for (int i = 0; i < LARGE * LARGE; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = 1.0 + (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = 1.0 + (seed >> 8) / 16777216.0;
  }

  // (provided) each version on a small and on a large product; a small
  // product is repeated 300 times, a large one is executed once
  printf("cycles per iteration        n = %d   n = %d\n", SMALL, LARGE);
  for (int v = 0; v < 7; v++) {
    Matmul f = versions[v];
    long small = (long) SMALL * SMALL * SMALL;
    long large = (long) LARGE * LARGE * LARGE;
    double c1 = cycles_per_element([&] { f(a, b, c, SMALL); }, 300, small,
                                   ghz);
    double c2 = cycles_per_element([&] { f(a, b, c, LARGE); }, 1, large,
                                   ghz);
    printf("  %-18s      %7.2f    %7.2f\n", names[v], c1, c2);
  }
  return 0;
}
