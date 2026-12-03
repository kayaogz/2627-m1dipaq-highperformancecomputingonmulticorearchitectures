// =====================================================================
//  Lab 2 - Memory optimizations
//  Exercise 2: The matrix product: the order of the loops  --  SKELETON
//
//  Fill in the parts marked  TODO  in the order of the questions.
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -fno-tree-vectorize matmul.cpp -o matmul && ./matmul
//  Read its instructions on Compiler Explorer (https://godbolt.org):
//  compiler x86-64 gcc 16.2, the same options. The server has g++ 16
//  too: the instructions are almost the same.
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (a) Cycles per iteration of matmul_ijk for n = 100 and n = 1000.
//      Which loads follow the memory, which ones jump? Why the
//      difference between the two sizes?
//
//  (c) The six measurements for n = 1000, and the ranking. How does
//      each innermost loop walk through A, B and C? Why this ranking?
//
//  (d) Loads and stores of one iteration of matmul_ikj. Is the element
//      of A loaded at each iteration, and why? The measurements with
//      the local variable.
//
//  (e) The fastest order of the loops in Fortran, and why.
//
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
  // TODO (b)
}

__attribute__((noinline, noipa))
void matmul_ikj(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (b): write the innermost statement with the three array
  // elements, without a local variable: question (d) comes back to it
}

__attribute__((noinline, noipa))
void matmul_kij(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (b): write the innermost statement with the three array
  // elements, without a local variable: question (d) comes back to it
}

__attribute__((noinline, noipa))
void matmul_jki(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (b): write the innermost statement with the three array
  // elements, without a local variable: question (d) comes back to it
}

__attribute__((noinline, noipa))
void matmul_kji(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (b): write the innermost statement with the three array
  // elements, without a local variable: question (d) comes back to it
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
  // TODO (d)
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
