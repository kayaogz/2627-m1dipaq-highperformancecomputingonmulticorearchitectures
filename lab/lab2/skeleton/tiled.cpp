// =====================================================================
//  Lab 2 - Memory optimizations
//  Exercise 3: The matrix product by tiles  --  SKELETON
//
//  Fill in the parts marked  TODO  in the order of the questions.
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -fno-tree-vectorize tiled.cpp -o tiled && ./tiled
//  and, for question (f), with the FMA instruction:
//    g++ -O2 -fno-tree-vectorize -mfma tiled.cpp -o tiled && ./tiled
//  Read its instructions on Compiler Explorer (https://godbolt.org):
//  compiler x86-64 gcc 16.2, the same options. The server has g++ 16
//  too: the instructions are almost the same.
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (a) Why the product by tiles gives exactly the same matrix C: the
//      element of row i and column j is c_ij = sum of a_ik x b_kj.
//
//  (b) Largest size of a tile for three tiles in the L1 data cache,
//      and in the L2 cache.
//
//  (d) The eight measurements. In which cache do three tiles of each
//      size fit (question (b))? Which sizes are the fastest? Why are
//      the smallest ones slower?
//
//  (e) Without tiles: bytes of B per iteration that come from beyond
//      the caches, and the cycles that this takes with the flow of
//      bytes of exercise 1(e). With tiles of size t: bytes of the
//      three matrices per iteration, at most. Why the gain?
//
//  (f) With -mfma: what changes in the innermost loop of matmul_tiled,
//      and in the measurements? Why is the gain so small?
//
//  (g) Flops per cycle of the best version, without and with -mfma;
//      part of the scalar peak rate of a core of your machine;
//      GFLOPS.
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
//  C = A x B with the loops in the order i, k, j and the element of A in
//  a local variable (provided): matmul_ikj_local of exercise 2.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_ikj(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++) {
      double aik = a[i * n + k];
      for (int j = 0; j < n; j++)
        c[i * n + j] = c[i * n + j] + aik * b[k * n + j];
    }
}

// ---------------------------------------------------------------------
//  Question (c): the same product by tiles of t x t elements, for any n
//  and any t: when n is not a multiple of t, the last tile of each row
//  and of each column of tiles is smaller.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_tiled(const double *a, const double *b, double *c, int n, int t)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (c)
}

// ---------------------------------------------------------------------
//  Helper (provided): compares matmul_tiled with matmul_ikj on a small
//  product of size n, with tiles of size t.
// ---------------------------------------------------------------------
void check(int n, int t)
{
  std::vector<double> a(n * n), b(n * n), c(n * n, 0.0), ref(n * n);
  for (int i = 0; i < n * n; i++) {
    a[i] = 1.0 + (i % 7) * 0.25;
    b[i] = 2.0 - (i % 5) * 0.125;
  }
  matmul_ikj(a.data(), b.data(), ref.data(), n);
  matmul_tiled(a.data(), b.data(), c.data(), n, t);
  bool same = true, zero = true;
  for (int i = 0; i < n * n; i++) {
    if (c[i] != ref[i]) same = false;
    if (c[i] != 0.0) zero = false;
  }
  if (zero)
    printf("[n = %d, t = %d] C is zero: function not written yet?\n", n, t);
  else
    printf("[n = %d, t = %d] %s\n", n, t, same ? "OK" : "WRONG");
}

int main()
{
  const int N = 2000; // three matrices of 31 MB

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  check(96, 16);  // n is a multiple of t
  check(100, 16); // n is not a multiple of t
  check(50, 64);  // t is larger than n

  // (provided) the matrices: numbers between 1 and 2, without a pattern
  std::vector<double> va(N * N), vb(N * N), vc(N * N, 0.0);
  double *a = va.data(), *b = vb.data(), *c = vc.data();
  unsigned int seed = 2026;
  for (int i = 0; i < N * N; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = 1.0 + (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = 1.0 + (seed >> 8) / 16777216.0;
  }

  // (provided) the product without tiles, then with tiles of several
  // sizes: this takes about forty seconds
  long iterations = (long) N * N * N;
  printf("cycles per iteration, n = %d:\n", N);
  double c0 = cycles_per_element([&] { matmul_ikj(a, b, c, N); }, 1,
                                 iterations, ghz);
  printf("  without tiles      %6.2f\n", c0);
  for (int t : {4, 8, 16, 32, 64, 128, 512}) {
    double ct = cycles_per_element([&] { matmul_tiled(a, b, c, N, t); }, 1,
                                   iterations, ghz);
    printf("  tiles of %4d      %6.2f\n", t, ct);
  }
  return 0;
}
