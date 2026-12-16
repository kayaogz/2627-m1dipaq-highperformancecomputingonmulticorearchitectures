// =====================================================================
//  Lab 3 - SIMD programming with AVX2
//  Exercise 3: The kernel of the matrix product  --  SKELETON
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -mavx2 -mfma -fno-tree-vectorize kernel.cpp -o kernel
//    ./kernel
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (a) The peak rate of a core of the lab servers with vectors, in
//      flops per cycle.
//
//  (d) The flops per cycle of the versions, how much faster each one
//      is than the previous one, and the percentage of the peak rate
//      that the versions of (b) and (c) reach.
//
//  (e) Optional: the percentage of the peak rate that the kernel of
//      4 x 12 reaches.
//
// =====================================================================

#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <cstdlib>     // std::aligned_alloc, std::free
#include <immintrin.h> // the vector types and the intrinsics

const int NMEASUREMENTS = 3; // measurements; the smallest time is kept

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
//  Measurement (provided): executes work(), a product of two n x n
//  matrices, nreps times in a row, NMEASUREMENTS times, keeps the
//  smallest duration, and returns the flops per cycle: a product is n^3
//  multiplications and n^3 additions.
// ---------------------------------------------------------------------
template <class Work>
double flops_per_cycle(Work work, long nreps, long n, double ghz)
{
  double best = 1e30;
  for (int t = 0; t < NMEASUREMENTS; t++) {
    double t0 = now();
    for (long r = 0; r < nreps; r++)
      work();
    double elapsed = now() - t0;
    best = std::min(best, elapsed);
  }
  return 2.0 * n * n * n * nreps / (best * ghz * 1e9);
}

// ---------------------------------------------------------------------
//  C = A x B by tiles of t x t elements, one element at a time
//  (provided): the product of Lab 2, for n a multiple of t.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_tiled(const double *a, const double *b, double *c, int n, int t)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int ii = 0; ii < n; ii += t)
    for (int kk = 0; kk < n; kk += t)
      for (int jj = 0; jj < n; jj += t)
        for (int i = ii; i < ii + t; i++)
          for (int k = kk; k < kk + t; k++) {
            double aik = a[i * n + k];
            for (int j = jj; j < jj + t; j++)
              c[i * n + j] = c[i * n + j] + aik * b[k * n + j];
          }
}

// ---------------------------------------------------------------------
//  Question (b): the same product, with vectors in its innermost loop:
//  four elements of a row of C at a time (t is a multiple of 4).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_vector(const double *a, const double *b, double *c, int n,
                   int t)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (b)
}

// ---------------------------------------------------------------------
//  Question (c): the same product with a kernel of 4 x 4: each block of
//  4 rows and 4 columns of C stays in four registers while the products
//  of a tile are added to it (t is a multiple of 4). For each block:
//  load its four rows, go through the k of the tile, store the rows.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_kernel4(const double *a, const double *b, double *c, int n,
                    int t)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (c)
}

// ---------------------------------------------------------------------
//  Question (e), optional: a kernel of 4 x 12: each block of 4 rows and
//  12 columns of C stays in twelve registers (t is a multiple of 12).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_kernel12(const double *a, const double *b, double *c, int n,
                     int t)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  // TODO (e), optional
}

// ---------------------------------------------------------------------
//  Helper (provided): an array of count doubles that starts at a
//  multiple of 64 bytes, the size of a cache line (release it with
//  std::free). A row of our matrices is a whole number of cache lines:
//  no vector of four doubles lies across two cache lines.
// ---------------------------------------------------------------------
double *aligned_doubles(long count)
{
  return (double *) std::aligned_alloc(64, count * sizeof(double));
}

// ---------------------------------------------------------------------
//  Helper (provided): does this version compute the same matrix as
//  matmul_tiled, to the last bit, on a small product? (With -mfma the
//  compiler computes matmul_tiled with the FMA instruction too.)
// ---------------------------------------------------------------------
typedef void (*Product)(const double *, const double *, double *, int, int);

bool check(Product product, const char *name)
{
  const int n = 240, t = 120;
  double *a = aligned_doubles(n * n), *b = aligned_doubles(n * n);
  double *c = aligned_doubles(n * n), *ref = aligned_doubles(n * n);
  for (int i = 0; i < n * n; i++) {
    a[i] = 1.0 + (i % 7) * 0.25;
    b[i] = 2.0 - (i % 5) * 0.125;
    c[i] = 0.0;
  }
  matmul_tiled(a, b, ref, n, t);
  product(a, b, c, n, t);
  bool same = true, zero = true;
  for (int i = 0; i < n * n; i++) {
    if (c[i] != ref[i]) same = false;
    if (c[i] != 0.0) zero = false;
  }
  if (zero)
    printf("[%s] C is zero: function not written yet?\n", name);
  else
    printf("[%s] %s\n", name, same ? "OK" : "WRONG");
  std::free(a);
  std::free(b);
  std::free(c);
  std::free(ref);
  return same;
}

int main()
{
  const int T = 120;       // the tiles: three of them fit in the L2 cache
  const int N = 1920;      // three matrices of 28 MB, 16 x 16 tiles
  const int NREPS = 200;   // repetitions of the product of one tile

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const char *names[4] = {"one element at a time",
                          "vectors, innermost loop", "kernel of 4 x 4",
                          "kernel of 4 x 12"};
  Product products[4] = {matmul_tiled, matmul_vector, matmul_kernel4,
                         matmul_kernel12};
  bool written[4];
  for (int v = 0; v < 4; v++)
    written[v] = check(products[v], names[v]);

  // (provided) the matrices, each one aligned on the cache lines:
  // numbers between 1 and 2, without a pattern
  double *a = aligned_doubles(N * N), *b = aligned_doubles(N * N);
  double *c = aligned_doubles(N * N);
  unsigned int seed = 2026;
  for (int i = 0; i < N * N; i++) {
    c[i] = 0.0;
    seed = seed * 1664525u + 1013904223u;
    a[i] = 1.0 + (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = 1.0 + (seed >> 8) / 16777216.0;
  }

  // (provided) each version on one tile (n = 120), then on the large
  // product (n = 1920, tiles of 120): this takes about twenty seconds
  printf("flops per cycle              one tile   n = %d\n", N);
  for (int v = 0; v < 4; v++) {
    if (!written[v]) {
      printf("  %-26s (not written yet)\n", names[v]);
      continue;
    }
    Product product = products[v];
    double one = flops_per_cycle([&] { product(a, b, c, T, T); }, NREPS, T,
                                 ghz);
    double all = flops_per_cycle([&] { product(a, b, c, N, T); }, 1, N,
                                 ghz);
    printf("  %-26s %6.1f   %6.1f\n", names[v], one, all);
  }
  std::free(a);
  std::free(b);
  std::free(c);
  return 0;
}
