// =====================================================================
//  Lab 4 - Multithreading with OpenMP
//  Exercise 5: The matrix product on all the cores  --  SKELETON
//
//  Fill in the two functions marked  TODO.
//
//  Compile it, then run it with P, the largest number of threads of
//  the measurements (cf. the assignment):
//   g++ -O2 -mavx2 -mfma -fno-tree-vectorize -fopenmp matmul.cpp -o matmul
//   ./matmul P
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (a) Which of the three loops on the tiles can be shared among the
//      threads, which cannot, and why.
//
//  (b) The flops per cycle with one thread and with P threads, the
//      speedup, and the percentage of the peak rate of P cores.
//
//  (c) The largest number of threads that can work at the same time
//      in matmul_threads: as a function of n and t, then its value.
//
//  (d) The order of the loops in matmul_collapse, why this change is
//      needed and allowed, and the largest number of threads now.
//
// =====================================================================

#include <algorithm>   // std::min
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <cstdlib>     // std::aligned_alloc, std::free, atoi
#include <immintrin.h> // the vector types and the intrinsics
#include <omp.h>       // the functions of OpenMP

const int NMEASUREMENTS = 3; // measurements; the smallest time is kept
const double PEAK = 16.0;    // flops per cycle of one core (Lab 3)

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
    double t0 = omp_get_wtime();
    __asm__ volatile("1: imul %[three], %[x]\n dec %[count]\n jnz 1b"
                     : [x] "+r"(x), [count] "+r"(count)
                     : [three] "r"(three) : "cc");
    double elapsed = omp_get_wtime() - t0;
    best = std::min(best, elapsed);
  }
  return 3.0 * COUNT / best / 1e9;
}

// ---------------------------------------------------------------------
//  Measurement (provided): executes work(), a product of two n x n
//  matrices, NMEASUREMENTS times, keeps the smallest duration, and
//  returns the flops per cycle: a product is n^3 multiplications and
//  n^3 additions. The clock is the one of OpenMP: the time that passes
//  for us, whatever the number of threads.
// ---------------------------------------------------------------------
template <class Work>
double flops_per_cycle(Work work, long n, double ghz)
{
  double best = 1e30;
  for (int t = 0; t < NMEASUREMENTS; t++) {
    double t0 = omp_get_wtime();
    work();
    double elapsed = omp_get_wtime() - t0;
    best = std::min(best, elapsed);
  }
  return 2.0 * n * n * n / (best * ghz * 1e9);
}

// ---------------------------------------------------------------------
//  One tile of C receives the product of one tile of A and one tile of
//  B (provided), with the kernel of 4 x 4 of Lab 3: the tile of C
//  starts at row ii and column jj, the tile of A at row ii and column
//  kk, the tile of B at row kk and column jj (t is a multiple of 4).
// ---------------------------------------------------------------------
void tile_product(const double *a, const double *b, double *c, int n,
                  int t, int ii, int kk, int jj)
{
  for (int i = ii; i < ii + t; i += 4)     // 4 rows of the tile
    for (int j = jj; j < jj + t; j += 4) { // a block of 4 x 4
      // its four rows, in four registers
      __m256d c0 = _mm256_loadu_pd(c + i * n + j);
      __m256d c1 = _mm256_loadu_pd(c + (i + 1) * n + j);
      __m256d c2 = _mm256_loadu_pd(c + (i + 2) * n + j);
      __m256d c3 = _mm256_loadu_pd(c + (i + 3) * n + j);
      for (int k = kk; k < kk + t; k++) {
        // four elements of row k of B: one vector
        __m256d bk = _mm256_loadu_pd(b + k * n + j);
        // four elements of column k of A, each one four times
        __m256d a0 = _mm256_set1_pd(a[i * n + k]);
        __m256d a1 = _mm256_set1_pd(a[(i + 1) * n + k]);
        __m256d a2 = _mm256_set1_pd(a[(i + 2) * n + k]);
        __m256d a3 = _mm256_set1_pd(a[(i + 3) * n + k]);
        // one FMA per row of the block
        c0 = _mm256_fmadd_pd(a0, bk, c0);
        c1 = _mm256_fmadd_pd(a1, bk, c1);
        c2 = _mm256_fmadd_pd(a2, bk, c2);
        c3 = _mm256_fmadd_pd(a3, bk, c3);
      }
      // the four rows go back to the matrix
      _mm256_storeu_pd(c + i * n + j, c0);
      _mm256_storeu_pd(c + (i + 1) * n + j, c1);
      _mm256_storeu_pd(c + (i + 2) * n + j, c2);
      _mm256_storeu_pd(c + (i + 3) * n + j, c3);
    }
}

// ---------------------------------------------------------------------
//  C = A x B by tiles of t x t elements, on one thread (provided): the
//  product of Lab 3, for n a multiple of t. Three loops on the tiles.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_tiles(const double *a, const double *b, double *c, int n,
                  int t)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int ii = 0; ii < n; ii += t)     // the tiles of rows of C
    for (int kk = 0; kk < n; kk += t)   // the tiles of A and B to multiply
      for (int jj = 0; jj < n; jj += t) // the tiles of columns of C
        tile_product(a, b, c, n, t, ii, kk, jj);
}

// ---------------------------------------------------------------------
//  Question (b): the same product on P threads.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_threads(const double *a, const double *b, double *c, int n,
                    int t, int P)
{
  // TODO (b)
}

// ---------------------------------------------------------------------
//  Question (d): the same product on P threads, with two loops
//  on the tiles shared among the threads.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void matmul_collapse(const double *a, const double *b, double *c, int n,
                     int t, int P)
{
  // TODO (d)
}

typedef void (*Product)(const double *, const double *, double *, int,
                        int, int);

// ---------------------------------------------------------------------
//  Helper (provided): an array of count doubles that starts at a
//  multiple of 64 bytes, the size of a cache line (release it with
//  std::free), as in Lab 3: no vector of four doubles of our matrices
//  lies across two cache lines.
// ---------------------------------------------------------------------
double *aligned_doubles(long count)
{
  return (double *) std::aligned_alloc(64, count * sizeof(double));
}

// ---------------------------------------------------------------------
//  Helper (provided): does a product on 3 threads compute the same
//  matrix as matmul_tiles, to the last bit, on a small product?
// ---------------------------------------------------------------------
bool check(const char *name, Product product)
{
  const int n = 480, t = 120;
  double *a = aligned_doubles(n * n), *b = aligned_doubles(n * n);
  double *c = aligned_doubles(n * n), *ref = aligned_doubles(n * n);
  for (int i = 0; i < n * n; i++) {
    a[i] = 1.0 + (i % 7) * 0.25;
    b[i] = 2.0 - (i % 5) * 0.125;
    c[i] = 0.0;
  }
  matmul_tiles(a, b, ref, n, t);
  product(a, b, c, n, t, 3);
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

int main(int argc, char **argv)
{
  const int T = 120;  // the tiles: three of them fit in the L2 cache
  const int N = 1920; // three matrices of 28 MB, 16 x 16 tiles

  // (provided) the program measures with 1, 2, ..., PMAX threads
  if (argc != 2 || atoi(argv[1]) < 1) {
    printf("usage: %s P   (P: the largest number of threads)\n", argv[0]);
    return 1;
  }
  const int PMAX = atoi(argv[1]);

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const char *names[2] = {"matmul_threads", "matmul_collapse"};
  Product products[2] = {matmul_threads, matmul_collapse};
  bool right[2];
  for (int v = 0; v < 2; v++)
    right[v] = check(names[v], products[v]);

  // (provided) the matrices: numbers between 1 and 2, without a pattern
  double *a = aligned_doubles(N * N), *b = aligned_doubles(N * N);
  double *c = aligned_doubles(N * N);
  unsigned int seed = 2026;
  for (int i = 0; i < N * N; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = 1.0 + (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = 1.0 + (seed >> 8) / 16777216.0;
    c[i] = 0.0;
  }

  // (provided) the product of n = 1920 on one thread, then each of the
  // two functions on 1, 2, ..., PMAX threads: about a second per line
  double f1 = flops_per_cycle([&] { matmul_tiles(a, b, c, N, T); }, N,
                              ghz);
  printf("flops per cycle, n = %d, tiles of %d:\n", N, T);
  printf("  %-16s one thread    %5.1f"
         "                  %3.0f%% of the peak of 1 core\n",
         "matmul_tiles", f1, 100.0 * f1 / PEAK);
  for (int v = 0; v < 2; v++)
    for (int P = 1; P <= PMAX; P++) {
      if (!right[v]) {
        printf("  %-16s %2d thread(s)  (not measured)\n", names[v], P);
        continue;
      }
      Product product = products[v];
      double f = flops_per_cycle([&] { product(a, b, c, N, T, P); }, N,
                                 ghz);
      printf("  %-16s %2d thread(s)  %5.1f   speedup %.2f"
             "   %3.0f%% of the peak of %d core(s)\n",
             names[v], P, f, f / f1, 100.0 * f / (PEAK * P), P);
    }
  std::free(a);
  std::free(b);
  std::free(c);
  return 0;
}
