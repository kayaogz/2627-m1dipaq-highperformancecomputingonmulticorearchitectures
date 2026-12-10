// =====================================================================
//  Lab 2 - Memory optimizations
//  Exercise 3: The matrix product by tiles  --  SOLUTION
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
//  ANSWERS (orders of magnitude; the numbers depend on the machine)
//
//  (a) Take i and j, and the tiles that hold them: I = i / t and
//      J = j / t (integer divisions). The element (i, j) of C is an
//      element of the tile C_IJ. In the matrix product A_IK x B_KJ, it
//      is the row of A_IK that holds row i of A times the column of
//      B_KJ that holds column j of B:
//        sum of a_ik x b_kj, for k = Kt to Kt + t - 1.
//      The sum over K adds these blocks of t terms. The blocks of k,
//      Kt to Kt + t - 1 for K = 0 to n/t - 1, cover the values 0 to
//      n - 1, each one exactly once: the element (i, j) of C_IJ is
//        sum of a_ik x b_kj, for k = 0 to n - 1,
//      which is c_ij. With smaller last tiles (n not a multiple of t),
//      the blocks still cover 0 to n - 1 once: the same proof.
//      The program even finds the same numbers, to the last bit:
//      matmul_tiled adds the products of c_ij in the order of k (tile
//      K after tile K - 1, and k increasing inside a tile), the order
//      of matmul_ikj. In another order, the additions could round
//      differently (chapter 2).
//
//  (b) Three tiles of t x t doubles take 24 t^2 bytes. L1 data cache
//      of 32 KB: t <= 36. L2 cache of 1 MB (1 048 576 bytes):
//      t <= 209. (Zen 2 core of the lecture, L2 of 512 KB: t <= 147.)
//
//  (d) Cycles per iteration, n = 2000, medians of three runs:
//        without tiles  2.47
//        t = 4    2.60       t = 8    2.02
//        t = 16   1.81       t = 32   1.84      (L1 cache)
//        t = 64   1.92       t = 128  1.91      (L2 cache)
//        t = 512  1.96                          (L3 cache)
//      Three tiles of 4 to 32 fit in the L1 cache, of 64 and 128 in
//      the L2 cache, of 512 only in the L3 cache.
//      The fastest: tiles of 16 and 32, whose three tiles fit in the
//      L1 cache; the larger ones are a little slower (over the runs:
//      1.81 to 1.86, against 1.87 to 1.98).
//      Tiles of 4 and 8 are slower: the innermost loop stops after 4
//      or 8 iterations, and the loops around it take a larger part of
//      the time. With tiles of 4 the product is even slower than
//      without tiles.
//
//  (e) Without tiles: for each row of C, the two inner loops traverse
//      the whole of B, 31 MB, more than any cache: 8 bytes of B per
//      iteration come from the memory (the row of C, 16 KB, stays in
//      the L1 cache, and A gives one number for 2000 iterations).
//      At the 12.4 GB per second of exercise 1(e), 8 bytes take
//      0.65 ns: about 2 cycles at 3.38 GHz. Without tiles the loop
//      is memory-bound (2.47).
//      With tiles: t^3 iterations work on three tiles of 8 t^2 bytes,
//      and the tile of A serves several steps in a row: at most 24 / t
//      bytes per iteration, 0.75 for t = 32 and 0.19 for t = 128. The
//      loop no longer waits for the memory.
//
//  (f) With -mfma the multiplication and the addition become one
//      instruction, vfmadd213sd xmm0, xmm1, [c]: the loop has 6
//      instructions instead of 7. Cycles per iteration (medians):
//        without tiles  2.53    t = 4   2.47    t = 8    1.95
//        t = 16  1.78    t = 32  1.81    t = 64  1.76    t = 128  1.78
//        t = 512 1.92
//      A few percent at most: the best tile takes 1.76 with -mfma,
//      against 1.81 without. The floating-point units were not the
//      limit: 1 cycle per iteration (0.5 with the FMA). Two limits
//      are at 1.5 cycles: the width (6 micro-ops, 4 per cycle), and
//      the addresses: on this server the two loads and the store,
//      whose address has an index, share two address units. The FMA
//      lowers the first one to 1.25 (5 micro-ops), not the second:
//      the minimum stays 1.5. On Zen 2: two loads and one store per
//      cycle, 1 cycle with or without the FMA. To go further, the
//      elements of C must stay in registers (Lab 3).
//
//  (g) 2 flops per iteration (one multiplication, one addition).
//      Without -mfma: 2 / 1.81 = 1.10 flops per cycle, 55% of the
//      scalar peak rate of a core of this server (two units, shared by
//      the additions and the multiplications, one operation each per
//      cycle: 2 flops per cycle); 1.10 x 3.51 GHz = 3.9 GFLOPS.
//      With -mfma: 2 / 1.76 = 1.14 flops per cycle, 28% of the scalar
//      peak rate with FMA (two FMAs per cycle: 4 flops); 1.14 x 3.50
//      GHz = 4.0 GFLOPS. Against the vector peak rate with AVX2 (16
//      flops per cycle): 7% in both cases.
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
  for (int ii = 0; ii < n; ii += t)
    for (int kk = 0; kk < n; kk += t)
      for (int jj = 0; jj < n; jj += t) {
        int iend = std::min(ii + t, n); // where this tile stops
        int kend = std::min(kk + t, n);
        int jend = std::min(jj + t, n);
        for (int i = ii; i < iend; i++)
          for (int k = kk; k < kend; k++) {
            double aik = a[i * n + k];
            for (int j = jj; j < jend; j++)
              c[i * n + j] = c[i * n + j] + aik * b[k * n + j];
          }
      }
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
