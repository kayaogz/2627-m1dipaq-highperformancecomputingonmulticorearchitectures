// Session 4 - Memory architecture and optimizations
// 04-matmul.cpp: the product C = A x B of two n x n matrices of doubles,
// stored row after row in flat arrays: with three loops, with the loops in
// a better order, then with tiles. It runs for about one minute.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -fno-tree-vectorize 04-matmul.cpp -o 04-matmul && ./04-matmul
#include <algorithm> // std::min
#include <chrono>    // timing
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <vector>    // std::vector

const int NMEASUREMENTS = 1; // one measurement only: this program is long

// The current time, in seconds.
double now()
{
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// The name of the processor that runs the program.
void print_processor()
{
  unsigned int r[13] = {0};
  for (unsigned int k = 0; k < 3; k++)
    __get_cpuid(0x80000002 + k, &r[4 * k], &r[4 * k + 1], &r[4 * k + 2],
                &r[4 * k + 3]);
  printf("processor: %s\n", (const char *) r);
}

// The frequency of the core, in GHz: a chain of COUNT multiplications of
// integers, 3 cycles each (chapter 2).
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

// The measurement of chapter 2: executes work() nreps times in a row,
// NMEASUREMENTS times, keeps the smallest time, and returns it in cycles
// per element.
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

// C = A x B with three loops in the order i, j, k: each element of C is the
// dot product of a row of A and a column of B.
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

// The same product with the loops in the order i, k, j: the innermost loop
// adds a multiple of a row of B to a row of C.
__attribute__((noinline, noipa))
void matmul_ikj(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n * n; i++)
    c[i] = 0.0;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < n; k++) {
      double aik = a[i * n + k]; // read once, into a local variable
      for (int j = 0; j < n; j++)
        c[i * n + j] = c[i * n + j] + aik * b[k * n + j];
    }
}

// The same product by tiles of t x t elements (n is a multiple of t): the
// three inner loops are those of matmul_ikj, on one tile of each matrix.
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

// Do two matrices hold exactly the same numbers?
bool same(const double *x, const double *y, int count)
{
  for (int i = 0; i < count; i++)
    if (x[i] != y[i])
      return false;
  return true;
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  printf("cycles per iteration (one multiplication and one addition):\n");
  printf("     n   i, j, k   i, k, j     tiles\n");
  // the sizes, and for each of them a tile that divides it
  const int sizes[] = {120, 500, 512, 1920};
  const int tiles[] = {120, 100, 128, 120};
  for (int s = 0; s < 4; s++) {
    int n = sizes[s], t = tiles[s];
    std::vector<double> va(n * n), vb(n * n), vc(n * n), vref(n * n);
    double *a = va.data(), *b = vb.data(), *c = vc.data();
    double *ref = vref.data();
    unsigned int seed = 2026; // numbers between 1 and 2, without a pattern
    for (int i = 0; i < n * n; i++) {
      seed = seed * 1664525u + 1013904223u;
      a[i] = 1.0 + (seed >> 8) / 16777216.0;
      seed = seed * 1664525u + 1013904223u;
      b[i] = 1.0 + (seed >> 8) / 16777216.0;
    }
    // the small products are repeated
    long nreps = (n == 120) ? 600 : (n <= 512) ? 8 : 1;
    long iterations = (long) n * n * n;
    double c1 = cycles_per_element([&] { matmul_ijk(a, b, ref, n); }, nreps,
                                   iterations, ghz);
    double c2 = cycles_per_element([&] { matmul_ikj(a, b, c, n); }, nreps,
                                   iterations, ghz);
    bool ok = same(c, ref, n * n);
    double c3 = cycles_per_element([&] { matmul_tiled(a, b, c, n, t); },
                                   nreps, iterations, ghz);
    ok = ok && same(c, ref, n * n);
    printf("%6d   %7.2f   %7.2f   %7.2f (t = %d)   %s\n", n, c1, c2, c3, t,
           ok ? "(same results)" : "(DIFFERENT RESULTS)");
  }
  return 0;
}
