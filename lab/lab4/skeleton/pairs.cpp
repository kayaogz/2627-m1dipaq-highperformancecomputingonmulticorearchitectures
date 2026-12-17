// =====================================================================
//  Lab 4 - Multithreading with OpenMP
//  Exercise 4: All the pairs of points  --  SKELETON
//
//  Fill in the function marked  TODO: it is the only one to write.
//
//  Compile it, then run it with P, the largest number of threads of
//  the measurements (cf. the assignment):
//   g++ -O2 -mavx2 -mfma -fno-tree-vectorize -fopenmp pairs.cpp -o pairs
//   ./pairs P
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (a) The speedup with the directive alone, for which number of
//      threads, and why it is far from this number (one sentence).
//
//  (b) The speedups with schedule(static, 1) and with
//      schedule(dynamic, 1), and why both are close to the number of
//      threads.
//
// =====================================================================

#include <algorithm> // std::min
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <cstdlib>   // atoi
#include <omp.h>     // the functions of OpenMP
#include <vector>    // std::vector

const int N = 20000;         // points: about 200 million pairs
const int NMEASUREMENTS = 3; // measurements; the smallest time is kept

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
//  Measurement (provided): executes work() nreps times in a row,
//  NMEASUREMENTS times, keeps the smallest duration, and returns it in
//  cycles per element. The clock is the one of OpenMP: the time that
//  passes for us, whatever the number of threads.
// ---------------------------------------------------------------------
template <class Work>
double cycles_per_element(Work work, long nreps, double elements,
                          double ghz)
{
  double best = 1e30;
  for (int t = 0; t < NMEASUREMENTS; t++) {
    double t0 = omp_get_wtime();
    for (long r = 0; r < nreps; r++)
      work();
    double elapsed = omp_get_wtime() - t0;
    best = std::min(best, elapsed);
  }
  return best * ghz * 1e9 / (nreps * elements);
}

// ---------------------------------------------------------------------
//  How many pairs of points are closer than r, on one thread
//  (provided): point i is compared with all the points j < i.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
long count_pairs_seq(const double *x, const double *y, int n, double r)
{
  long count = 0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < i; j++) {
      double dx = x[i] - x[j], dy = y[i] - y[j];
      if (dx * dx + dy * dy < r * r)
        count = count + 1;
    }
  return count;
}

// ---------------------------------------------------------------------
//  Questions (a) and (b): the same count on P threads.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
long count_pairs(const double *x, const double *y, int n, double r, int P)
{
  // TODO (a), (b)
  return 0;
}

int main(int argc, char **argv)
{
  const double R = 0.05;

  // (provided) the program measures with 1, 2, ..., PMAX threads
  if (argc != 2 || atoi(argv[1]) < 1) {
    printf("usage: %s P   (P: the largest number of threads)\n", argv[0]);
    return 1;
  }
  const int PMAX = atoi(argv[1]);

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // (provided) N points of the unit square, without a pattern
  std::vector<double> vx(N), vy(N);
  double *x = vx.data(), *y = vy.data();
  unsigned int seed = 2026;
  for (int i = 0; i < N; i++) {
    seed = seed * 1664525u + 1013904223u;
    x[i] = (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    y[i] = (seed >> 8) / 16777216.0;
  }

  // (provided) the two counts must be equal (here with 3 threads)
  long expected = count_pairs_seq(x, y, N, R);
  long found = count_pairs(x, y, N, R, 3);
  if (found == 0)
    printf("count_pairs returns 0: function not written yet?\n");
  else if (found == expected)
    printf("OK: %ld pairs of points closer than %.2f\n", found, R);
  else
    printf("WRONG: %ld pairs, expected %ld\n", found, expected);

  // (provided) the measurements, in cycles per pair
  double pairs = (double) N * (N - 1) / 2;
  long total = 0;
  double c1 = cycles_per_element(
      [&] { total += count_pairs_seq(x, y, N, R); }, 1, pairs, ghz);
  printf("cycles per pair, %d points:\n", N);
  printf("  count_pairs_seq, one thread    %5.2f\n", c1);
  for (int P = 1; P <= PMAX; P++) {
    if (found != expected) {
      printf("  count_pairs, %2d thread(s)      (not measured)\n", P);
      continue;
    }
    double c = cycles_per_element(
        [&] { total += count_pairs(x, y, N, R, P); }, 1, pairs, ghz);
    printf("  count_pairs, %2d thread(s)      %5.2f   speedup %.2f\n", P,
           c, c1 / c);
  }
  printf("(pairs counted in all: %ld)\n", total);
  return 0;
}
