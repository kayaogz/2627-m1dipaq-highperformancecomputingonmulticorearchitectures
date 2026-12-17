// =====================================================================
//  Lab 4 - Multithreading with OpenMP
//  Exercise 2: The count on P threads  --  SKELETON
//
//  Fill in the four functions marked  TODO.
//
//  Compile it, then run it with P, the largest number of threads of
//  the measurements (cf. the assignment):
//   g++ -O2 -mavx2 -mfma -fno-tree-vectorize -fopenmp count.cpp -o count
//   ./count P
// =====================================================================

#include <algorithm> // std::min
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <cstdlib>   // atoi
#include <omp.h>     // the functions of OpenMP
#include <vector>    // std::vector

const int N = 64000;         // elements of the array
const int NREPS = 500;       // calls per measurement
const int NMEASUREMENTS = 5; // measurements; the smallest time is kept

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
//  How many elements of a are equal to key, on one thread (provided):
//  the loop of Lab 3.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_seq(const double *a, int n, double key)
{
  int count = 0;
  for (int i = 0; i < n; i++)
    if (a[i] == key)
      count = count + 1;
  return count;
}

// ---------------------------------------------------------------------
//  Question (a): the same count on P threads, with a parallel region
//  and the numbers of the threads. Each thread counts in its part of
//  the array, in a variable of its own, and stores its count in its own
//  cell of a shared array; the cells are added after the region.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_ids(const double *a, int n, double key, int P)
{
  // TODO (a)
  return 0;
}

// ---------------------------------------------------------------------
//  Question (b): the same count without the shared array. Each thread
//  adds its own count to a shared variable, with the directive atomic.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_atomic(const double *a, int n, double key, int P)
{
  // TODO (b)
  return 0;
}

// ---------------------------------------------------------------------
//  Question (c): the same as (b), with the directive critical.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_critical(const double *a, int n, double key, int P)
{
  // TODO (c)
  return 0;
}

// ---------------------------------------------------------------------
//  Question (d): the same count on P threads, with a shared loop and a
//  reduction.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_for(const double *a, int n, double key, int P)
{
  // TODO (d)
  return 0;
}

typedef int (*Count)(const double *, int, double, int);

int main(int argc, char **argv)
{
  const double KEY = 7.0;

  // (provided) the program measures with 1, 2, ..., PMAX threads
  if (argc != 2 || atoi(argv[1]) < 1) {
    printf("usage: %s P   (P: the largest number of threads)\n", argv[0]);
    return 1;
  }
  const int PMAX = atoi(argv[1]);

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // (provided) N numbers between 0 and 9, without a pattern
  std::vector<double> va(N);
  double *a = va.data();
  unsigned int seed = 2026;
  for (int i = 0; i < N; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = (seed >> 8) % 10;
  }

  // (provided) each function must count as count_seq does, with 1, 2
  // and 3 threads
  int expected = count_seq(a, N, KEY);
  const char *names[4] = {"count_ids", "count_atomic", "count_critical",
                          "count_for"};
  Count counts[4] = {count_ids, count_atomic, count_critical, count_for};
  bool right[4];
  for (int v = 0; v < 4; v++) {
    bool zero = true, same = true;
    for (int P = 1; P <= 3; P++) {
      int found = counts[v](a, N, KEY, P);
      if (found != 0) zero = false;
      if (found != expected) same = false;
    }
    if (zero)
      printf("[%s] returns 0: function not written yet?\n", names[v]);
    else
      printf("[%s] %s\n", names[v], same ? "OK" : "WRONG");
    right[v] = same;
  }

  // (provided) the measurements, in cycles per element
  long total = 0;
  double c1 = cycles_per_element([&] { total += count_seq(a, N, KEY); },
                                 NREPS, N, ghz);
  printf("cycles per element, %d elements:\n", N);
  printf("  %-15s one thread    %6.2f\n", "count_seq", c1);
  for (int v = 0; v < 4; v++)
    for (int P = 1; P <= PMAX; P++) {
      if (!right[v]) {
        printf("  %-15s %2d thread(s)   (not measured)\n", names[v], P);
        continue;
      }
      Count f = counts[v];
      double c = cycles_per_element([&] { total += f(a, N, KEY, P); },
                                    NREPS, N, ghz);
      printf("  %-15s %2d thread(s)  %6.2f   speedup %.2f\n", names[v], P,
             c, c1 / c);
    }
  printf("(elements counted in all: %ld)\n", total);
  return 0;
}
