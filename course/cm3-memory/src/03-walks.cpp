// Session 4 - Memory architecture and optimizations
// 03-walks.cpp: the sum of the elements of an n x n matrix of doubles,
// stored row after row in one array, computed by rows and by columns.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -fno-tree-vectorize 03-walks.cpp -o 03-walks && ./03-walks
#include <algorithm> // std::min, std::max
#include <chrono>    // timing
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <vector>    // std::vector

const int NMEASUREMENTS = 3; // measurements; the smallest time is kept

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

// The sum of the matrix, row after row: the walk follows the memory.
__attribute__((noinline, noipa))
double sum_by_rows(const double *a, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      s = s + a[i * n + j];
  return s;
}

// The same sum, column after column: each step jumps over a whole row.
__attribute__((noinline, noipa))
double sum_by_columns(const double *a, int n)
{
  double s = 0.0;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++)
      s = s + a[i * n + j];
  return s;
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const int NMAX = 4096;      // the largest matrix: 128 MB
  const long WORK = 1L << 24; // about this many elements per measurement
  std::vector<double> va((long) NMAX * NMAX, 1.0); // written once, here
  double *a = va.data();
  double result = 0.0;

  printf("    n       data   by rows   by columns   (cycles per element)\n");
  for (int n : {60, 500, 4000, 4096}) {
    long elements = (long) n * n;
    long nreps = std::max(1L, WORK / elements);
    double c1 = cycles_per_element([&] { result += sum_by_rows(a, n); },
                                   nreps, elements, ghz);
    double c2 = cycles_per_element([&] { result += sum_by_columns(a, n); },
                                   nreps, elements, ghz);
    printf("%5d  %7ld KB   %7.2f   %10.2f\n", n, 8 * elements / 1024, c1,
           c2);
  }
  printf("(sum of all the results: %.0f)\n", result);
  return 0;
}
