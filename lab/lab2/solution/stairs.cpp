// =====================================================================
//  Lab 2 - Memory optimizations
//  Exercise 1: The caches of your machine  --  PROVIDED PROGRAM
//
//  Nothing to write in this file: run it, and answer the questions of
//  the exercise in the text file caches.txt.
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -fno-tree-vectorize stairs.cpp -o stairs && ./stairs
// =====================================================================

// The dot product of the lecture when its two arrays grow, from 12 KB to
// 384 MB of data, with one sum and with three sums.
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

// The dot product of chapters 1 and 2, with one sum.
__attribute__((noinline, noipa))
double dot1(const double *a, const double *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s = s + a[i] * b[i];
  return s;
}

// The dot product with three sums (n is a multiple of 3).
__attribute__((noinline, noipa))
double dot3(const double *a, const double *b, int n)
{
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int i = 0; i < n; i += 3) {
    s0 = s0 + a[i] * b[i];
    s1 = s1 + a[i + 1] * b[i + 1];
    s2 = s2 + a[i + 2] * b[i + 2];
  }
  return s0 + s1 + s2;
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const int NMAX = 768 * 32768; // elements per array, at most
  const long WORK = 1L << 25;   // about this many elements per measurement
  // the two arrays are written here, once: their memory exists before we
  // measure anything
  std::vector<double> va(NMAX, 1.0), vb(NMAX, 2.0);
  double *a = va.data(), *b = vb.data();
  double result = 0.0;

  printf("       data   one sum   three sums   (cycles per element)\n");
  for (int n = 768; n <= NMAX; n *= 2) {
    long nreps = std::max(1L, WORK / n);
    double c1 = cycles_per_element([&] { result += dot1(a, b, n); }, nreps,
                                   n, ghz);
    double c3 = cycles_per_element([&] { result += dot3(a, b, n); }, nreps,
                                   n, ghz);
    printf("%8ld KB   %7.2f   %10.2f\n", 16L * n / 1024, c1, c3);
  }
  printf("(sum of all the results: %.0f)\n", result);
  return 0;
}
