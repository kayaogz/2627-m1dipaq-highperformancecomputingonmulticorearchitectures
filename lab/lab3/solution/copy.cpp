// =====================================================================
//  Lab 3 - SIMD programming with AVX2
//  Exercise 1: A first vector loop: the copy of an array  --  SOLUTION
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -mavx2 -mfma -fno-tree-vectorize copy.cpp -o copy && ./copy
// =====================================================================

#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <cstdlib>     // std::aligned_alloc, std::free
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int NMEASUREMENTS = 5; // measurements; the smallest time is kept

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
//  cycles per element.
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
//  B = A, one element at a time (provided).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void copy_scalar(const double *a, double *b, int n)
{
  for (int i = 0; i < n; i++)
    b[i] = a[i];
}

// ---------------------------------------------------------------------
//  Questions (a) and (b): B = A, four elements at a time; when n is not
//  a multiple of 4, the last elements one by one.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
void copy_vector(const double *a, double *b, int n)
{
  int i = 0;
  for (; i + 3 < n; i += 4) {
    __m256d va = _mm256_loadu_pd(a + i); // a[i], ..., a[i+3]
    _mm256_storeu_pd(b + i, va);         // into b[i], ..., b[i+3]
  }
  for (; i < n; i++) // the leftover elements, one by one
    b[i] = a[i];
}

// ---------------------------------------------------------------------
//  Helper (provided): is B = A after copy_vector, for arrays of n
//  elements?
// ---------------------------------------------------------------------
void check(int n)
{
  std::vector<double> a(n), b(n, -1.0);
  for (int i = 0; i < n; i++)
    a[i] = i;
  copy_vector(a.data(), b.data(), n);
  int copied = 0;
  for (int i = 0; i < n; i++)
    if (b[i] == a[i]) copied++;
  if (copied == 0)
    printf("[n = %d] B is unchanged: function not written yet?\n", n);
  else if (copied == n)
    printf("[n = %d] OK\n", n);
  else
    printf("[n = %d] WRONG: %d elements of %d copied\n", n, copied, n);
}

int main()
{
  const int SMALL = 1000;    // two arrays of 8 KB: in the L1 cache
  const int LARGE = 1 << 20; // two arrays of 8 MB

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  check(SMALL);     // question (a): n is a multiple of 4
  check(SMALL + 3); // question (b): n is not a multiple of 4

  // (provided) the two functions, in cycles per element. The two arrays
  // start at a multiple of 64 bytes, the size of a cache line: no vector
  // of four doubles lies across two cache lines
  double *a = (double *) std::aligned_alloc(64, LARGE * sizeof(double));
  double *b = (double *) std::aligned_alloc(64, LARGE * sizeof(double));
  for (int i = 0; i < LARGE; i++) {
    a[i] = i;
    b[i] = 0.0;
  }
  printf("cycles per element     one at a time   four at a time\n");
  for (int n : {SMALL, LARGE}) {
    long nreps = 400000000L / n; // each measurement copies 400 million
    double cs = cycles_per_element([&] { copy_scalar(a, b, n); }, nreps, n,
                                   ghz);
    double cv = cycles_per_element([&] { copy_vector(a, b, n); }, nreps, n,
                                   ghz);
    printf("  n = %8d          %6.2f           %6.2f\n", n, cs, cv);
  }
  std::free(a);
  std::free(b);
  return 0;
}
