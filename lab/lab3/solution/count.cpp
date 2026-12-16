// =====================================================================
//  Lab 3 - SIMD programming with AVX2
//  Exercise 2: Counting the elements equal to a key  --  SOLUTION
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -mavx2 -mfma -fno-tree-vectorize count.cpp -o count && ./count
// =====================================================================

#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int N = 64000;         // elements of the array (a multiple of 4)
const int NREPS = 500;       // calls per measurement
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
//  How many elements of a are equal to key, one element at a time
//  (provided).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_scalar(const double *a, int n, double key)
{
  int count = 0;
  for (int i = 0; i < n; i++)
    if (a[i] == key)
      count = count + 1;
  return count;
}

// ---------------------------------------------------------------------
//  The same count, four elements at a time (n is a multiple of 4).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
int count_vector(const double *a, int n, double key)
{
  __m256d vkey = _mm256_set1_pd(key);   // the key, four times
  __m256d ones = _mm256_set1_pd(1.0);   // 1, four times
  __m256d counts = _mm256_setzero_pd(); // four counts, all 0
  for (int i = 0; i < n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i);
    __m256d equal = _mm256_cmp_pd(x, vkey, _CMP_EQ_OQ); // ones if x == key
    __m256d found = _mm256_and_pd(equal, ones);         // 1 if equal, or 0
    counts = _mm256_add_pd(counts, found);
  }
  double c[4];
  _mm256_storeu_pd(c, counts); // the four counts, in memory
  return (int) ((c[0] + c[1]) + (c[2] + c[3]));
}

int main()
{
  const double KEY = 7.0;

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // (provided) N numbers between 0 and 9, without a pattern
  std::vector<double> a(N);
  unsigned int seed = 2026;
  for (int i = 0; i < N; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = (seed >> 8) % 10;
  }

  // (provided) the two counts must be equal
  int expected = count_scalar(a.data(), N, KEY);
  int found = count_vector(a.data(), N, KEY);
  if (found == 0)
    printf("count_vector returns 0: function not written yet?\n");
  else if (found == expected)
    printf("OK: %d elements equal to the key\n", found);
  else
    printf("WRONG: %d elements, expected %d\n", found, expected);

  // (provided) the two functions, in cycles per element
  long total = 0;
  double one = cycles_per_element(
      [&] { total += count_scalar(a.data(), N, KEY); }, NREPS, N, ghz);
  double four = cycles_per_element(
      [&] { total += count_vector(a.data(), N, KEY); }, NREPS, N, ghz);
  printf("cycles per element     one at a time   four at a time\n");
  printf("  n = %8d          %6.2f           %6.2f\n", N, one, four);
  printf("(elements counted in all: %ld)\n", total);
  return 0;
}
