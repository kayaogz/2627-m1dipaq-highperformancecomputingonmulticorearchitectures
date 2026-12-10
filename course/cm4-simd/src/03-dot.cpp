// Session 5 - SIMD programming with AVX2
// 03-dot.cpp: the dot product of two arrays of doubles, one element at a
// time, then four at a time, with one vector of sums and with three.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -mavx2 -fno-tree-vectorize 03-dot.cpp -o 03-dot && ./03-dot
#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int N = 960;           // a multiple of 12: two arrays in the L1 cache
const int NREPS = 100000;    // calls per measurement
const int NMEASUREMENTS = 5; // measurements; the smallest time is kept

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

// The dot product of chapters 1 and 2: one element at a time, one sum.
__attribute__((noinline, noipa))
double dot_scalar(const double *a, const double *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s = s + a[i] * b[i];
  return s;
}

// Four elements at a time: one vector of four sums (n is a multiple of 4).
__attribute__((noinline, noipa))
double dot_vector(const double *a, const double *b, int n)
{
  const double zero[4] = {0.0, 0.0, 0.0, 0.0};
  __m256d s = _mm256_loadu_pd(zero); // four sums, all 0
  for (int i = 0; i < n; i += 4) {
    __m256d va = _mm256_loadu_pd(a + i);
    __m256d vb = _mm256_loadu_pd(b + i);
    s = _mm256_add_pd(s, _mm256_mul_pd(va, vb)); // four products, four sums
  }
  double t[4];
  _mm256_storeu_pd(t, s); // the four sums, in memory
  return (t[0] + t[1]) + (t[2] + t[3]);
}

// The same with three vectors of sums (n is a multiple of 12).
__attribute__((noinline, noipa))
double dot_vector3(const double *a, const double *b, int n)
{
  const double zero[4] = {0.0, 0.0, 0.0, 0.0};
  __m256d s0 = _mm256_loadu_pd(zero), s1 = s0, s2 = s0;
  for (int i = 0; i < n; i += 12) {
    __m256d a0 = _mm256_loadu_pd(a + i), b0 = _mm256_loadu_pd(b + i);
    __m256d a1 = _mm256_loadu_pd(a + i + 4), b1 = _mm256_loadu_pd(b + i + 4);
    __m256d a2 = _mm256_loadu_pd(a + i + 8), b2 = _mm256_loadu_pd(b + i + 8);
    s0 = _mm256_add_pd(s0, _mm256_mul_pd(a0, b0));
    s1 = _mm256_add_pd(s1, _mm256_mul_pd(a1, b1));
    s2 = _mm256_add_pd(s2, _mm256_mul_pd(a2, b2));
  }
  double t[4];
  _mm256_storeu_pd(t, _mm256_add_pd(_mm256_add_pd(s0, s1), s2));
  return (t[0] + t[1]) + (t[2] + t[3]);
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  std::vector<double> va(N), vb(N);
  double *a = va.data(), *b = vb.data();
  unsigned int seed = 2026; // numbers between 0 and 1, without a pattern
  for (int i = 0; i < N; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = (seed >> 8) / 16777216.0;
  }

  double r = 0.0, c;
  printf("cycles per element, %d elements:\n", N);
  c = cycles_per_element([&] { r = dot_scalar(a, b, N); }, NREPS, N, ghz);
  printf("  one element at a time, one sum:  %.2f   result %.13f\n", c, r);
  c = cycles_per_element([&] { r = dot_vector(a, b, N); }, NREPS, N, ghz);
  printf("  vectors, one vector of sums:     %.2f   result %.13f\n", c, r);
  c = cycles_per_element([&] { r = dot_vector3(a, b, N); }, NREPS, N, ghz);
  printf("  vectors, three vectors of sums:  %.2f   result %.13f\n", c, r);
  return 0;
}
