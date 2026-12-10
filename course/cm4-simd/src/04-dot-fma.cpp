// Session 5 - SIMD programming with AVX2
// 04-dot-fma.cpp: the dot product with the FMA instruction, with one vector
// of sums and with five; then the same loops on arrays that grow.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -mavx2 -mfma -fno-tree-vectorize 04-dot-fma.cpp -o 04-dot-fma
//     ./04-dot-fma
// It uses 240 MB of memory.
#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int N = 960;           // a multiple of 3 and of 20: two arrays in L1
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

// The fast scalar version of chapter 2: one element at a time, three sums
// (n is a multiple of 3).
__attribute__((noinline, noipa))
double dot_scalar3(const double *a, const double *b, int n)
{
  double s0 = 0.0, s1 = 0.0, s2 = 0.0;
  for (int i = 0; i < n; i += 3) {
    s0 = s0 + a[i] * b[i];
    s1 = s1 + a[i + 1] * b[i + 1];
    s2 = s2 + a[i + 2] * b[i + 2];
  }
  return s0 + s1 + s2;
}

// Four elements at a time with the FMA: s = a * b + s in one instruction,
// one vector of sums (n is a multiple of 4).
__attribute__((noinline, noipa))
double dot_fma(const double *a, const double *b, int n)
{
  const double zero[4] = {0.0, 0.0, 0.0, 0.0};
  __m256d s = _mm256_loadu_pd(zero);
  for (int i = 0; i < n; i += 4)
    s = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s);
  double t[4];
  _mm256_storeu_pd(t, s);
  return (t[0] + t[1]) + (t[2] + t[3]);
}

// The same with five vectors of sums (n is a multiple of 20).
__attribute__((noinline, noipa))
double dot_fma5(const double *a, const double *b, int n)
{
  const double zero[4] = {0.0, 0.0, 0.0, 0.0};
  __m256d s0 = _mm256_loadu_pd(zero), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
  for (int i = 0; i < n; i += 20) {
    const double *x = a + i, *y = b + i;
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x), _mm256_loadu_pd(y), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + 4), _mm256_loadu_pd(y + 4), s1);
    s2 = _mm256_fmadd_pd(_mm256_loadu_pd(x + 8), _mm256_loadu_pd(y + 8), s2);
    s3 = _mm256_fmadd_pd(_mm256_loadu_pd(x + 12), _mm256_loadu_pd(y + 12), s3);
    s4 = _mm256_fmadd_pd(_mm256_loadu_pd(x + 16), _mm256_loadu_pd(y + 16), s4);
  }
  s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
  double t[4];
  _mm256_storeu_pd(t, _mm256_add_pd(s0, s4));
  return (t[0] + t[1]) + (t[2] + t[3]);
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const int NBIG = 15728640; // the largest arrays: 120 MB each
  std::vector<double> va(NBIG), vb(NBIG);
  double *a = va.data(), *b = vb.data();
  unsigned int seed = 2026; // numbers between 0 and 1, without a pattern
  for (int i = 0; i < NBIG; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = (seed >> 8) / 16777216.0;
  }

  double r = 0.0, c;
  const long NREPS = 100000;
  printf("cycles per element, %d elements:\n", N);
  c = cycles_per_element([&] { r = dot_scalar3(a, b, N); }, NREPS, N, ghz);
  printf("  one element at a time, three sums:   %.2f   result %.13f\n", c, r);
  c = cycles_per_element([&] { r = dot_fma(a, b, N); }, NREPS, N, ghz);
  printf("  vectors and FMA, one vector of sums: %.2f   result %.13f\n", c, r);
  c = cycles_per_element([&] { r = dot_fma5(a, b, N); }, NREPS, N, ghz);
  printf("  vectors and FMA, five vectors:       %.2f   result %.13f\n", c, r);

  // the same two fast versions when the arrays grow
  printf("data          three sums   vectors, FMA, five vectors\n");
  const int sizes[] = {960, 30720, 491520, NBIG};
  const long nreps[] = {100000, 3000, 200, 6};
  for (int k = 0; k < 4; k++) {
    int n = sizes[k];
    double c1 = cycles_per_element([&] { r = dot_scalar3(a, b, n); },
                                   nreps[k], n, ghz);
    double c2 = cycles_per_element([&] { r = dot_fma5(a, b, n); }, nreps[k],
                                   n, ghz);
    printf("%9.0f KB   %6.2f   %6.2f\n", n * 16.0 / 1024.0, c1, c2);
  }
  return 0;
}
