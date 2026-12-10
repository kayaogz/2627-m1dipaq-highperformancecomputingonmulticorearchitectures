// Session 5 - SIMD programming with AVX2
// 02-vecadd-loop.cpp: C = A + B on n doubles, one element at a time, then
// four elements at a time with the vector instructions.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -mavx2 -fno-tree-vectorize 02-vecadd-loop.cpp -o 02-vecadd-loop
//     ./02-vecadd-loop
#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int N = 1000;          // elements per array: three arrays in the L1 cache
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

// C = A + B, one element at a time.
__attribute__((noinline, noipa))
void add_scalar(const double *a, const double *b, double *c, int n)
{
  for (int i = 0; i < n; i++)
    c[i] = a[i] + b[i];
}

// The same, four elements at a time. When n is not a multiple of 4, the
// last elements are added one by one.
__attribute__((noinline, noipa))
void add_vector(const double *a, const double *b, double *c, int n)
{
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d va = _mm256_loadu_pd(a + i); // a[i], ..., a[i+3]
    __m256d vb = _mm256_loadu_pd(b + i); // b[i], ..., b[i+3]
    __m256d vc = _mm256_add_pd(va, vb);  // four additions
    _mm256_storeu_pd(c + i, vc);         // c[i], ..., c[i+3]
  }
  for (; i < n; i++) // the leftover elements, one by one
    c[i] = a[i] + b[i];
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  std::vector<double> va(N + 3), vb(N + 3), vc(N + 3), vd(N + 3);
  double *a = va.data(), *b = vb.data(), *c = vc.data(), *d = vd.data();
  unsigned int seed = 2026; // numbers between 0 and 1, without a pattern
  for (int i = 0; i < N + 3; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = (seed >> 8) / 16777216.0;
  }

  // the two versions must give the same array, with and without leftovers
  for (int n : {N, N + 3}) {
    add_scalar(a, b, c, n);
    add_vector(a, b, d, n);
    int differences = 0;
    for (int i = 0; i < n; i++)
      if (c[i] != d[i])
        differences++;
    printf("n = %d: %d differences between the two versions\n", n,
           differences);
  }

  double c1 = cycles_per_element([&] { add_scalar(a, b, c, N); }, NREPS, N,
                                 ghz);
  double c2 = cycles_per_element([&] { add_vector(a, b, d, N); }, NREPS, N,
                                 ghz);
  printf("one element at a time:   %.2f cycles per element\n", c1);
  printf("four elements at a time: %.2f cycles per element\n", c2);
  return 0;
}
