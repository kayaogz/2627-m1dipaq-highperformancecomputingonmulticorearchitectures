// Session 5 - SIMD programming with AVX2
// 07-shuffles.cpp: moving the elements of a vector: the sum of its four
// elements, the transpose of a block of 4 x 4, the reverse of an array.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -mavx2 -fno-tree-vectorize 07-shuffles.cpp -o 07-shuffles
//     ./07-shuffles
#include <algorithm>   // std::min
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int N = 40;            // two matrices of 40 x 40 doubles, in L1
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


// The sum of the four elements of a vector, through memory.
double sum4_store(__m256d v)
{
  double t[4];
  _mm256_storeu_pd(t, v);
  return (t[0] + t[2]) + (t[1] + t[3]);
}

// The same without memory: the two halves are added, then the two elements
// of the result.
double sum4(__m256d v)
{
  __m128d low = _mm256_castpd256_pd128(v);      // v0, v1
  __m128d high = _mm256_extractf128_pd(v, 1);   // v2, v3
  __m128d pair = _mm_add_pd(low, high);         // v0 + v2, v1 + v3
  __m128d swap = _mm_unpackhi_pd(pair, pair);   // v1 + v3, twice
  return _mm_cvtsd_f64(_mm_add_sd(pair, swap)); // (v0 + v2) + (v1 + v3)
}

// The transpose of a block of 4 x 4 elements: the rows of the block at a
// become the columns of the block at b (both in matrices of n columns).
inline void transpose4(const double *a, double *b, int n)
{
  __m256d r0 = _mm256_loadu_pd(a);         // a00 a01 a02 a03
  __m256d r1 = _mm256_loadu_pd(a + n);     // a10 a11 a12 a13
  __m256d r2 = _mm256_loadu_pd(a + 2 * n); // a20 a21 a22 a23
  __m256d r3 = _mm256_loadu_pd(a + 3 * n); // a30 a31 a32 a33
  __m256d t0 = _mm256_unpacklo_pd(r0, r1); // a00 a10 a02 a12
  __m256d t1 = _mm256_unpackhi_pd(r0, r1); // a01 a11 a03 a13
  __m256d t2 = _mm256_unpacklo_pd(r2, r3); // a20 a30 a22 a32
  __m256d t3 = _mm256_unpackhi_pd(r2, r3); // a21 a31 a23 a33
  __m256d c0 = _mm256_permute2f128_pd(t0, t2, 0x20); // a00 a10 a20 a30
  __m256d c1 = _mm256_permute2f128_pd(t1, t3, 0x20); // a01 a11 a21 a31
  __m256d c2 = _mm256_permute2f128_pd(t0, t2, 0x31); // a02 a12 a22 a32
  __m256d c3 = _mm256_permute2f128_pd(t1, t3, 0x31); // a03 a13 a23 a33
  _mm256_storeu_pd(b, c0);
  _mm256_storeu_pd(b + n, c1);
  _mm256_storeu_pd(b + 2 * n, c2);
  _mm256_storeu_pd(b + 3 * n, c3);
}

// B = the transpose of A, two n x n matrices: one element at a time.
__attribute__((noinline, noipa))
void transpose_scalar(const double *a, double *b, int n)
{
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      b[j * n + i] = a[i * n + j];
}

// The same, one block of 4 x 4 elements at a time (n is a multiple of 4).
__attribute__((noinline, noipa))
void transpose_vector(const double *a, double *b, int n)
{
  for (int i = 0; i < n; i += 4)
    for (int j = 0; j < n; j += 4)
      transpose4(a + i * n + j, b + j * n + i, n);
}

// B = A in the reverse order: one element at a time.
__attribute__((noinline, noipa))
void reverse_scalar(const double *a, double *b, int n)
{
  for (int i = 0; i < n; i++)
    b[n - 1 - i] = a[i];
}

// The same, four elements at a time (n is a multiple of 4): a permutation
// puts the four elements of each vector in the reverse order.
__attribute__((noinline, noipa))
void reverse_vector(const double *a, double *b, int n)
{
  for (int i = 0; i < n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i); // x0 x1 x2 x3
    // the elements 3, 2, 1, 0 of x, in this order: x3 x2 x1 x0
    __m256d r = _mm256_permute4x64_pd(x, _MM_SHUFFLE(0, 1, 2, 3));
    _mm256_storeu_pd(b + n - 4 - i, r); // at the mirror place in b
  }
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // the sum of the elements of a vector, in two ways
  const double four[4] = {1.0, 2.0, 3.0, 4.0};
  __m256d v = _mm256_loadu_pd(four);
  printf("1 + 2 + 3 + 4 = %g (through memory), %g (in registers)\n",
         sum4_store(v), sum4(v));

  // the transpose of a block of 4 x 4 elements
  double m[16], mt[16];
  for (int i = 0; i < 16; i++)
    m[i] = i;
  transpose4(m, mt, 4);
  printf("a block of 4 x 4 elements and its transpose:\n");
  for (int i = 0; i < 4; i++)
    printf("  %2g %2g %2g %2g      %2g %2g %2g %2g\n", m[4 * i], m[4 * i + 1],
           m[4 * i + 2], m[4 * i + 3], mt[4 * i], mt[4 * i + 1],
           mt[4 * i + 2], mt[4 * i + 3]);

  // the transpose of a matrix of N x N elements
  std::vector<double> va(N * N), vb(N * N), vc(N * N);
  double *a = va.data(), *b = vb.data(), *c = vc.data();
  for (int i = 0; i < N * N; i++)
    a[i] = i;
  double c1 = cycles_per_element([&] { transpose_scalar(a, b, N); }, NREPS,
                                 N * N, ghz);
  double c2 = cycles_per_element([&] { transpose_vector(a, c, N); }, NREPS,
                                 N * N, ghz);
  int differences = 0;
  for (int i = 0; i < N * N; i++)
    if (b[i] != c[i])
      differences++;
  printf("the transpose of a matrix of %d x %d elements, cycles per "
         "element:\n", N, N);
  printf("  one element at a time:           %.2f\n", c1);
  printf("  blocks of 4 x 4 in registers:    %.2f   (%d differences)\n", c2,
         differences);

  // the reverse of an array of M elements
  const int M = 1000; // two arrays of 8 KB, in the L1 cache
  std::vector<double> ra(M), rb(M), rc(M);
  for (int i = 0; i < M; i++)
    ra[i] = i;
  double r1 = cycles_per_element(
      [&] { reverse_scalar(ra.data(), rb.data(), M); }, NREPS, M, ghz);
  double r2 = cycles_per_element(
      [&] { reverse_vector(ra.data(), rc.data(), M); }, NREPS, M, ghz);
  differences = 0;
  for (int i = 0; i < M; i++)
    if (rb[i] != rc[i])
      differences++;
  printf("the reverse of an array of %d elements (it ends with %g %g), "
         "cycles per element:\n", M, rc[M - 2], rc[M - 1]);
  printf("  one element at a time:           %.2f\n", r1);
  printf("  one permutation per vector:      %.2f   (%d differences)\n", r2,
         differences);
  return 0;
}
