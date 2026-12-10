// Session 5 - SIMD programming with AVX2
// 06-masks.cpp: computing under a condition without a branch: a comparison
// gives a mask, and the mask keeps, replaces or counts elements.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -mavx2 -fno-tree-vectorize 06-masks.cpp -o 06-masks && ./06-masks
#include <algorithm>   // std::min, std::sort
#include <chrono>      // timing
#include <cpuid.h>     // name of the processor
#include <cstdio>      // printf
#include <immintrin.h> // the vector types and the intrinsics
#include <vector>      // std::vector

const int N = 64000;         // too many elements for the branch predictor
const int NREPS = 200;       // calls per measurement
const int SHORT = 1000;      // for the loops without a branch: two arrays in L1
const int MORE = 12800;      // calls per measurement on SHORT elements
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


// The sum of the elements that are at least t, with a branch.
__attribute__((noinline, noipa))
double sum_if_branch(const double *a, int n, double t)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    if (a[i] >= t)
      s = s + a[i];
  return s;
}

// The same, four elements at a time: a comparison gives a mask, and the
// mask keeps an element or replaces it by 0 (n is a multiple of 4).
__attribute__((noinline, noipa))
double sum_if_vector(const double *a, int n, double t)
{
  __m256d vt = _mm256_set1_pd(t);  // t, four times
  __m256d s = _mm256_setzero_pd(); // four sums
  for (int i = 0; i < n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i);
    __m256d keep = _mm256_cmp_pd(x, vt, _CMP_GE_OQ); // all ones where x >= t
    s = _mm256_add_pd(s, _mm256_and_pd(x, keep));    // adds x or 0
  }
  double r[4];
  _mm256_storeu_pd(r, s);
  return (r[0] + r[1]) + (r[2] + r[3]);
}

// c[i] = a[i], or hi where a[i] is larger than hi: one element at a time.
__attribute__((noinline, noipa))
void clip_scalar(const double *a, double *c, int n, double hi)
{
  for (int i = 0; i < n; i++)
    c[i] = (a[i] > hi) ? hi : a[i];
}

// The same with a blend: each element of the result comes from x or from
// vhi, as the mask says.
__attribute__((noinline, noipa))
void clip_vector(const double *a, double *c, int n, double hi)
{
  __m256d vhi = _mm256_set1_pd(hi);
  for (int i = 0; i < n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i);
    __m256d above = _mm256_cmp_pd(x, vhi, _CMP_GT_OQ); // ones where x > hi
    _mm256_storeu_pd(c + i, _mm256_blendv_pd(x, vhi, above));
  }
}

// How many elements are at least t? One element at a time.
__attribute__((noinline, noipa))
int count_scalar(const double *a, int n, double t)
{
  int count = 0;
  for (int i = 0; i < n; i++)
    count = count + (a[i] >= t);
  return count;
}

// The same: the mask becomes four bits of an integer, and we count its ones.
__attribute__((noinline, noipa))
int count_vector(const double *a, int n, double t)
{
  __m256d vt = _mm256_set1_pd(t);
  int count = 0;
  for (int i = 0; i < n; i += 4) {
    __m256d x = _mm256_loadu_pd(a + i);
    int bits = _mm256_movemask_pd(_mm256_cmp_pd(x, vt, _CMP_GE_OQ));
    count = count + __builtin_popcount(bits);
  }
  return count;
}

// The sum of the elements that are at least t, one element at a time and
// without a branch: the element or 0 is added.
__attribute__((noinline, noipa))
double sum_if_nobranch(const double *a, int n, double t)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s = s + (a[i] >= t ? a[i] : 0.0);
  return s;
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // whole numbers between 0 and 255 in random order, and the same sorted
  std::vector<double> random(N), sorted(N), vc(SHORT), vd(SHORT);
  unsigned int seed = 2026;
  for (int i = 0; i < N; i++) {
    seed = seed * 1664525u + 1013904223u;
    random[i] = (seed >> 16) & 255;
  }
  sorted = random;
  std::sort(sorted.begin(), sorted.end());
  double *rnd = random.data(), *srt = sorted.data();
  double *c = vc.data(), *d = vd.data();

  double s = 0.0, x;
  printf("cycles per element:\n");
  printf("the sum of the elements that are at least 128, %d elements\n", N);
  x = cycles_per_element([&] { s = sum_if_branch(srt, N, 128.0); }, NREPS, N,
                         ghz);
  printf("  with a branch, sorted data:  %5.2f   (sum %.0f)\n", x, s);
  x = cycles_per_element([&] { s = sum_if_branch(rnd, N, 128.0); }, NREPS, N,
                         ghz);
  printf("  with a branch, random data:  %5.2f   (sum %.0f)\n", x, s);
  x = cycles_per_element([&] { s = sum_if_nobranch(rnd, N, 128.0); }, NREPS,
                         N, ghz);
  printf("  no branch, random data:      %5.2f   (sum %.0f)\n", x, s);
  x = cycles_per_element([&] { s = sum_if_vector(rnd, N, 128.0); }, NREPS, N,
                         ghz);
  printf("  with a mask, random data:    %5.2f   (sum %.0f)\n", x, s);

  printf("the elements larger than 200 replaced by 200, %d elements\n",
         SHORT);
  x = cycles_per_element([&] { clip_scalar(rnd, c, SHORT, 200.0); }, MORE,
                         SHORT, ghz);
  printf("  one element at a time:       %5.2f\n", x);
  x = cycles_per_element([&] { clip_vector(rnd, d, SHORT, 200.0); }, MORE,
                         SHORT, ghz);
  int differences = 0;
  for (int i = 0; i < SHORT; i++)
    if (c[i] != d[i])
      differences++;
  printf("  with a blend:                %5.2f   (%d differences)\n", x,
         differences);

  int k = 0;
  printf("the number of elements that are at least 128, %d elements\n",
         SHORT);
  x = cycles_per_element([&] { k = count_scalar(rnd, SHORT, 128.0); }, MORE,
                         SHORT, ghz);
  printf("  one element at a time:       %5.2f   (%d elements)\n", x, k);
  x = cycles_per_element([&] { k = count_vector(rnd, SHORT, 128.0); }, MORE,
                         SHORT, ghz);
  printf("  with the bits of the mask:   %5.2f   (%d elements)\n", x, k);
  return 0;
}
