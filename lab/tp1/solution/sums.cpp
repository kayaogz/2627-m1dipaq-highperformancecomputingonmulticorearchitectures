// =====================================================================
//  Lab 1 - Sequential code optimization
//  Exercise 3: Several sums  --  SOLUTION
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -fno-tree-vectorize sums.cpp -o sums && ./sums
//  Read its instructions on Compiler Explorer (https://godbolt.org):
//  compiler x86-64 gcc 16.2, the same options. The server has g++ 16
//  too: the instructions are almost the same.
// =====================================================================

// =====================================================================
//  ANSWERS, measured on an Intel Xeon Gold 6126. On a Gold 6244 or on
//  another x86 processor, the numbers can differ slightly.
//  (c) Sums                  1      2      4      8
//      Cycles per element    3.9    2.0    1.3    1.1
//      Speedup               1      2.0    3.0    3.4
//      An addition of doubles takes 4 cycles on this processor. With one
//      sum, each addition waits for the previous one: 4 cycles per
//      element. With k sums there are k chains that do not wait for each
//      other, and each one advances by one addition every 4 cycles: k
//      additions every 4 cycles, 4/k cycles per element. Hence 2 cycles
//      with 2 sums and 1 cycle with 4 (1.3 measured here).
//      4 sums give 1.3 and 8 sums 1.1, not 1.0: other limits are at 1.0.
//      The loads: 2 per element, 2 per cycle. The units: on this processor
//      multiplications and additions share 2 units, so 2 operations per
//      element take 1 cycle. With the loads AND the units both full, a load
//      one cycle late leaves a unit idle, and nothing can catch up: 1.1.
//      With 4 sums the chains are full too: 1.3. Measured with one FMA per
//      element (s = fma(a[i], b[i], s), -mfma), the units are half busy:
//      4 and 8 sums both reach 1.0, the limit of the loads. On Zen 2, FMA
//      is not necessary: 2 multipliers and 2 adders already allow 0.5.
//      8 sums are thus only slightly faster than 4 (1.3 -> 1.1), not twice
//      as fast: their chains would allow 0.5, the loads and the units do
//      not. The width is not a limit: 15 micro-ops per iteration of 4
//      elements, 15 / (4 per cycle x 4) = 0.94; with 8 sums 27/32 = 0.84.
//
//  (d) No: the results differ in the last digits (for example
//      247.84840515943529 and 247.84840515943534). Each addition is
//      rounded, and the versions do not add the products in the same
//      order: not the same additions, not the same rounding errors.
//      None of the results is "the right one". This is why the compiler
//      does not create the sums itself: it must give exactly the result
//      of the program as it is written (the as-if rule). It is the
//      non-associativity that the vector sum of the first course showed.
//
//  (e) With no additional option (such as -mavx2 or -mavx512f), the
//      compiler uses the 128-bit registers xmm: two doubles each.
//      dot4 and dot8 get faster: 1.3 -> 1.0 and 1.1 -> 0.64 cycle per
//      element. dot1 and dot2 hardly (3.9 and 1.9). In dot8 the loop now
//      uses mulpd and addpd on four registers in place of mulsd and addsd
//      on eight: each register holds two sums ("pd": packed doubles, two
//      doubles in one register). One instruction computes two products,
//      and two loads bring four numbers. This loop has 20 micro-ops per
//      iteration of 8 elements: its chains, its loads and its units all
//      allow 0.5, and the width decides, 20 / (4 x 8) = 0.63 (0.64
//      measured). dot2 and dot4 are compiled in the same way; their
//      chains still decide (2 and 4 chains: 2 and 1 cycles), and dot4 now
//      reaches its 1 cycle. In dot2 the two sums now advance together in
//      one addpd chain (xmm0): fewer instructions, but one addpd every 4
//      cycles for two elements, still 2 cycles per element. The compiler
//      can do all this because our sums are independent; in dot1 it
//      cannot. This is SIMD (session 5).
//
//  (f) One load per element: the loads allow 2 elements per cycle, and
//      so do the two adders. To start 2 additions per cycle when each
//      takes 4 cycles: 4 x 2 = 8 sums, for 0.5 cycle per element. On
//      Zen 2 (3 cycles, 2 adders): 3 x 2 = 6 sums, 0.5 cycle as well.
//      The rule: the latency of the operation, times the number of
//      operations that the core can start per cycle. The width is not a
//      limit: 10 micro-ops per 8 elements, 10 / (4 x 8) = 0.31 (Zen 2, 6
//      sums: 8 / (6 x 6) = 0.22). With these numbers of sums, three
//      limits are at 0.5 at once (chains, loads, adders): as in (c), the
//      loop stays a little above (lab server: 0.55 measured, 8 sums).
// =====================================================================

#include <algorithm> // std::min
#include <chrono>    // timing
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <vector>    // std::vector

const int NREPS         = 100000; // calls of the function per measurement
const int NMEASUREMENTS = 5;      // number of measurements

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
//  multiplications of integers, 3 cycles each (see exercise 2).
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
//  Measurement (provided): what you wrote in exercise 2, for any piece
//  of code. Executes work() NREPS times in a row, NMEASUREMENTS times,
//  keeps the smallest duration, and returns it in cycles per element.
//  Usage:  cycles_per_element([&] { result = dot1(a, b, n); }, n, ghz)
// ---------------------------------------------------------------------
template <class Work>
double cycles_per_element(Work work, int elements, double ghz)
{
  double best = 1e30;
  for (int t = 0; t < NMEASUREMENTS; t++) {
    double t0 = now();
    for (int r = 0; r < NREPS; r++)
      work();
    double elapsed = now() - t0;
    best = std::min(best, elapsed);
  }
  return best * ghz * 1e9 / ((double) NREPS * elements);
}

// ---------------------------------------------------------------------
//  The dot product with one sum (provided).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
double dot1(const double *a, const double *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s = s + a[i] * b[i];
  return s;
}

// ---------------------------------------------------------------------
//  Question (a): the dot product with two sums, for any n.
//  s0 receives the products of the elements 0, 2, 4, ... and s1 those
//  of the elements 1, 3, 5, ... The result must also be right when n
//  is odd: the program checks it on 1003 elements.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
double dot2(const double *a, const double *b, int n)
{
  double s0 = 0.0, s1 = 0.0;
  int i = 0;
  for (; i + 1 < n; i += 2) {
    s0 = s0 + a[i] * b[i];
    s1 = s1 + a[i + 1] * b[i + 1];
  }
  for (; i < n; i++) // the last element, when n is odd
    s0 = s0 + a[i] * b[i];
  return s0 + s1;
}

// ---------------------------------------------------------------------
//  Question (b): the dot product with four sums, then with eight sums,
//  for any n.
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
double dot4(const double *a, const double *b, int n)
{
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  int i = 0;
  for (; i + 3 < n; i += 4) {
    s0 = s0 + a[i] * b[i];
    s1 = s1 + a[i + 1] * b[i + 1];
    s2 = s2 + a[i + 2] * b[i + 2];
    s3 = s3 + a[i + 3] * b[i + 3];
  }
  for (; i < n; i++) // the last elements: at most 3
    s0 = s0 + a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

__attribute__((noinline, noipa))
double dot8(const double *a, const double *b, int n)
{
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
  int i = 0;
  for (; i + 7 < n; i += 8) {
    s0 = s0 + a[i] * b[i];
    s1 = s1 + a[i + 1] * b[i + 1];
    s2 = s2 + a[i + 2] * b[i + 2];
    s3 = s3 + a[i + 3] * b[i + 3];
    s4 = s4 + a[i + 4] * b[i + 4];
    s5 = s5 + a[i + 5] * b[i + 5];
    s6 = s6 + a[i + 6] * b[i + 6];
    s7 = s7 + a[i + 7] * b[i + 7];
  }
  for (; i < n; i++) // the last elements: at most 7
    s0 = s0 + a[i] * b[i];
  return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

// ---------------------------------------------------------------------
//  Helper (provided): compares the result of a version with the result
//  of dot1, and prints how much they differ.
// ---------------------------------------------------------------------
void check(const char *name, double val, double ref)
{
  double difference = (val - ref) / ref;
  if (difference < 0.0) difference = -difference;
  if (val == 0.0)
    printf("  [%s] result 0: function not written yet?\n", name);
  else if (difference < 1e-12)
    printf("  [%s] OK       (relative difference %.1e)\n", name,
           difference);
  else
    printf("  [%s] WRONG    (%.17g instead of %.17g)\n", name, val, ref);
}

int main()
{
  const int N = 1000; // elements per array: 8 KB, in the L1 cache
  const int M = 1003; // not a multiple of 2, 4 or 8

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // (provided) numbers between 0 and 1, without any pattern
  std::vector<double> va(M), vb(M);
  double *a = va.data(), *b = vb.data();
  unsigned int seed = 2026;
  for (int i = 0; i < M; i++) {
    seed = seed * 1664525u + 1013904223u;
    a[i] = (seed >> 8) / 16777216.0;
    seed = seed * 1664525u + 1013904223u;
    b[i] = (seed >> 8) / 16777216.0;
  }

  // (provided) are the versions correct, on n = 1000 and n = 1003 elements?
  printf("n = %d\n", N);
  check("dot2", dot2(a, b, N), dot1(a, b, N));
  check("dot4", dot4(a, b, N), dot1(a, b, N));
  check("dot8", dot8(a, b, N), dot1(a, b, N));
  printf("n = %d\n", M);
  check("dot2", dot2(a, b, M), dot1(a, b, M));
  check("dot4", dot4(a, b, M), dot1(a, b, M));
  check("dot8", dot8(a, b, M), dot1(a, b, M));

  // (provided) the measurements of questions (c), (d) and (e)
  double result = 0.0, c;
  printf("cycles per element, n = %d:\n", N);
  c = cycles_per_element([&] { result = dot1(a, b, N); }, N, ghz);
  printf("  1 sum : %5.2f   result %.17g\n", c, result);
  c = cycles_per_element([&] { result = dot2(a, b, N); }, N, ghz);
  printf("  2 sums: %5.2f   result %.17g\n", c, result);
  c = cycles_per_element([&] { result = dot4(a, b, N); }, N, ghz);
  printf("  4 sums: %5.2f   result %.17g\n", c, result);
  c = cycles_per_element([&] { result = dot8(a, b, N); }, N, ghz);
  printf("  8 sums: %5.2f   result %.17g\n", c, result);

  return 0;
}
