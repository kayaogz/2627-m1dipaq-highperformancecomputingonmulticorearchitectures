// =====================================================================
//  Lab 1 - Sequential code optimization
//  Exercise 2: Measuring a loop  --  SOLUTION
//
//  Run it on the MyDocker server, in its terminal:
//    g++ -O2 -fno-tree-vectorize dot.cpp -o dot && ./dot
//  Read its instructions on Compiler Explorer (https://godbolt.org):
//  compiler x86-64 gcc 16.2, the same options. The server has g++ 16
//  too: the instructions are almost the same.
// =====================================================================

// =====================================================================
//  ANSWERS, measured on an Intel Xeon Gold 6126. On a Gold 6244 or on
//  another x86 processor, the numbers can differ slightly.
//  (b) Processor: Intel Xeon Gold 6126, measured at 3.62 GHz (2.60 GHz
//      in its name: the measurement gives the frequency it really runs at).
//      One element: 1.07 ns, that is 3.9 cycles. The nanoseconds depend
//      on the frequency; the cycles do not.
//      This is the latency of the addition of doubles: each addition to
//      s waits for the previous one (the chain of the sum). On this
//      processor an addition takes 4 cycles; on the Zen 2 core of the
//      lecture, 3.
//      A little less than 4: consecutive calls are independent (each one
//      starts its sum from 0). The core sees about two hundred micro-ops
//      ahead in its window: it starts the first additions of call r + 1
//      while the last ones of call r are still running. During this
//      overlap the two chains run in parallel (instruction-level
//      parallelism, as with the sums of exercise 3): about 120 cycles
//      saved per call. The instructions of the call itself add nothing.
//
//  (c) Cycles per element:   -O0   -O1   -O2   -O3
//                             9.1   3.9   3.9   3.9
//      At -O0 the loop has 20 instructions instead of 6, and s lives in
//      memory: each iteration loads it, adds to it and stores it again
//      (movsd xmm1, [rbp-8] ... addsd ... movsd [rbp-8], xmm0). The chain
//      of the sum then goes through memory: about 5 cycles for the store
//      and the load, plus 4 for the addition. From -O1 on, s stays in a
//      register (xmm1) and the chain is the addition alone: no option
//      can shorten it, so -O1, -O2 and -O3 give the same time.
//
//  (d) 0.00 cycles per element. The compiler sees that dot only reads
//      its arrays and returns a number, and that its arguments are the
//      same at each call: every call gives the same result. The as-if
//      rule allows it to call dot once, before the loop over r: the loop
//      is empty (in the instructions of main, "call dot" is no longer
//      inside a loop). noinline alone does not prevent it; noipa forbids
//      the compiler to use what it knows about the body of dot. A
//      measurement that is too good to be true is a measurement of
//      something else: here, of an empty loop.
// =====================================================================

#include <algorithm> // std::min
#include <chrono>    // timing
#include <cpuid.h>   // name of the processor
#include <cstdio>    // printf
#include <vector>    // std::vector

// ---------------------------------------------------------------------
//  Timing helper (provided): returns the current time in seconds.
//  Usage:  double t0 = now(); ...work... ; double elapsed = now() - t0;
// ---------------------------------------------------------------------
double now()
{
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------
//  Name of the processor (provided). The numbers of cycles depend on
//  it: note it next to your measurements.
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
//  Frequency of the core, in GHz (provided). The loop written in
//  assembly multiplies x by 3, COUNT times. Each multiplication needs
//  the result of the previous one, and a multiplication of integers
//  takes 3 cycles: the loop lasts 3 * COUNT cycles. Dividing this number
//  by the duration of the loop gives the number of cycles per second.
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
//  The dot product of chapter 1 (provided).
//  Note: "noinline, noipa" make the compiler call the function each
//  time, as it is written (question (d) shows what happens otherwise).
// ---------------------------------------------------------------------
__attribute__((noinline, noipa))
double dot(const double *a, const double *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s = s + a[i] * b[i];
  return s;
}

int main()
{
  const int N             = 1000;   // elements per array: 8 KB, in L1
  const int NREPS         = 100000; // calls of dot in one measurement
  const int NMEASUREMENTS = 5;      // number of measurements

  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  // (provided) a[i] = 1 and b[i] = 2: the dot product is 2 * N.
  std::vector<double> a(N, 1.0), b(N, 2.0);
  double result = 0.0;

  // -------------------------------------------------------------------
  //  Question (a): one measurement. Call dot NREPS times in a row on the
  //  arrays a and b, and measure the duration of these NREPS calls.
  //  Then convert it: nanoseconds per element, cycles per element.
  // -------------------------------------------------------------------
  double t0 = now();
  for (int r = 0; r < NREPS; r++)
    result = dot(a.data(), b.data(), N);
  double seconds = now() - t0;          // duration of the NREPS calls
  double elements = (double) NREPS * N; // elements processed in all
  double ns_elem = seconds * 1e9 / elements; // ns per element
  double cycles_elem = ns_elem * ghz;        // GHz: cycles per ns

  printf("result = %.1f (expected %.1f)\n", result, 2.0 * N);
  printf("(a) %.4f s, %.3f ns per element, %.2f cycles per element\n",
         seconds, ns_elem, cycles_elem);

  // -------------------------------------------------------------------
  //  Question (b): NMEASUREMENTS measurements like the one of question (a);
  //  keep the smallest duration, and convert it in the same way.
  // -------------------------------------------------------------------
  double best = 1e30; // the smallest duration so far
  for (int t = 0; t < NMEASUREMENTS; t++) {
    t0 = now();
    for (int r = 0; r < NREPS; r++)
      result = dot(a.data(), b.data(), N);
    seconds = now() - t0;
    best = std::min(best, seconds);
  }
  ns_elem = best * 1e9 / elements;
  cycles_elem = ns_elem * ghz;

  printf("(b) %.4f s, %.3f ns per element, %.2f cycles per element\n",
         best, ns_elem, cycles_elem);

  return 0;
}
