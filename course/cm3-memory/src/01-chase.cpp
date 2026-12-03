// Session 4 - Memory architecture and optimizations
// 01-chase.cpp: two ways of reading the same array of numbers.
//   - in order: the address of each load comes from the counter of the
//     loop;
//   - as a chain: each number is the position of the next one to read: the
//     address of a load is the result of the previous one (a linked list).
// The array grows from 16 KB to 256 MB: it is in the L1 cache, then in the
// L2 cache, in the L3 cache, in the memory.
//   Compile and run it on the lab server (MyDocker), or on a PC with an
//   Intel or AMD processor:
//     g++ -O2 -fno-tree-vectorize 01-chase.cpp -o 01-chase && ./01-chase
#include <algorithm> // std::min, std::max, std::swap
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

// Reads n numbers in order, and adds them.
__attribute__((noinline, noipa))
long walk_in_order(const long *next, long n)
{
  long s = 0;
  for (long i = 0; i < n; i++)
    s = s + next[i];
  return s;
}

// Follows the chain for a number of steps, from the position p: each number
// read is the position of the next one. Returns the last position.
__attribute__((noinline, noipa))
long walk_chain(const long *next, long p, long steps)
{
  for (long i = 0; i < steps; i++)
    p = next[p];
  return p;
}

int main()
{
  print_processor();
  double ghz = frequency();
  printf("frequency: %.2f GHz\n", ghz);

  const long WORK = 1L << 24; // about this many numbers per measurement
  printf("      data   in order   as a chain   (cycles per number read)\n");
  for (long n : {1L << 11, 1L << 15, 1L << 20, 1L << 25}) {
    // the numbers 0 to n - 1 in a random order that forms one single cycle:
    // following the chain from any position visits the whole array
    std::vector<long> v(n);
    long *next = v.data();
    for (long i = 0; i < n; i++)
      next[i] = i;
    unsigned long seed = 2026;
    for (long i = n - 1; i > 0; i--) {
      seed = seed * 6364136223846793005UL + 1442695040888963407UL;
      long j = (long) ((seed >> 33) % (unsigned long) i);
      std::swap(next[i], next[j]);
    }

    long s = 0, p = 0;
    long nreps = std::max(1L, 2 * WORK / n);
    double c1 = cycles_per_element([&] { s += walk_in_order(next, n); },
                                   nreps, n, ghz);
    long steps = std::min(n, 1L << 22); // a part of the chain is enough
    nreps = std::max(1L, WORK / steps);
    double c2 = cycles_per_element([&] { p = walk_chain(next, p, steps); },
                                   nreps, steps, ghz);
    printf("%7ld KB   %8.2f   %10.2f   (%ld, %ld)\n", 8 * n / 1024, c1, c2,
           s % 1000, p);
  }
  return 0;
}
