// =====================================================================
//  Lab 4 - Multithreading with OpenMP
//  Exercise 1: Hello, threads  --  SKELETON
//
//  Compile it and run it:
//   g++ -O2 -fopenmp hello.cpp -o hello
//   ./hello
//   OMP_NUM_THREADS=4 ./hello
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (a) The number of threads of a region when nothing gives it.
//
//  (b) Which of the three takes effect, and their order of priority.
//
// =====================================================================

#include <cstdio> // printf
#include <omp.h>  // the functions of OpenMP

int main()
{
  // TODO (a), (b): each thread of a parallel region prints this line,
  // with its number and the number of threads of the region
  printf("hello from thread %d of %d\n", 0, 1);
  return 0;
}
