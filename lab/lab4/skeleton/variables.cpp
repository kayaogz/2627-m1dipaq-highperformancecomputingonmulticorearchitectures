// =====================================================================
//  Lab 4 - Multithreading with OpenMP
//  Exercise 3: Shared or private?  --  SKELETON
//
//  This program is complete, and it does not compile: its three
//  parallel regions say default(none), and nothing else. Give each
//  variable what it needs: a clause on a directive, or a directive.
//
//  Compile it and run it:
//   g++ -O2 -fopenmp variables.cpp -o variables
//   ./variables
// =====================================================================

// =====================================================================
//  ANSWERS to the questions of the assignment (write them here, as
//  comments; this is the only file you submit for this exercise).
//
//  (b) The choice for x, u, smallest and done, and why (one line each).
//
// =====================================================================

#include <cstdio> // printf
#include <omp.h>  // the functions of OpenMP
#define N 1000    // points of the grid

int done = 0; // iterations executed by a thread, in the whole program

int main()
{
  double f[N];               // f[i]: the function at point i
  double a = 0.5, h = 0.001; // point i of the grid is a + i * h
  double x, u;               // the current point, and a temporary

  // Step 1: the function (x - 1)^2 + 1 at each point of the grid.
#pragma omp parallel for num_threads(4) default(none)
  for (int i = 0; i < N; i++) {
    x = a + i * h;
    u = x - 1.0;
    f[i] = u * u + 1.0;
    done = done + 1;
  }
  printf("last point: x = %g (expected 1.499)\n", x);

  // Step 2: the smallest value of the function.
  double smallest = f[0]; // the smallest value that one thread has seen
  double minimum = f[0];  // the smallest value of all
#pragma omp parallel num_threads(4) default(none)
  {
#pragma omp for
    for (int i = 0; i < N; i++) {
      if (f[i] < smallest)
        smallest = f[i];
      done = done + 1;
    }
#pragma omp critical
    {
      if (smallest < minimum)
        minimum = smallest;
    }
  }
  printf("minimum = %g (expected 1)\n", minimum);

  // Step 3: what each thread has done in steps 1 and 2.
#pragma omp parallel num_threads(4) default(none)
  {
    printf("thread %d: %d iterations (expected 500)\n",
           omp_get_thread_num(), done);
  }
  return 0;
}
