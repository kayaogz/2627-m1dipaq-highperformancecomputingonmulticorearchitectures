#include <cstdio>
#include <omp.h>
#define N 1000

int main()
{
  double alpha = 2.0, x[N], y[N];
  for (int i = 0; i < N; i++) { x[i] = 1.0; y[i] = 1.0; }

#pragma omp parallel num_threads(4)
  {
    int thid = omp_get_thread_num();
    int numth = omp_get_num_threads();
    int chunk = (N + numth - 1) / numth; // ceil(N / P)
    int begin = thid * chunk;   // my first element
    int end = begin + chunk;    // after my last element
    if (end > N) end = N;       // the last thread: fewer
    for (int i = begin; i < end; i++)
      y[i] = y[i] + alpha * x[i];
  }

  double sum = 0.0;
  for (int i = 0; i < N; i++) sum = sum + y[i];
  printf("sum of y = %g, expected %g\n", sum, 3.0 * N);
  return 0;
}
