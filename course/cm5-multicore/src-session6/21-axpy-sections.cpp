#include <cstdio>
#include <omp.h>
#define N 1000

int main()
{
  double alpha = 2.0, x[N], y[N];
  for (int i = 0; i < N; i++) { x[i] = 1.0; y[i] = 1.0; }

#pragma omp parallel num_threads(4)
  {
#pragma omp sections
    {
#pragma omp section
      for (int i = 0; i < N / 4; i++)
        y[i] = y[i] + alpha * x[i];
#pragma omp section
      for (int i = N / 4; i < N / 2; i++)
        y[i] = y[i] + alpha * x[i];
#pragma omp section
      for (int i = N / 2; i < 3 * N / 4; i++)
        y[i] = y[i] + alpha * x[i];
#pragma omp section
      for (int i = 3 * N / 4; i < N; i++)
        y[i] = y[i] + alpha * x[i];
    }
  }

  double sum = 0.0;
  for (int i = 0; i < N; i++) sum = sum + y[i];
  printf("sum of y = %g, expected %g\n", sum, 3.0 * N);
  return 0;
}
