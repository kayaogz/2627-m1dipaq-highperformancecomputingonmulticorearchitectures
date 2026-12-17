#include <cstdio>
#include <omp.h>
#define N 1000

int main()
{
  double alpha = 2.0, x[N], y[N];
  for (int i = 0; i < N; i++) { x[i] = 1.0; y[i] = 1.0; }

#pragma omp parallel num_threads(4)
  {
#pragma omp for
    for (int i = 0; i < N; i++) {
      y[i] = y[i] + alpha * x[i];
    } // implicit barrier
  }

  double sum = 0.0;
  for (int i = 0; i < N; i++) sum = sum + y[i];
  printf("sum of y = %g, expected %g\n", sum, 3.0 * N);
  return 0;
}
