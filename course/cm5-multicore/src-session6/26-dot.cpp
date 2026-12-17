#include <cstdio>
#include <omp.h>
#define N 1000

int main()
{
  double x[N], y[N], s = 0.0;
  for (int i = 0; i < N; i++) { x[i] = 1.0; y[i] = 2.0; }

#pragma omp parallel for num_threads(4) reduction(+ : s)
  for (int i = 0; i < N; i++)
    s = s + x[i] * y[i];

  printf("s = %g, expected %g\n", s, 2.0 * N);
  return 0;
}
